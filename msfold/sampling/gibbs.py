"""Block Gibbs sampling with nearest-neighbor masking."""

import logging

import torch
from esm.utils.constants import esm3 as C
from msfold.sampling.md import MDBias
logger = logging.getLogger(__name__)
from msfold.sampling.md import secondary_structure_bias_potential
import numpy as np

def batch_adaptive_gibbs_step(client, protein, config, temp, **kwargs):
    """One step of batched block Gibbs sampling for all replicas.

    For each residue position, masks that position and its 15 nearest
    neighbors (forming a block of 16), queries ESM3 for structure logits,
    and samples new tokens for all masked positions simultaneously.

    Args:
        client: ESM3InferenceClient.
        protein: BatchedESMProteinTensor with replicas in batch dim.
        config: LogitsConfig with structure=True.
        temp: Temperature tensor shape [N_replicas], descending.
        **kwargs:
            block: bool, whether to use block mode (default True).
            batch_nn_index: LongTensor [N_replicas, L, 15], precomputed
                nearest-neighbor indices per position.

    Returns:
        distribution: softmax(logits / temp) of shape [N_replicas, L, 4096].
        accept_rate: [N_replicas] fraction of the sweep's block moves accepted.
    """
    # new
    ref_p = kwargs.get("ref_p")
    mdbias: MDBias | None = kwargs.get("mdbias")
    ss_ctx = kwargs.get("ss_ctx")
    ss_mean = kwargs.get("ss_mean")
    ss_sigma = kwargs.get("ss_sigma")

    if ref_p is None or mdbias is None:
        raise ValueError("ref_p and mdbias must be provided in kwargs.")
    if ss_mean is None or ss_sigma is None:
        raise ValueError("ss_mean and ss_sigma must be provided in kwargs.")
    if ss_ctx is None:
        raise ValueError("ss_ctx must be provided in kwargs.")

    #
    use_block = kwargs.get("block", True)
    if use_block:
        batch_nn_index = kwargs.get("batch_nn_index")
    batch_size, seq_len = protein.sequence.shape

    random_matrix = torch.rand(batch_size, seq_len - 2)
    update_order = torch.argsort(random_matrix, dim=1)
    # (N, L-2)

    step_logits = torch.zeros(
        (batch_size, seq_len - 2, 4096), device=client.device
    )
    batch_idx = torch.arange(batch_size, device=protein.structure.device) #N, 
    
    temp_b = temp.view(-1,1,1) # do we need for the alpha?
    v_old  = mdbias.bias_potentials(protein.structure)
    n_accept = torch.zeros(batch_size, device=protein.structure.device)
    
    old_ss_bias = secondary_structure_bias_potential(ss_ctx, protein.structure, ss_mean, ss_sigma) # U_ss(x), (N,)
    #old_ss_bias = secondary_structure_bias_potential(client, protein, ss_mean, ss_sigma) # U_ss(x), (N,)

    all_new_ss_bias =[]
    for i in range(seq_len - 2): # pick a sequence position to center the block around.
        j = update_order[:, i].to(batch_nn_index.device)
        #(N, L-2_ith) -> N Selecting the jth sequence position. 

        all_position_index = torch.cat(
            (batch_nn_index[batch_idx, j], j.unsqueeze(1)), dim=1
        ) # (N, L, 15)[N (all replicas), N (the Lth position)] 
        # = (N, 15) 
        # cat adds the jth position to the end of the 15 nearest neighbors. (N,16)
        

        batch_idx_expanded = batch_idx.unsqueeze(1).expand_as(all_position_index) # (N,1)-> (N, 16), duplicating columns

        # protein: (N, L-2, 4096) structure tokens -> choose  all the replicas at the 16 positions.
        old_state = protein.structure[batch_idx_expanded, all_position_index + 1].clone()

        protein.structure[batch_idx_expanded, all_position_index + 1] = (
            C.STRUCTURE_MASK_TOKEN
        )
        with torch.no_grad():
            logits = client.logits(protein, config).logits

        selected_logits = logits.structure[
            batch_idx_expanded, all_position_index + 1, :
        ]
        step_logits[batch_idx, j, :] = selected_logits[:, -1, :]

        probs = torch.softmax(
            selected_logits / temp.unsqueeze(1).unsqueeze(2),
            dim=-1
        )
        b, m, num_classes = probs.shape
        probs_2d = probs.reshape(-1, num_classes)
        samples_2d = torch.multinomial(probs_2d, num_samples=1)
        new_state = samples_2d.reshape(b, m)
        protein.structure[batch_idx_expanded, all_position_index + 1] = new_state
   
        # new stuff
        q_new = probs.gather(-1,new_state.unsqueeze(-1)).squeeze(-1) #sum(-1)
        p_new = ref_p[all_position_index + 1, new_state] # (B, m)
        v_new = mdbias.bias_potentials(protein.structure)
        
        # SS not using the masked strucutre
        new_ss_bias = secondary_structure_bias_potential(ss_ctx, protein.structure, ss_mean, ss_sigma)
        """new_ss_bias = secondary_structure_bias_potential(client, protein, ss_mean, ss_sigma)"""

        all_new_ss_bias.append(new_ss_bias.cpu())

        #old stuff
        q_old = probs.gather(-1, old_state.unsqueeze(-1)).squeeze(-1) # (B, m)
        p_old = ref_p[all_position_index + 1, old_state] # (B, m), ref = (L, 4096)


        # now, both the new bias and old one are computed. We can do metropolis acceptnace of which replicas in the ensemble to keep.
        # The block gets proposed from the well-tempered position marginals of a single masked forward:
        #       alpha =  min(1,
        #                    p_i(x'|x)*exp(-V_k(s_k))*Q(x|x') 
        #                  / p_i(x|x')*exp(-V_k(s_k))*Q(x'|x)
        #                   )
        """      alpha = torch.min(1,
                          (q_old/q_new).prod(-1) * (p_new/p_old).prod(-1)
                            * torch.exp(-(v_new - v_old)) 
                            * torch.exp(-(new_ss_bias - old_ss_bias))
                        ) #batch,"""
        alpha = torch.clamp(
                          (torch.log(q_old)-torch.log(q_new)).sum(-1) 
                        + (torch.log(p_new)-torch.log(p_old)).sum(-1)
                        - (v_new - v_old)
                        - (new_ss_bias - old_ss_bias),
                        max=0)

        accept  = torch.log(torch.rand(batch_size, device = alpha.device)) < alpha
        protein.structure[batch_idx_expanded, all_position_index+1] = torch.where(
            accept.unsqueeze(1), new_state, old_state
        ) 
        v_old = torch.where(accept, v_new, v_old)
        old_ss_bias = torch.where(accept, new_ss_bias, old_ss_bias)
        n_accept += accept.float()


    distribution = torch.softmax(
        step_logits / temp.unsqueeze(1).unsqueeze(2), dim=-1
    )

    return distribution, n_accept / (seq_len - 2)


def decode_and_nearest_neighbors_index(
    client, batch_protein_all_levels, protein, nn_index, k=16
):
    """Decode each replica and compute its CA-based nearest-neighbor index.

    For each replica, decodes structure tokens to 3D coordinates, computes
    pairwise CA-CA distances, and fills nn_index with the k-1 nearest
    neighbors of each residue.

    Args:
        client: ESM3InferenceClient.
        batch_protein_all_levels: BatchedESMProteinTensor.
        protein: Single ESMProteinTensor for temporary decode.
        nn_index: LongTensor [N_replicas, L, k-1] to fill in-place.
        k: Number of nearest neighbors including self (default 16).
    """
    batch_size, protein_length = batch_protein_all_levels.sequence.shape
    assert nn_index.shape == (
        batch_size,
        protein_length - 2,
        k - 1,
    ), f"nn_index shape mismatch: {nn_index.shape} vs {(batch_size, protein_length, k)}"

    for i in range(batch_size):
        protein.structure = batch_protein_all_levels.structure[i, :]
        p = client.decode(protein)
        coords = torch.tensor(
            p.coordinates, device=batch_protein_all_levels.structure.device
        )
        distance_matrix = torch.cdist(
            coords[:, 1, :], coords[:, 1, :], p=2
        )
        sorted_index = torch.argsort(distance_matrix, dim=1)[:, 1:k]
        nn_index[i, :, :] = sorted_index
