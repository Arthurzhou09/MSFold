"""Block Gibbs sampling with nearest-neighbor masking."""

import logging

import torch
from esm.utils.constants import esm3 as C
from msfold.sampling.md import MDBias
logger = logging.getLogger(__name__)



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
    """
    # new
    ref_p = kwargs.get("ref_p")
    mdbias: MDBias = kwargs.get("mdbias") 

    #
    use_block = kwargs.get("block", True)
    if use_block:
        batch_nn_index = kwargs.get("batch_nn_index")
    batch_size, seq_len = protein.sequence.shape

    random_matrix = torch.rand(batch_size, seq_len - 2)
    update_order = torch.argsort(random_matrix, dim=1)

    step_logits = torch.zeros(
        (batch_size, seq_len - 2, 4096), device=client.device
    )
    batch_idx = torch.arange(batch_size, device=protein.structure.device)

    # compute the current bias energy of the protein: (N_replicas)
    # Draw samples from /pi_i,k for the ith sample in the kth iteration:
    #  /pi_i,k(x) propr. p_i(x) * exp(-V_k(epsilon(x))
    # Here, V_k is the bias potential and epsilon(x) (= MLP(x) = s_k) is the CV value.
    # In well tempered metadynamics, V_k is updated as:
    #   V_k+1 = V_k + beta_k(w) for each sample with a center at MLP(x_k).


    # Gaussian around the mode of the secondary structure. 
  

    
    temp_b = temp.view(-1,1,1)
    v_old  = mdbias.bias_potentials(protein.structure)
    old_ss_bias = torch.zeros_like(v_old)
    for i in range(seq_len - 2):
        j = update_order[:, i].to(batch_nn_index.device)

        all_position_index = torch.cat(
            (batch_nn_index[batch_idx, j], j.unsqueeze(1)), dim=1
        )

        batch_idx_expanded = batch_idx.unsqueeze(1).expand_as(all_position_index)

        old_state = protein.structure[batch_idx_expanded, all_position_index + 1].clone()
        #- save block being updated before masking
        protein.structure[batch_idx_expanded, all_position_index + 1] = (
            C.STRUCTURE_MASK_TOKEN
        )
        with torch.no_grad():
            logits = client.logits(protein, config).logits.structure
        
        selected_logits = logits[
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
   
        # compute the CV for each proposed replica
        # four things for num and denom
        p_new_given_old = probs.gather(-1,new_state.unsqueeze(-1)).squeeze(-1) #sum(-1)
        new_esm_p = ref_p[all_position_index+1: new_state] #sum(-1)
        v_new = mdbias.bias_potentials(protein.structure)
        new_ss_bias = 9999 #TODO

        p_old_given_new = probs.gather(-1, old_state.unsqueeze(-1)).squeeze(-1) #sum(-1)
        old_esm_p = ref_p[all_position_index + 1: old_state] #sum(-1) #ref =L,4096
        #old_bias = mdbias.bias_potentials(old_state.structure)
        #old_ss_bias = 9999 #TODO

       
        

        # now, both the new bias and old one are computed. We can do metropolis acceptnace of which replicas in the ensemble to keep.
                    
        # The block gets proposed from the well-tempered position marginals of a single masked forward:
        #       alpha =  min(1,
        #                    p_i(x'|x)*exp(-V_k(s_k))*Q(x|x') 
        #                  / p_i(x|x')*exp(-V_k(s_k))*Q(x'|x)
        #                   )
        alpha = torch.min(1, (p_old_given_new*torch.exp(-v_new)*torch.exp(-new_ss_bias) * new_esm_p)/ 
                    (p_new_given_old*torch.exp(-v_old)*torch.exp(-old_ss_bias) * old_esm_p) 
                    )#(batch, )
        accept  = torch.rand(batch_size, device = alpha.device) < alpha
        protein.structure[batch_idx_expanded, all_position_index+1] = torch.where(
            accept.unsqueeze(1), new_state, old_state
        ) 

        v_old = torch.where(accept, v_new, v_old)
        old_ss_bias = torch.where(accept, new_ss_bias, old_ss_bias)

    """

    q_ratio = (q_old / q_new).prod(-1)                               # 16 factors, each ~O(1)
    p_ratio = (ref_p[pos, new_state] / ref_p[pos, old_state]).prod(-1).pow(1.0 / temp)
    alpha   = q_ratio * p_ratio * torch.exp(-(v_new - v_old)) * torch.exp(-(u_ss_new - u_ss_old))
    accept  = torch.rand(batch_size, device=alpha.device) < alpha
    """
        # Acceptance ratio of a intrareplica gibbs step: 
        #       alpha = min(1, exp(-(V_k(s_k+1) - V_k(s_k))) (N_replicas, blocksize)
        # Update the conformation using alpha
        #       yes_or_no = random_uniform(batch) < alpha # pick each idx with prob alpha
        # Update the ensemble (revert the rejected ones to the old state)
        #   protein.structure[batch_idx_expanded, all_position_index + 1] = torch.where(yes_or_no, new_state, old_state)

    distribution = torch.softmax(
        step_logits / temp.unsqueeze(1).unsqueeze(2), dim=-1
    )
    return distribution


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

        #ss = p.secondary_structure you need this for coils?
