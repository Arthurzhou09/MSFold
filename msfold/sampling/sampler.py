"""Main MSFold sampling entry point: sample_from_sequence()."""

import copy
import json
import os
import time
import uuid
import torch
import logging
import pickle
from tqdm import tqdm
from esm.sdk.api import ESMProtein, LogitsConfig
from esm.utils.constants import esm3 as C
from esm.utils.structure.protein_complex import ProteinComplex

from msfold.sampling.temperature import (
    non_uniform_log_space_levels,
    sum_exponentials_after_inclusive,
)
from msfold.sampling.gibbs import (
    batch_adaptive_gibbs_step,
    decode_and_nearest_neighbors_index,
)
from msfold.sampling.exchange import swap_block_state
from msfold.scoring.sll import batch_cal_seq_likelihood, compute_sll
from msfold.utils.batching import batch_esm_protein_tensors
from msfold.utils.io import ensure_output_dir, write_samples_csv, write_run_metadata, write_hills
from biotite.structure.io.xtc import XTCFile
from biotite.structure.io.pdb import PDBFile
from biotite.structure import AtomArray, stack

logger = logging.getLogger(__name__)


#  $ V_{\mathrm{meta}}$ is constructed as a sum of $ N_{\mathrm{cv}}$ -dimensional repulsive Gaussian ``hills'', whose height is a chosen energy constant


# for the V+K+1 step,
# smaple a protein
# convert to CV space, and update update 'centers' array
# caculate V_K+1 using 'bias potnetials(heights, smaples, center) #calculate it's tempered height for V_K+1, using V_K, and update the 'heights' array.





# for each protein, have some id-> yaml with these params which I will extract beforehand
# second bias to constraint smaples to the non weired structures


from msfold.sampling.md import MDBias, load_ckpt, build_ss_context
def inialize_mdbias(config, device):
    """Initialize MDBias object for metadynamics biasing.

    Args:
        config: Dictionary of hyperparameters (see configs/default.yaml).
        device: "cuda", "cuda:0", or "cpu".

    Returns:
        MDBias object.
    """
    model, meta = load_ckpt(config["state_file"], device)

    mdbias = MDBias(
        model = model,
        sigma = torch.tensor(config["sigma"]).to(device),
        h = config["h"],
        bias = config["gamma"],
        n_cv = meta["n_cv"],
    ).to(device)

    return mdbias





def decode_protein_complex(esm_protein: ESMProtein) -> ProteinComplex:
    return esm_protein.to_protein_complex().infer_oxygen()


def get_atom_array(protein_complex: ProteinComplex, include_insertions: bool = True) -> AtomArray:
    """
    Concatenate all chains of a ProteinComplex into one AtomArray. zero the b_factor annotation per atom (pLDDT) so frames can be stacked into a trajectory.
    """
    atom_array = None
    for chain in protein_complex.chain_iter():
        carr = (
            chain.atom_array
            if include_insertions
            else chain.atom_array_no_insertions
        )
        atom_array = carr if atom_array is None else atom_array + carr
    # Single chain: atom_array is the chain's cached array, so copy before modifying
    atom_array = atom_array.copy()
    atom_array.b_factor[:] = 0.0
    return atom_array

def sample_from_sequence(
    sequence: str,
    client,
    config: dict,
    output_dir: str,
    device: str = "cuda",
    seed: int | None = None,
    target_name: str | None = None,
):
    """Run MSFold sampling on a protein sequence.

    This is the main public API for MSFold. It initializes N replica
    chains at different temperatures, runs block Gibbs sampling with
    inter-replica exchange and adaptive temperature updates, then
    decodes sampled structure tokens to PDB files.

    Args:
        sequence: Amino acid sequence string (uppercase single-letter).
        client: ESM3InferenceClient (from msfold.models.esm3.load_esm3_client).
        config: Dictionary of hyperparameters (see configs/default.yaml).
        output_dir: Directory for output PDBs, CSV, and metadata.
        device: "cuda", "cuda:0", or "cpu".
        seed: Optional random seed for reproducibility.

    Returns:
        dict with keys: samples_path, output_dir, total_time_seconds.
    """
    if seed is not None:
        torch.manual_seed(seed)

    # --- Unpack config ---
    init_temp_min = config["init_temp_min"]
    init_temp_max = config["init_temp_max"]
    temp_nums = config["temp_nums"]
    total_steps = config["total_steps"]
    alpha_star = config["alpha_star"]
    gamma_c = config["gamma_c"]
    gamma_ksai = config["gamma_ksai"]
    anchor_max = config["anchor_max"]
    anchor_min = config["anchor_min"]
    swap_block_nums = config["swap_block_nums"]
    max_interval = config["max_interval"]
    block_reset = config["block_reset"]
    nn_nums = config["nn_nums"]
    concentration = config["concentration"]
    use_block = config.get("block", True)

    # New
    use_block_swaps = config.get("use_block_swaps", True)
    deposit_every = config.get("deposit_every", 10)
    ss_mean = config["ss_mean"]    # target coil fraction (0-1)
    ss_sigma = config["ss_sigma"] # width of the coil-fraction restraint
    #state_file
    #sigma
    #h
    #gamma

    ensure_output_dir(output_dir)
    start_time = time.time()

    # --- Initialize MDBias for metadynamics biasing ---
    mdbias = inialize_mdbias(config, device)

    # --- Encode sequence ---
    protein = ESMProtein(sequence=sequence)
    protein = client.encode(protein)

    sequence_length = len(protein.sequence)
    logger.info(
        "Starting MSFold sampling for target=%s length=%d temp_nums=%d total_steps=%d device=%s output_dir=%s",
        target_name or "unknown",
        sequence_length,
        temp_nums,
        total_steps,
        device,
        output_dir,
    )

    # --- Initialize temperature ladder ---
    temp_levels, temp_intervals = non_uniform_log_space_levels(
        init_temp_min, init_temp_max, temp_nums, concentration
    )
    temp_levels = temp_levels.to(device)
    temp_intervals = torch.log(temp_intervals).to(device)
    log_max_intervals = torch.log(
        torch.tensor(max_interval, device=device, dtype=torch.float32)
    )

    # --- Initialize replicas ---
    protein_all_levels = [copy.deepcopy(protein) for _ in range(temp_nums)]

    logits_config = LogitsConfig(structure=True) # SS for the coil bias is computed separately in gibbs
    with torch.no_grad():
        logits = client.logits(protein, logits_config)
    scaled_logits = logits.logits.structure # (1, L+2, 4096) 
    probs = torch.softmax(scaled_logits, dim=-1)
    samples = [
        torch.multinomial(probs.squeeze(0), num_samples=1).squeeze()
        for _ in range(temp_nums)
    ] # N, 4096 

    # 1) use esm protein ecndoing with just sequnce as the true P(X') (do this once and store it and use as the true P(X') for all the replicas). ALso need to replace their P_new and p_old with our P(x') (consistancy).
    ref_probs = probs.squeeze(0) #(L+2, 4096) with BOS/EOS, softmaxed 

    # !!!
    # IGNORE THE SWAPBLOCKSTATE - this is the simplest case. Choose a single temperature (good one). After gibs step x times, update the hills (we need x samples to sample the hills), can use parrallel tracks to save time.
    # # save the output samples after each round of MD + CV space stuff. 
    
    
    # 2) just use the bias (the P(X) and P(x') cancel out with the p(x'|x) and p(x|x') so you left with the MLP biasing and the constant  biasing)
    # you will also need a second hill (besides the Guassian hill for WT-MD) that constraints samples to the predetermined distribution of secondary structures so that sampled structures are not weird and and unfolded. 
    # Add a probability that decays as you move away from the target distirbution.
    # e^(new_structe - old_Structure)

    #min(1, p(x|x') P_ESM(x') * p_bais(MLP(x')) p_ss(x') / (same but with x and x' swapped))

    # condition = mutiple the bolck of 16 logits. 
    # there should be 4 things you need for num and denom.


    for i in range(temp_nums):
        protein_all_levels[i].structure = samples[i]
        protein_all_levels[i].structure[0] = C.STRUCTURE_BOS_TOKEN
        protein_all_levels[i].structure[-1] = C.STRUCTURE_EOS_TOKEN
        #protein_all_levels[i].secondary_structure = ss_samples[i] #new: add the ss
    batch_protein_all_levels = batch_esm_protein_tensors(protein_all_levels)

    # --- Coil-fraction restraint: cache the decoder + mdtraj topology once ---
    ss_ctx = build_ss_context(client, sequence_length - 2)

    # --- Initialize nearest-neighbor index ---
    if use_block:
        batch_nn_index = torch.zeros(
            (
                temp_nums,
                batch_protein_all_levels.sequence.shape[1] - 2,
                nn_nums - 1,
            ), #(T=1, seq_len - bos/eos, gibs_update_per_step = 16-1)
            dtype=torch.long,
        ).to(device)
        decode_and_nearest_neighbors_index(
            client, batch_protein_all_levels, protein, batch_nn_index
        )

    # --- Sampling loop ---
    samples_block = []
    samples_file_list = []
    hill_steps = []  # sweep index per deposited hill, saved alongside the hills
    # for when use_block_swaps is False
    alpha_current = torch.zeros(0)
    swap_bool = torch.zeros(0, dtype=torch.bool)

    with torch.no_grad():
        progress = tqdm(
            range(total_steps),
            total=total_steps,
            desc=f"MSFold sampling [{target_name or 'unknown'}]",
            leave=True,
        )
        for step in progress:
            if step == 0 or (step + 1) % 10 == 0 or step + 1 == total_steps:
                logger.info(
                    "Sampling target=%s step=%d/%d",
                    target_name or "unknown",
                    step + 1,
                    total_steps,
                )

            accept_ratio = torch.full(
                (temp_nums - 1,), alpha_star, device=device
            )

            if use_block and step % block_reset == 0:
                decode_and_nearest_neighbors_index(
                    client, batch_protein_all_levels, protein, batch_nn_index
                )

            if use_block:
                _, accept_rate = batch_adaptive_gibbs_step(
                    client,
                    batch_protein_all_levels,
                    logits_config,
                    temp_levels,
                    batch_nn_index=batch_nn_index,
                    ref_p=ref_probs,
                    mdbias=mdbias,
                    ss_ctx=ss_ctx,
                    ss_mean=ss_mean,
                    ss_sigma=ss_sigma,
                )
            else:
                _, accept_rate = batch_adaptive_gibbs_step(
                    client,
                    batch_protein_all_levels,
                    logits_config,
                    temp_levels,
                    ref_p=ref_probs,
                    mdbias=mdbias,
                    ss_ctx=ss_ctx,
                    ss_mean=ss_mean,
                    ss_sigma=ss_sigma,
                )

            if step % deposit_every == 0:
                _, _, h_new = mdbias.deposit_hills(batch_protein_all_levels.structure)
                # one hill per replica, so record which sweep each of them came from
                hill_steps.extend([step] * h_new.shape[0])


            if use_block_swaps:
                alpha_current, swap_bool = swap_block_state(
                    batch_protein_all_levels,
                    batch_nn_index,
                    step,
                    swap_block_nums,
                    client=client,
                    temp=temp_levels,
                )

                if step % 2 == 0:
                    accept_ratio[::2] = alpha_current[::2]
                else:
                    accept_ratio[1::2] = alpha_current[1::2]

            total_nll = batch_cal_seq_likelihood(
                client, protein.sequence, batch_protein_all_levels
            )

            samples_block.append(
                {
                    "step": step,
                    "temperature": temp_levels.cpu().clone(),
                    "alpha": alpha_current.cpu().clone(),
                    "structure": batch_protein_all_levels.structure.cpu().clone(),
                    "nll": total_nll.cpu().clone(),
                    "swap": swap_bool.cpu().clone(),
                    # fraction of this sweep's block moves accepted, per replica
                    "accept": accept_rate.cpu().clone(),
                }
            )

            if use_block_swaps:
                # Adaptive temperature update
                if step != 0:
                    gamma_c_dynamic = torch.where(
                        (accept_ratio - alpha_star) < 0,
                        torch.tensor(
                            (1 - 0.234) / 0.234,
                            device=accept_ratio.device,
                            dtype=accept_ratio.dtype,
                        ),
                        torch.tensor(
                            gamma_c,
                            device=accept_ratio.device,
                            dtype=accept_ratio.dtype,
                        ),
                    )
                    temp_intervals = (
                        temp_intervals
                        + gamma_c_dynamic
                        * (accept_ratio - alpha_star)
                        / (step + 1) ** gamma_ksai
                    )
                    temp_intervals = torch.clamp(temp_intervals, max=log_max_intervals)
                    temp_levels = (
                        sum_exponentials_after_inclusive(temp_intervals)
                        + init_temp_min
                    )

            # Checkpoint intermediate .pkl every 100 steps
            if (step + 1) % 100 == 0:
                block_filename = (
                    f"{output_dir}/samples_block_{step + 1}.pkl"
                )
                with open(block_filename, "wb") as f:
                    pickle.dump(samples_block, f)
                samples_file_list.append(block_filename)
                logger.info(
                    "Checkpoint: %s (%d records)", block_filename, len(samples_block)
                )
                samples_block = []

                # overwrite this each save. growing file
                write_hills(output_dir, mdbias, hill_steps)

        # Save final block
        if samples_block:
            block_filename = f"{output_dir}/samples_block_final.pkl"
            with open(block_filename, "wb") as f:
                pickle.dump(samples_block, f)
            samples_file_list.append(block_filename)

        # Deposited bias: centers, heights, sigma, gamma, h and per-hill step
        write_hills(output_dir, mdbias, hill_steps)

    # --- Decode structures to PDB ---
    logger.info("Decoding structures to PDB...")
    all_samples = []
    all_atom_arr = [[] for _ in range(temp_nums)]
    for block_file in samples_file_list:
        with open(block_file, "rb") as f:
            block_samples = pickle.load(f)
        for x in block_samples:
            for j in range(temp_nums):
                protein.structure = x["structure"][j, :].to(device)
                p = client.decode(protein)
                assert isinstance(
                    p, ESMProtein
                ), f"Expected ESMProtein, got {type(p)}"

                # new: save everything as an .xtc
                protein_complex = decode_protein_complex(p) # single chain here. 
                atom_arr  = get_atom_array(protein_complex)
                all_atom_arr[j].append(atom_arr)
                #

                nll_val = x["nll"][j].item()
                sll_val = compute_sll(
                    torch.tensor(x["nll"][j]), sequence_length
                ).item()

                all_samples.append(
                    {
                        "sample_id": str(uuid.uuid4().hex),
                        "replica_id": j,
                        "step": x["step"],
                        "temperature": x["temperature"][j].item(),
                        "nll": nll_val,
                        "sll": sll_val,
                        "ptm": p.ptm.item() if p.ptm is not None else None,
                        "plddt": p.plddt.mean().item() if p.plddt is not None else None,
                        "structure_path": f"replica_id_{j}/trajectory.xtc",
                        "frame": len(all_atom_arr[j]) - 1,
                        "accept": (
                            x["accept"][j].item() if x.get("accept") is not None else None
                        ),
                    }
                )

    for j, t in enumerate(all_atom_arr):
        traj = stack(t)
        out = f"{output_dir}/replica_id_{j}"
        os.makedirs(out, exist_ok=True)

        top = PDBFile()
        top.set_structure(traj[0])
        top.write(f"{out}/topology.pdb")

        f = XTCFile() # converts angstrom to nm.
        f.set_structure(traj)
        f.write(f"{out}/trajectory.xtc")

    write_samples_csv(all_samples, output_dir)

    duration = time.time() - start_time
    logger.info("Sampling complete. Total time: %.1f s", duration)

    # Save config used
    with open(f"{output_dir}/config_used.json", "w") as f:
        json.dump(config, f, indent=2)

    write_run_metadata(
        output_dir,
        {
            "sequence_length": sequence_length,
            "total_time_seconds": round(duration, 1),
            "num_replicas": temp_nums,
            "num_steps": total_steps,
            "num_samples": len(all_samples),
            "seed": seed,
        },
    )

    return {
        "samples_path": f"{output_dir}/samples.csv",
        "output_dir": output_dir,
        "total_time_seconds": round(duration, 1),
    }
