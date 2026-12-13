"""
WT-MD functions
"""
import torch
import torch.nn as nn
from pathlib import Path
import pickle
from msfold.sampling.mlp import MLP


def load_ckpt(path: Path, device) -> tuple[dict, dict]:
    """
    Load a checkpoint for a model and it's meta data.
    """
    path = Path(path)
    state = torch.load(path, map_location="cpu", weights_only=False)

    meta = state.get("meta")
    if meta is None:
        with open(path.parent / "meta.pkl", "rb") as f:
            meta = state["meta"] = pickle.load(f)

    model = MLP(
        meta["input_dim"],
        meta["hidden_dim"],
        meta["n_cv"],
        structure_vocab=meta.get("structure_vocab", 4101),
        sequence_vocab=meta.get("sequence_vocab", 33),
        embed_dim=meta.get("embed_dim", 16),
        dropout=meta.get("dropout", 0.0), # doesn't matter here
    ).to(device)

    model.load_state_dict(state["model"])
    model.eval()

    return model, meta


class MDBias(nn.Module):
    """
    Store all MD biasing stuff

    bias_potnetilas (V_k)

    sample centers (centers of deposited gaussian hills - CV space of all samples)
    heights (well tempered heights)

    nn.Module so that `.to(device)` moves the MLP and the hill buffers together, and
    `state_dict()` checkpoints the deposited hills.
    """
    def __init__(self, model, sigma: float, h: float, bias: float, n_cv: int):
        super().__init__()
        self.sigma = sigma
        self.h = h
        self.bias = bias

        self.mlp = model.eval().requires_grad_(False)

        # buffers: move with .to(device); reassigning via torch.cat keeps them registered
        self.register_buffer("centers", torch.empty(0, n_cv))  # (k, n_cv)
        self.register_buffer("heights", torch.empty(0))        # (k,)

    @torch.no_grad() # makes sures no graph built at all
    def bias_potentials(self, structure_tokens, return_cv: bool = False):
        """
        Computes V_k for structure tokens.
        Args:
            structure_tokens: (N, L) structure tokens for N samples.
            return_cv: also return the CV coordinates (N, n_cv).
        Uses:
            centers: (k, n_cv) running total of past hill center coordinates
            heights: (k) running total of past hills tempered heights
        Returns:
            v_k: (N,) bias potential. Zero when no hills have been deposited.
            samples: (N, n_cv) CV coordinates, only if return_cv.
        """
        samples = self.mlp(structure_tokens)                     # (N, n_cv)
        d = (samples.unsqueeze(-2) - self.centers) / self.sigma  # (N, k, n_cv), each past hill has a difference
        kernel = torch.exp(-0.5 * (d * d).sum(dim=-1))           # (N, k)
        v_k = (self.heights * kernel).sum(dim=-1)                # (N,)

        return (v_k, samples) if return_cv else v_k

    def tempered_height(self, v_k):
        """
        temper the hill height for each sample
        Args:
            v_k: (N) bias potential for each sample.
        """
        return self.h* torch.exp(-v_k /(self.bias -1))

    def deposit_hills(self, structure_tokens,):
        """
        update the hill for every buffered sample. This can be called every thre steps  

        Update self.centers and self.heights

        Args:
            structure_tokens: (N, L) where N is the number of samples buffered since the last deposit and L is the sequence length
        Returns:
            v_k: bias potential for this deposit 
        """
        # for the first run (no bias yet, V = 0) the height will end up being h such that V_1 = b_0
        v_k, samples = self.bias_potentials(structure_tokens, return_cv=True)
        h_k_next = self.tempered_height(v_k) 
        
        self.centers = torch.cat([self.centers, samples])
        self.heights = torch.cat([self.heights, h_k_next])

        return v_k
    

#TODO: secondary structure bias potential
# 
def secondary_structure_bias_potential(protein, client, mean, sigma):
    """
    Apply a potential that penalizes sturctures which move away from the target ensemble distribution
    Args:
        ss: secondary structure from client.decode(protein)
    """
    ss_logits = client.logits(protein, LogitsConfig(secondary_structure=True)).logits.secondary_structure

    length = torch.isin(ss, torch.tensor(CAN_SS_ID, device=ss.device)).sum()
    coils = torch.isin(ss, torch.tensor(SS8_COIL_IDS, device=ss.device)).sum(-1)
    frac = coils / length

    return torch.exp(-0.5 *((frac - mean)/ sigma)**2)



