"""
WT-MD functions
"""
import torch
import torch.nn as nn
from dataclasses import dataclass
from pathlib import Path
import pickle

import mdtraj as md
import numpy as np
from esm.utils.residue_constants import atom_order as ATOM_ORDER
from esm.utils.structure.protein_chain import ProteinChain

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
    def __init__(self, model, sigma, h: float, bias: float, n_cv: int):
        super().__init__()
        self.h = h
        self.bias = bias

        self.mlp = model.eval().requires_grad_(False)

        # buffers: move with .to(device)
        self.register_buffer("sigma", torch.as_tensor(sigma, dtype=torch.float32)) # (1, n_cv) allows for different sigma in different CV dimensions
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
            v_k: (N,) bias potential for this deposit.
            samples: (N, n_cv) the hill centers just appended.
            h_k_next: (N,) the tempered hill heights just appended.
        """
        # for the first run (no bias yet, V = 0) the height will end up being h such that V_1 = b_0
        v_k, samples = self.bias_potentials(structure_tokens, return_cv=True)
        h_k_next = self.tempered_height(v_k)

        self.centers = torch.cat([self.centers, samples])
        self.heights = torch.cat([self.heights, h_k_next])

        return v_k, samples, h_k_next
    

# atom37 slots for the backbone atoms DSSP needs.
_NCACO = [ATOM_ORDER[a] for a in ("N", "CA", "C", "O")]


@dataclass
class SSContext:
    """
    Attributes:
        decoder: StructureTokenDecoder from client.get_structure_decoder().
        topology: mdtraj Topology with N, CA, C, O per residue (n_res residues).
        n_res: Number of real residues, i.e. L without BOS/EOS.
    """
    decoder: nn.Module #from client.get_structure_decoder() to enable batching
    topology: md.Topology
    n_res: int


def build_ss_context(client, n_res: int) -> SSContext:
    """
    cached decoder + topology context 

    Args:
        n_res: Number of real residues (sequence length without BOS/EOS)

    Returns:
        SSContext
    """
    topology = md.Topology()
    chain = topology.add_chain()
    # DSSP only reads backbone geometry, so residue identity is irrelevant.
    for _ in range(n_res):
        residue = topology.add_residue("GLY", chain)
        for name, symbol in (("N", "N"), ("CA", "C"), ("C", "C"), ("O", "O")):
            topology.add_atom(name, md.element.Element.getBySymbol(symbol), residue)

    return SSContext(
        decoder=client.get_structure_decoder(), topology=topology, n_res=n_res
    )


@torch.no_grad()
def decode_backbone(ss_ctx: SSContext, structure_tokens: torch.Tensor) -> np.ndarray:
    """
    Decode structure tokens to N/CA/C/O coordinates batch wise. cast to bf16
    Args:
        structure_tokens: (B, L+2) structure tokens with BOS/EOS, no mask tokens.
    Returns:
        (B, L, 4, 3) coordinates ordered N, CA, C, O, in angstrom.
    """
    with torch.autocast(structure_tokens.device.type, dtype=torch.bfloat16, enabled=structure_tokens.device.type == "cuda"):
        out = ss_ctx.decoder.decode(structure_tokens)

    bb = out["bb_pred"][:, 1:-1].float().cpu()  # (B, L, 3, 3), BOS/EOS dropped

    chains = [
        ProteinChain.from_backbone_atom_coordinates(bb[i]).infer_oxygen()
        for i in range(bb.shape[0])
    ]
    return np.stack([c.atom37_positions[:, _NCACO] for c in chains]) # covnert from atom37 to esm tokens


@torch.no_grad()
def coil_fraction(ss_ctx: SSContext, structure_tokens: torch.Tensor) -> torch.Tensor:
    """
    Args:
        structure_tokens: (B, L+2) structure tokens with BOS/EOS, no mask tokens.

    Returns:
        (B,) coil fraction
    """
    xyz = decode_backbone(ss_ctx, structure_tokens)  # (B, L, 4, 3) angstrom
    # mdtraj wants nanometres and one flat atom axis.
    xyz = (xyz.reshape(xyz.shape[0], ss_ctx.n_res * 4, 3) / 10.0).astype(np.float32)

    dssp = md.compute_dssp(md.Trajectory(xyz, ss_ctx.topology), simplified=True)

    return torch.from_numpy((dssp == "C").mean(-1)).to(
        device=structure_tokens.device, dtype=torch.float32
    )


@torch.no_grad()
def secondary_structure_bias_potential(ss_ctx, structure_tokens, mean, sigma):
    """
    Energy that penalizes structures whose coil fraction moves away from the target ensemble distribution.

    Args:
        ss_ctx: SSContext from build_ss_context.
        structure_tokens: (N, L+2) structure tokens with BOS/EOS, no mask tokens.
        mean, sigma: target coil fraction and its width.
    Returns:
        (N,) energy.
    """
    coil_frac = coil_fraction(ss_ctx, structure_tokens)
    return 0.5 * ((coil_frac - mean) / sigma) ** 2

'''

from esm.utils.constants.esm3 import SSE_8CLASS_TO_3CLASS_MAP
from esm.sdk.api import LogitsConfig
SS3_COIL_IDS = [i +3 for i,v in enumerate(list(SSE_8CLASS_TO_3CLASS_MAP.values())) if v == "C"]   # special tokens [<pad>,<motif>,<unk>,H,E,C]


@torch.no_grad()
def secondary_structure_bias_potential(client, protein, mean, sigma):
    """
    Energy that penalizes structures whose coil fraction moves away from the target ensemble distribution.
   
    protein.secondary_structure must be None. Use a deterministic choice of SS logits.
    Args:
        protein: batched protein tensor, structure (N, L+2) with BOS/EOS.
        mean, sigma: target coil fraction and its width.
    Returns:
        (N,) energy.
    """
    ss_logits = client.logits(protein, LogitsConfig(secondary_structure=True)).logits.secondary_structure

    ss= ss_logits[:, 1:-1, 3:].argmax(-1) + 3  # (N, L) real SS8 ids only, drop BOS/EOS
    coil_frac = torch.isin(ss, torch.tensor(SS3_COIL_IDS, device=ss.device)).float().mean(-1)  # (N,)

    return 0.5 * ((coil_frac - mean) / sigma) ** 2'''

