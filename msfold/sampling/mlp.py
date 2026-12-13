import torch
import torch.nn as nn

TOKEN_VOCAB = 4096 + 5  # VQ-VAE codebook + MASK/EOS/BOS/PAD/CHAINBREAK (matches enhanced_sampling)
SEQUENCE_VOCAB = 33


class MLPBlock(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        dropout: float = 0.0,
    ):
        super().__init__()

        self.block = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class MLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        structure_vocab: int = TOKEN_VOCAB,
        sequence_vocab: int = SEQUENCE_VOCAB,
        embed_dim: int = 16,
        dropout: float = 0.0,
        use_sequence: bool = False,
    ):
        """
        Multi-Layer Perceptron (MLP) with embedding layer on discrete structure tokens. Each token ID is mapped to a learned embedding and flattened and fed to the MLP.
        Args:
            input_dim: Number of tokens per structure (depends on the number of residues per protein).
            output_dim: Number of principal components to predict.
        """
        super().__init__()

        self.structure_embed = nn.Embedding(
            structure_vocab,
            embed_dim,
        )
        self.sequence_embed = nn.Embedding(sequence_vocab, embed_dim)

        self.mlp_input_dim = input_dim * embed_dim
        self.mlp_block = MLPBlock(
            input_dim=self.mlp_input_dim,
            hidden_dim=hidden_dim,
            output_dim=output_dim,
            dropout=dropout,
        )

        self.use_sequence = use_sequence

    def forward(self, tokens: torch.Tensor, sequence: torch.Tensor | None = None) -> torch.Tensor:
        x = self.structure_embed(tokens).flatten(start_dim=1)

        if self.use_sequence: # should never use this
            x = x + self.sequence_embed(sequence).flatten(start_dim=1)
            # (B, input_dim *embed_dim)

        return self.mlp_block(x)
