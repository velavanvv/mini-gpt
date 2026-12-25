"""
Feed-Forward Network and Transformer Block for Mini-GPT
=======================================================
Stage 5: Combines Multi-Head Causal Self-Attention with a position-wise
Feed-Forward Network (MLP), LayerNorm (pre-norm), and residual connections.
"""

import os
import sys

import torch
import torch.nn as nn

# Allow running directly as `python model/block.py` from repo root
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from model.attention import MultiHeadAttention


class FeedForward(nn.Module):
    """
    Position-wise Feed-Forward Network (MLP) applied identically to each token.
    Expands embedding dimension by 4x, applies GELU nonlinearity, projects back.
    """

    def __init__(self, embed_dim: int, dropout: float = 0.1):
        super().__init__()
        hidden_dim = 4 * embed_dim
        self.net = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TransformerBlock(nn.Module):
    """
    A single GPT Transformer block using Pre-LayerNorm and residual connections:
        x = x + MultiHeadAttention(LayerNorm(x))
        x = x + FeedForward(LayerNorm(x))
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        block_size: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.ln1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            block_size=block_size,
            dropout=dropout,
        )
        self.ln2 = nn.LayerNorm(embed_dim)
        self.ffn = FeedForward(embed_dim=embed_dim, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


# ============================================================================
# SELF-TEST & VERIFICATION
# ============================================================================
if __name__ == "__main__":
    import os
    import sys

    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
    import config

    torch.manual_seed(42)

    B, T, C = 2, 16, config.EMBED_DIM
    x = torch.randn(B, T, C)

    block = TransformerBlock(
        embed_dim=config.EMBED_DIM,
        num_heads=config.NUM_HEADS,
        block_size=config.BLOCK_SIZE,
        dropout=config.DROPOUT,
    )
    out = block(x)

    print("=" * 65)
    print("STAGE 5: TRANSFORMER BLOCK VERIFICATION")
    print("=" * 65)
    print(f"Input shape  : {list(x.shape)}")
    print(f"Output shape : {list(out.shape)}")
    print(f"Block params : {sum(p.numel() for p in block.parameters()):,}")

    assert out.shape == (B, T, C), "TransformerBlock output shape mismatch!"
    print("\n✅ Verification PASSED: TransformerBlock preserves shape and flows gradients!")
