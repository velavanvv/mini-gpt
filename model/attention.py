"""
Query, Key, and Value (Q, K, V) Projections for Mini-GPT
=======================================================
Stage 3: Demonstrates how input embeddings are projected into
Query, Key, and Value vectors, and how similarity scores are calculated.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class QKVProjections(nn.Module):
    """
    Computes Query (Q), Key (K), and Value (V) projections
    from input embeddings X of shape (B, T, C).
    """

    def __init__(self, embed_dim: int, head_size: int):
        super().__init__()
        self.embed_dim = embed_dim
        self.head_size = head_size

        # Trainable projection matrices (no bias, as standard in modern GPTs)
        self.w_q = nn.Linear(embed_dim, head_size, bias=False)
        self.w_k = nn.Linear(embed_dim, head_size, bias=False)
        self.w_v = nn.Linear(embed_dim, head_size, bias=False)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            x: Tensor of shape (B, T, C)
               where B = Batch size, T = Sequence length, C = embed_dim

        Returns:
            Q, K, V: Three tensors each of shape (B, T, head_size)
        """
        B, T, C = x.shape
        assert C == self.embed_dim, f"Input dimension {C} does not match embed_dim {self.embed_dim}"

        # 1. Project input into Query, Key, and Value
        # Shape transition: (B, T, C) @ (C, head_size) -> (B, T, head_size)
        q = self.w_q(x)
        k = self.w_k(x)
        v = self.w_v(x)

        return q, k, v


class CausalSelfAttentionHead(nn.Module):
    """
    A single head of scaled causal self-attention.
    Prevents tokens from attending to future positions using a lower-triangular mask.
    """

    def __init__(self, embed_dim: int, head_size: int, block_size: int, dropout: float = 0.1):
        super().__init__()
        self.head_size = head_size
        self.qkv = QKVProjections(embed_dim=embed_dim, head_size=head_size)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv(x)  # Each: (B, T, head_size)

        # Scaled dot-product attention scores: (B, T, T)
        scale = 1.0 / math.sqrt(self.head_size)
        wei = (q @ k.transpose(-2, -1)) * scale

        # Apply causal mask so future tokens get weight 0 after softmax
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)

        # Weighted aggregation of values: (B, T, head_size)
        out = wei @ v
        return out


class MultiHeadAttention(nn.Module):
    """
    Multiple causal self-attention heads running in parallel, followed by
    concatenation, output projection, and dropout.
    """

    def __init__(self, embed_dim: int, num_heads: int, block_size: int, dropout: float = 0.1):
        super().__init__()
        assert embed_dim % num_heads == 0, (
            f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})"
        )
        head_size = embed_dim // num_heads
        self.heads = nn.ModuleList(
            [
                CausalSelfAttentionHead(
                    embed_dim=embed_dim,
                    head_size=head_size,
                    block_size=block_size,
                    dropout=dropout,
                )
                for _ in range(num_heads)
            ]
        )
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.cat([head(x) for head in self.heads], dim=-1)
        out = self.dropout(self.proj(out))
        return out


# ============================================================================
# SELF-TEST & VERIFICATION
# ============================================================================
if __name__ == "__main__":
    import os
    import sys

    # Set random seed for reproducible numbers
    torch.manual_seed(42)

    # 1. Simulate an input embedding tensor X:
    # Batch size B = 1, Sequence length T = 4, Embedding dim C = 64
    B, T, C = 1, 4, 64
    head_size = 16  # Dimension of Q, K, V per head (d_k)

    sample_words = ["Chef", "cooked", "spicy", "biryani"]
    x = torch.randn(B, T, C)

    print("=" * 65)
    print("STAGE 3: QUERY, KEY, AND VALUE PROJECTIONS VERIFICATION")
    print("=" * 65)
    print(f"Tokens in Sequence        : {sample_words}")
    print(f"Input Tensor X shape      : {list(x.shape)}  (B={B}, T={T}, C={C})")
    print(f"Head Size (d_k)           : {head_size}")

    # 2. Instantiate QKV projection module
    qkv_module = QKVProjections(embed_dim=C, head_size=head_size)

    # 3. Compute Q, K, V
    Q, K, V = qkv_module(x)

    print("\n--- Tensor Shapes ---")
    print(f"Query  (Q) Tensor shape   : {list(Q.shape)}  (B={B}, T={T}, d_k={head_size})")
    print(f"Key    (K) Tensor shape   : {list(K.shape)}  (B={B}, T={T}, d_k={head_size})")
    print(f"Value  (V) Tensor shape   : {list(V.shape)}  (B={B}, T={T}, d_k={head_size})")

    # 4. Demonstrate Query-Key Similarity Matrix calculation
    # To compute attention scores: Q @ K^T
    # Q shape: (B, T, d_k)
    # K^T shape: (B, d_k, T)
    # Result: (B, T, T) - a square matrix measuring how much each token attends to every token!
    K_transposed = K.transpose(-2, -1)  # Swap last two dimensions: (B, T, d_k) -> (B, d_k, T)
    raw_scores = Q @ K_transposed       # Batch matrix multiplication: (B, T, T)

    print(f"\n--- Query-Key Similarity Matrix (Q @ K^T) ---")
    print(f"K^T Tensor shape          : {list(K_transposed.shape)}  (B={B}, d_k={head_size}, T={T})")
    print(f"Raw Scores (Q @ K^T) shape: {list(raw_scores.shape)}  (B={B}, T={T}, T={T})")

    # Display the 4x4 similarity table
    print("\nRaw Compatibility Scores Table (How strongly queries match keys):")
    print(f"{'':10s} " + " ".join([f"{w:>9s}" for w in sample_words]))
    for i in range(T):
        row_str = " ".join([f"{raw_scores[0, i, j].item():9.3f}" for j in range(T)])
        print(f"{sample_words[i]:<10s} {row_str}")

    # 5. Strict Assertions
    assert Q.shape == (B, T, head_size), "Q shape mismatch!"
    assert K.shape == (B, T, head_size), "K shape mismatch!"
    assert V.shape == (B, T, head_size), "V shape mismatch!"
    assert raw_scores.shape == (B, T, T), "Raw scores (Q @ K^T) shape mismatch!"
    assert qkv_module.w_q.weight.requires_grad, "W_Q must be trainable!"

    print("\n✅ Verification PASSED: Q, K, and V correctly projected and similarity matrix verified!")

