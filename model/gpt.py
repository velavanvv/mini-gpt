"""
Full Mini-GPT Language Model
============================
Stage 6: Assembles Token/Positional Embeddings, stacked Transformer Blocks,
final LayerNorm, Language Model Head, cross-entropy loss, and generation.
"""

import os
import sys
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# Allow running directly as `python model/gpt.py` from repo root
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from model.block import TransformerBlock
from model.embedding import GPTEmbedding


class MiniGPT(nn.Module):
    """Decoder-only Transformer language model (Mini-GPT)."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        block_size: int,
        num_heads: int,
        num_layers: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.block_size = block_size
        self.num_heads = num_heads
        self.num_layers = num_layers

        self.embedding = GPTEmbedding(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            block_size=block_size,
            dropout=dropout,
        )
        self.blocks = nn.Sequential(
            *[
                TransformerBlock(
                    embed_dim=embed_dim,
                    num_heads=num_heads,
                    block_size=block_size,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )
        self.ln_f = nn.LayerNorm(embed_dim)
        self.lm_head = nn.Linear(embed_dim, vocab_size)

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Args:
            idx: Token IDs of shape (B, T).
            targets: Optional target token IDs of shape (B, T).

        Returns:
            logits: Shape (B, T, vocab_size).
            loss: Scalar cross-entropy loss if targets provided, else None.
        """
        x = self.embedding(idx)     # (B, T, C)
        x = self.blocks(x)          # (B, T, C)
        x = self.ln_f(x)            # (B, T, C)
        logits = self.lm_head(x)    # (B, T, vocab_size)

        loss = None
        if targets is not None:
            B, T, V = logits.shape
            loss = F.cross_entropy(logits.view(B * T, V), targets.view(B * T))

        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Autoregressively generates new token IDs given a context tensor idx (B, T).
        """
        for _ in range(max_new_tokens):
            # Crop context to the maximum block size supported by the model
            idx_cond = idx[:, -self.block_size :]

            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-6)

            if top_k is not None:
                k = min(top_k, logits.size(-1))
                top_vals, _ = torch.topk(logits, k)
                logits[logits < top_vals[:, [-1]]] = float("-inf")

            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)

        return idx


# ============================================================================
# SELF-TEST & VERIFICATION
# ============================================================================
if __name__ == "__main__":
    import os
    import sys

    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
    import config

    torch.manual_seed(42)

    vocab_size = 40
    model = MiniGPT(
        vocab_size=vocab_size,
        embed_dim=config.EMBED_DIM,
        block_size=config.BLOCK_SIZE,
        num_heads=config.NUM_HEADS,
        num_layers=config.NUM_LAYERS,
        dropout=config.DROPOUT,
    )

    B, T = 2, 16
    idx = torch.randint(0, vocab_size, (B, T))
    targets = torch.randint(0, vocab_size, (B, T))

    logits, loss = model(idx, targets)
    generated = model.generate(idx[:1, :4], max_new_tokens=10)

    print("=" * 65)
    print("STAGE 6: FULL MINI-GPT MODEL VERIFICATION")
    print("=" * 65)
    print(f"Total parameters : {sum(p.numel() for p in model.parameters()):,}")
    print(f"Logits shape     : {list(logits.shape)}")
    print(f"Initial loss     : {loss.item():.4f}  (expected ~ln({vocab_size}) = {torch.log(torch.tensor(float(vocab_size))).item():.4f})")
    print(f"Generated shape  : {list(generated.shape)}")

    assert logits.shape == (B, T, vocab_size), "Logits shape mismatch!"
    assert loss is not None and torch.isfinite(loss), "Loss should be finite!"
    assert generated.shape == (1, 14), "Generated sequence shape mismatch!"
    print("\n✅ Verification PASSED: MiniGPT forward pass, loss, and generation work!")
