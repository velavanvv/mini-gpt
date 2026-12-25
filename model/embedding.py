"""
Token and Positional Embeddings for Mini-GPT
============================================
Stage 2: Converts discrete integer token IDs into rich, continuous vectors
with positional awareness.
"""

import torch
import torch.nn as nn


class GPTEmbedding(nn.Module):
    """
    Combines:
    1. Token Embeddings: maps vocabulary token IDs -> d_model dimensional vectors.
    2. Positional Embeddings: maps sequence position IDs (0, 1, ..., T-1) -> d_model dimensional vectors.
    """

    def __init__(self, vocab_size: int, embed_dim: int, block_size: int, dropout: float = 0.1):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.block_size = block_size

        # 1. Trainable Token Embedding lookup table: [vocab_size, embed_dim]
        self.token_embeddings = nn.Embedding(vocab_size, embed_dim)

        # 2. Trainable Positional Embedding lookup table: [block_size, embed_dim]
        self.position_embeddings = nn.Embedding(block_size, embed_dim)

        # 3. Dropout layer for regularization (prevents overfitting)
        self.dropout = nn.Dropout(dropout)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """
        Args:
            idx: Tensor of token IDs with shape (B, T)
                 where B = Batch size, T = Sequence length (Time dimension)

        Returns:
            Tensor of shape (B, T, C)
                 where C = embed_dim (Channel / Feature dimension)
        """
        B, T = idx.shape
        assert T <= self.block_size, f"Cannot forward sequence of length {T}, block size is {self.block_size}"

        # 1. Look up token embeddings: (B, T) -> (B, T, C)
        tok_emb = self.token_embeddings(idx)

        # 2. Generate position indices: [0, 1, 2, ..., T-1] on the same device as idx
        device = idx.device
        pos_indices = torch.arange(0, T, dtype=torch.long, device=device)  # shape (T)

        # 3. Look up positional embeddings: (T) -> (T, C)
        pos_emb = self.position_embeddings(pos_indices)

        # 4. Add token embeddings and positional embeddings together
        # (B, T, C) + (T, C) -> PyTorch automatically broadcasts (T, C) across batch dimension B
        x = tok_emb + pos_emb

        # 5. Apply dropout
        x = self.dropout(x)

        return x


# ============================================================================
# SELF-TEST & VERIFICATION
# ============================================================================
if __name__ == "__main__":
    import os
    import sys

    # Add parent directory to path to import tokenizer and config
    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
    from tokenizer.tokenizer import CharTokenizer
    import config

    # Set random seed for reproducibility
    torch.manual_seed(42)

    # 1. Load sample dataset and build tokenizer
    with open("data/input.txt", "r", encoding="utf-8") as f:
        raw_text = f.read()
    tokenizer = CharTokenizer(raw_text)

    # 2. Example 1: Single sequence demonstration (as required in Stage 2 spec)
    # Token IDs: [2, 5, 8, 3] -> (1, 4)
    sample_ids = torch.tensor([[2, 5, 8, 3]], dtype=torch.long)
    print("=" * 65)
    print("STAGE 2: TOKEN & POSITIONAL EMBEDDINGS VERIFICATION")
    print("=" * 65)
    print(f"Sample Token IDs Tensor shape : {list(sample_ids.shape)}  (Batch=1, Length=4)")
    print(f"Sample Token IDs Values       : {sample_ids.tolist()[0]}")

    # Initialize embedding module with config hyperparameters
    embed_layer = GPTEmbedding(
        vocab_size=tokenizer.vocab_size,
        embed_dim=config.EMBED_DIM,      # 64
        block_size=config.BLOCK_SIZE,    # 64
        dropout=0.0                      # 0.0 for clean deterministic test output
    )

    # Forward pass
    output = embed_layer(sample_ids)

    print(f"\nEmbedding Output Tensor shape : {list(output.shape)}  (Batch=1, Length=4, Channels=64)")
    print(f"First token's vector (first 6 dims): {[round(v, 4) for v in output[0, 0, :6].tolist()]}")

    # 3. Example 2: Batched multi-sequence verification (Batch=2, Length=8)
    batch_sentences = ["I am a h", "The chef"]
    batch_ids = torch.tensor([tokenizer.encode(s) for s in batch_sentences], dtype=torch.long)
    print(f"\n--- Batch Demonstration ---")
    print(f"Batch Sentences               : {batch_sentences}")
    print(f"Batch Input Tensor shape      : {list(batch_ids.shape)}  (B=2, T=8)")

    batch_output = embed_layer(batch_ids)
    print(f"Batch Output Tensor shape     : {list(batch_output.shape)}  (B=2, T=8, C=64)")

    # 4. Assertions to verify correctness
    assert output.shape == (1, 4, config.EMBED_DIM), "Output shape mismatch on single sequence!"
    assert batch_output.shape == (2, 8, config.EMBED_DIM), "Output shape mismatch on batch sequence!"
    assert embed_layer.token_embeddings.weight.requires_grad, "Token embeddings must be trainable parameters!"
    assert embed_layer.position_embeddings.weight.requires_grad, "Positional embeddings must be trainable parameters!"

    print("\n✅ Verification PASSED: Token IDs successfully transformed into trainable positional vectors!")

