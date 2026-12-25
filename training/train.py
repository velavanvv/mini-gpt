"""
Training Pipeline for Mini-GPT
==============================
Stage 7: Loads text data, builds train/val batches, trains MiniGPT with AdamW,
evaluates train/val loss periodically, and saves a checkpoint for inference.
"""

import argparse
import os
import sys
from typing import Dict, Tuple

import torch

# Allow running directly as `python training/train.py` from repo root
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import config
from model.gpt import MiniGPT
from tokenizer.tokenizer import CharTokenizer


def get_batch(
    data: torch.Tensor,
    batch_size: int,
    block_size: int,
    device: str,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sample a random batch of input sequences (x) and shifted targets (y)."""
    max_start = len(data) - block_size
    if max_start <= 0:
        raise ValueError(
            f"Data split length ({len(data)}) must be greater than block_size ({block_size})."
        )
    ix = torch.randint(max_start, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in ix]).to(device)
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in ix]).to(device)
    return x, y


@torch.no_grad()
def estimate_loss(
    model: MiniGPT,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    batch_size: int,
    block_size: int,
    eval_iters: int,
    device: str,
) -> Dict[str, float]:
    """Estimate mean train and validation loss without gradient tracking."""
    out: Dict[str, float] = {}
    model.eval()
    for split, split_data in (("train", train_data), ("val", val_data)):
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            xb, yb = get_batch(split_data, batch_size, block_size, device)
            _, loss = model(xb, yb)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def resolve_path(path: str) -> str:
    return path if os.path.isabs(path) else os.path.join(PROJECT_ROOT, path)


def train(
    data_path: str = config.DATA_PATH,
    checkpoint_path: str = "checkpoints/mini_gpt.pt",
    max_iters: int = config.MAX_ITERS,
    eval_interval: int = config.EVAL_INTERVAL,
    eval_iters: int = config.EVAL_ITERS,
    batch_size: int = config.BATCH_SIZE,
    learning_rate: float = config.LEARNING_RATE,
    device: str = config.DEVICE,
    seed: int = 42,
) -> str:
    torch.manual_seed(seed)

    full_data_path = resolve_path(data_path)
    with open(full_data_path, "r", encoding="utf-8") as f:
        text = f.read()

    tokenizer = CharTokenizer(text)
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)

    # Train/val split (90% / 10%)
    n = int(0.9 * len(data))
    train_data = data[:n]
    val_data = data[n:]

    if len(val_data) <= config.BLOCK_SIZE:
        raise ValueError(
            f"Validation split is too small ({len(val_data)} tokens) for "
            f"BLOCK_SIZE={config.BLOCK_SIZE}. Add more text to {data_path} or reduce BLOCK_SIZE."
        )

    model_config = {
        "vocab_size": tokenizer.vocab_size,
        "embed_dim": config.EMBED_DIM,
        "block_size": config.BLOCK_SIZE,
        "num_heads": config.NUM_HEADS,
        "num_layers": config.NUM_LAYERS,
        "dropout": config.DROPOUT,
    }
    model = MiniGPT(**model_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    num_params = sum(p.numel() for p in model.parameters())
    print("=" * 65)
    print("STAGE 7: MINI-GPT TRAINING PIPELINE")
    print("=" * 65)
    print(f"Data file        : {full_data_path} ({len(data):,} tokens)")
    print(f"Train / Val      : {len(train_data):,} / {len(val_data):,} tokens")
    print(f"Vocab size       : {tokenizer.vocab_size}")
    print(f"Model parameters : {num_params:,}")
    print(f"Device           : {device}")
    print(f"Max iterations   : {max_iters}")
    print("-" * 65)

    last_losses = {"train": float("nan"), "val": float("nan")}
    for step in range(max_iters):
        if step % eval_interval == 0 or step == max_iters - 1:
            last_losses = estimate_loss(
                model=model,
                train_data=train_data,
                val_data=val_data,
                batch_size=batch_size,
                block_size=config.BLOCK_SIZE,
                eval_iters=eval_iters,
                device=device,
            )
            print(
                f"Step {step:5d} | train loss: {last_losses['train']:.4f} | "
                f"val loss: {last_losses['val']:.4f}"
            )

        xb, yb = get_batch(train_data, batch_size, config.BLOCK_SIZE, device)
        _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    # Final evaluation after the last optimizer step
    last_losses = estimate_loss(
        model=model,
        train_data=train_data,
        val_data=val_data,
        batch_size=batch_size,
        block_size=config.BLOCK_SIZE,
        eval_iters=eval_iters,
        device=device,
    )
    print(
        f"Final      | train loss: {last_losses['train']:.4f} | "
        f"val loss: {last_losses['val']:.4f}"
    )

    full_ckpt_path = resolve_path(checkpoint_path)
    os.makedirs(os.path.dirname(full_ckpt_path), exist_ok=True)
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "model_config": model_config,
        "chars": tokenizer.chars,
        "iter": max_iters,
        "train_loss": last_losses["train"],
        "val_loss": last_losses["val"],
    }
    torch.save(checkpoint, full_ckpt_path)
    print(f"\n✅ Saved checkpoint to {full_ckpt_path}")
    return full_ckpt_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Mini-GPT and save a checkpoint.")
    parser.add_argument("--data", default=config.DATA_PATH, help="Path to training text file.")
    parser.add_argument(
        "--checkpoint",
        default="checkpoints/mini_gpt.pt",
        help="Output checkpoint path.",
    )
    parser.add_argument("--iters", type=int, default=config.MAX_ITERS, help="Training steps.")
    parser.add_argument(
        "--eval-interval",
        type=int,
        default=config.EVAL_INTERVAL,
        help="Steps between loss evaluations.",
    )
    parser.add_argument(
        "--eval-iters",
        type=int,
        default=config.EVAL_ITERS,
        help="Batches averaged per loss evaluation.",
    )
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE, help="Batch size.")
    parser.add_argument("--lr", type=float, default=config.LEARNING_RATE, help="Learning rate.")
    parser.add_argument("--device", default=config.DEVICE, help="Device: cpu, mps, or cuda.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    train(
        data_path=args.data,
        checkpoint_path=args.checkpoint,
        max_iters=args.iters,
        eval_interval=args.eval_interval,
        eval_iters=args.eval_iters,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        device=args.device,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
