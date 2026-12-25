"""
Text Generation (Inference) for Mini-GPT
========================================
Stage 8: Loads a saved checkpoint, rebuilds the tokenizer and MiniGPT model,
and generates text autoregressively from a prompt.
"""

import argparse
import os
import sys
from typing import Optional

import torch

# Allow running directly as `python generation/generate.py` from repo root
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import config
from model.gpt import MiniGPT
from tokenizer.tokenizer import CharTokenizer


def resolve_path(path: str) -> str:
    return path if os.path.isabs(path) else os.path.join(PROJECT_ROOT, path)


def generate_text(
    prompt: str = "The chef ",
    max_new_tokens: int = 200,
    temperature: float = 0.8,
    top_k: Optional[int] = 10,
    checkpoint_path: str = "checkpoints/mini_gpt.pt",
    device: str = config.DEVICE,
    seed: Optional[int] = 42,
) -> str:
    if seed is not None:
        torch.manual_seed(seed)

    full_ckpt_path = resolve_path(checkpoint_path)
    if not os.path.exists(full_ckpt_path):
        raise FileNotFoundError(
            f"Checkpoint not found at {full_ckpt_path}. Run `python training/train.py` first."
        )

    checkpoint = torch.load(full_ckpt_path, map_location=device, weights_only=True)
    tokenizer = CharTokenizer("".join(checkpoint["chars"]))

    model = MiniGPT(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    unknown_chars = sorted(set(ch for ch in prompt if ch not in tokenizer.stoi))
    if unknown_chars:
        raise ValueError(
            f"Prompt contains characters not in the model vocabulary: {unknown_chars}"
        )

    if prompt:
        start_ids = tokenizer.encode(prompt)
    else:
        start_ids = [0]

    context = torch.tensor([start_ids], dtype=torch.long, device=device)
    output_ids = model.generate(
        context,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
    )[0].tolist()

    return tokenizer.decode(output_ids)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate text from a trained Mini-GPT checkpoint.")
    parser.add_argument("--prompt", default="The chef ", help="Starting prompt text.")
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=200,
        help="Number of new characters to generate.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.8,
        help="Sampling temperature (lower = more deterministic).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Restrict sampling to top-k tokens (set 0 to disable).",
    )
    parser.add_argument(
        "--checkpoint",
        default="checkpoints/mini_gpt.pt",
        help="Path to saved checkpoint.",
    )
    parser.add_argument("--device", default=config.DEVICE, help="Device: cpu, mps, or cuda.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    top_k = args.top_k if args.top_k > 0 else None
    text = generate_text(
        prompt=args.prompt,
        max_new_tokens=args.max_tokens,
        temperature=args.temperature,
        top_k=top_k,
        checkpoint_path=args.checkpoint,
        device=args.device,
        seed=args.seed,
    )

    print("=" * 65)
    print("STAGE 8: MINI-GPT TEXT GENERATION")
    print("=" * 65)
    print(text)
    print("=" * 65)


if __name__ == "__main__":
    main()
