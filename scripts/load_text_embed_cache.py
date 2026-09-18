#!/usr/bin/env python3
"""Load precomputed FastWAM text embedding caches (Wan2.2 T5, 4096-d per token)."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

DEFAULT_PROMPT = (
    "A video recorded from a robot's point of view executing the following instruction: {task}"
)
DEFAULT_CACHE_DIR = Path(__file__).resolve().parents[1] / "data/text_embeds_cache/robotwin_test"
DEFAULT_CONTEXT_LEN = 128
DEFAULT_ENC_ID = "wan22ti2v5b"


def prompt_to_cache_path(
    prompt: str,
    cache_dir: Path,
    context_len: int = DEFAULT_CONTEXT_LEN,
    enc_id: str = DEFAULT_ENC_ID,
) -> Path:
    hashed = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    return cache_dir / f"{hashed}.t5_len{context_len}.{enc_id}.pt"


def load_text_embed_cache(
    prompt: str | None = None,
    task: str | None = None,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    context_len: int = DEFAULT_CONTEXT_LEN,
    enc_id: str = DEFAULT_ENC_ID,
    pool: str | None = None,
) -> dict[str, torch.Tensor]:
    """Load cached text encoder output for a prompt or raw task string.

    Returns dict with:
      - context: [L, 4096] token embeddings (bfloat16)
      - mask: [L] bool, True = valid token
      - pooled: [4096] optional mean over valid tokens (if pool='mean')
    """
    if prompt is None and task is None:
        raise ValueError("Provide either `prompt` or `task`.")
    if prompt is None:
        prompt = DEFAULT_PROMPT.format(task=task)

    cache_path = prompt_to_cache_path(prompt, Path(cache_dir), context_len, enc_id)
    if not cache_path.exists():
        raise FileNotFoundError(
            f"Cache not found: {cache_path}\n"
            f"Run: python scripts/precompute_text_embeds.py with matching data config."
        )

    payload = torch.load(cache_path, map_location="cpu")
    context = payload["context"].float()
    mask = payload["mask"].bool()

    if context.ndim != 2:
        raise ValueError(f"Expected context [L, D], got {tuple(context.shape)}")
    if mask.ndim != 1:
        raise ValueError(f"Expected mask [L], got {tuple(mask.shape)}")
    if context.shape[0] != context_len:
        raise ValueError(f"context_len mismatch: expected {context_len}, got {context.shape[0]}")
    if context.shape[1] != 4096:
        raise ValueError(f"Expected text_dim=4096, got {context.shape[1]}")

    result = {"context": context, "mask": mask, "prompt": prompt, "cache_path": str(cache_path)}

    if pool == "mean":
        valid = context[mask]
        if valid.numel() == 0:
            raise ValueError("No valid tokens in mask.")
        result["pooled"] = valid.mean(dim=0)

    return result


def load_task_from_dataset(task_index: int, dataset_dir: Path) -> str:
    tasks_path = dataset_dir / "meta" / "tasks.jsonl"
    with tasks_path.open("r", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            if int(record["task_index"]) == task_index:
                return str(record["task"])
    raise KeyError(f"task_index {task_index} not found in {tasks_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Load FastWAM text embedding cache")
    parser.add_argument("--cache-dir", type=str, default=str(DEFAULT_CACHE_DIR))
    parser.add_argument("--task", type=str, help="Raw task instruction (without DEFAULT_PROMPT wrapper)")
    parser.add_argument("--prompt", type=str, help="Full prompt string (overrides --task)")
    parser.add_argument(
        "--task-index",
        type=int,
        help="Load task from dataset meta/tasks.jsonl by index",
    )
    parser.add_argument(
        "--dataset-dir",
        type=str,
        default="/mnt/data/oss/data/dataset/robotwin2.0-fastwam-select/hanging_mug",
    )
    parser.add_argument("--pool", type=str, choices=["mean"], help="Also return mean-pooled [4096] vector")
    parser.add_argument("--save", type=str, help="Save loaded tensors to .pt (context, mask, optional pooled)")
    args = parser.parse_args()

    task = args.task
    if args.task_index is not None:
        task = load_task_from_dataset(args.task_index, Path(args.dataset_dir))
        print(f"task_index {args.task_index}: {task[:120]}...")

    data = load_text_embed_cache(
        prompt=args.prompt,
        task=task,
        cache_dir=args.cache_dir,
        pool=args.pool,
    )

    print(f"cache:   {data['cache_path']}")
    print(f"context: {tuple(data['context'].shape)}  (L=128, D=4096, Wan2.2 T5)")
    print(f"mask:    {tuple(data['mask'].shape)}, valid tokens: {int(data['mask'].sum())}")
    if "pooled" in data:
        print(f"pooled:  {tuple(data['pooled'].shape)}")

    if args.save:
        save_payload = {k: v for k, v in data.items() if isinstance(v, torch.Tensor)}
        torch.save(save_payload, args.save)
        print(f"saved -> {args.save}")


if __name__ == "__main__":
    main()
