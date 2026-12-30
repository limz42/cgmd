#!/usr/bin/env python3
"""Split a fused dataset into two halves (A for gold SFT, B for self-distillation).

The split preserves all original fields. Both output files have the same JSON
structure as the input — only the sample list is partitioned.

Usage:
    python scripts/split_dataset.py \
        --input  data-generate/fusion/data/output/MATH_fused.json \
        --output-a workspace/self_distill/MATH_A.json \
        --output-b workspace/self_distill/MATH_B.json \
        --ratio 0.5 --seed 42
"""
import argparse
import json
import random
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True, help="fused dataset JSON")
    ap.add_argument("--output-a", required=True, help="output A half (gold SFT)")
    ap.add_argument("--output-b", required=True, help="output B half (self-distill)")
    ap.add_argument("--ratio", type=float, default=0.5,
                    help="fraction for A (default 0.5 = 50/50 split)")
    ap.add_argument("--seed", type=int, default=42, help="random seed")
    args = ap.parse_args()

    with open(args.input, "r", encoding="utf-8") as f:
        data = json.load(f)

    n = len(data)
    indices = list(range(n))
    rng = random.Random(args.seed)
    rng.shuffle(indices)

    n_a = int(n * args.ratio)
    a_indices = set(indices[:n_a])
    b_indices = indices[n_a:]

    part_a = [data[i] for i in sorted(a_indices)]
    part_b = [data[i] for i in b_indices]

    for path, part in [(args.output_a, part_a), (args.output_b, part_b)]:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(part, f, ensure_ascii=False, indent=2)

    print(f"split: {n} samples -> A={len(part_a)} B={len(part_b)} "
          f"(ratio={args.ratio}, seed={args.seed})")
    print(f"  A -> {args.output_a}")
    print(f"  B -> {args.output_b}")


if __name__ == "__main__":
    main()
