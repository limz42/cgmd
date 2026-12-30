#!/usr/bin/env python3
"""Orchestrate a self-distillation experiment.

Flow (n = number of self-distillation iterations):

  Phase 0  (baseline):  split fused data → A (gold) + B (target)
                        SFT(A) → model_0 → eval

  Phase k  (k=1..n):    self_distill(B, teacher=model_{k-1}) → B_k
                        merge(A, B_k) → train_data
                        SFT(train_data) → model_k → eval

  Upper bound:          SFT(A + B_original) → eval
                        (shows whether self-distillation beats original B data)

All artifacts are saved under workspace/self_distill/{dataset}/iter{k}/.

Usage:
    # Full experiment (3 iterations + upper bound)
    python scripts/run_self_distill.py --dataset MATH --iterations 3

    # Resume from a specific phase (skip earlier phases)
    python scripts/run_self_distill.py --dataset MATH --iterations 3 --start-phase 1

    # Quick smoke test
    python scripts/run_self_distill.py --dataset GSM8K_smoke --iterations 1
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
VENV_INFER = str(REPO / ".venv-infer" / "bin" / "python")


# --------------------------------------------------------------------- helpers
def run(cmd: list[str], cwd: str | Path = REPO, env: dict | None = None) -> str:
    """Run a command, stream output, return captured stdout."""
    print(f"\n{'='*70}\n[run] {' '.join(str(c) for c in cmd)}\n{'='*70}", flush=True)
    full_env = os.environ.copy()
    if env:
        full_env.update(env)
    result = subprocess.run(cmd, cwd=str(cwd), env=full_env, capture_output=False)
    if result.returncode != 0:
        raise RuntimeError(f"Command failed (rc={result.returncode}): {' '.join(cmd)}")
    return ""


def load_json(path: Path) -> list:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def merge_json(parts: list[Path], output: Path):
    """Concatenate multiple JSON arrays into one file."""
    merged = []
    for part in parts:
        merged.extend(load_json(part))
    save_json(merged, output)
    print(f"[merge] {len(parts)} parts -> {len(merged)} samples -> {output}")


def copy_adapter(src: Path, dest: Path):
    """Copy LoRA adapter directory."""
    if dest.exists():
        shutil.rmtree(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, dest)
    print(f"[copy] adapter {src} -> {dest}")


def find_eval_results(eval_cwd: Path = REPO / "eval") -> Path | None:
    """Find the most recent results.json under eval/results/."""
    pattern = "results/**/results.json"
    matches = sorted(eval_cwd.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
    return matches[0] if matches else None


def read_accuracy(results_path: Path) -> dict | None:
    """Read accuracy from an eval results.json."""
    try:
        data = load_json(results_path)
        if isinstance(data, list) and data:
            entry = data[0]
            return {
                "dataset": entry.get("dataset", "?"),
                "accuracy": entry.get("accuracy", 0),
                "correct": entry.get("correct", 0),
                "total": entry.get("total_samples", 0),
            }
    except Exception as e:
        print(f"[warn] could not read accuracy: {e}")
    return None


# --------------------------------------------------------------------- phases
def do_split(fused_path: Path, a_path: Path, b_path: Path, ratio: float, seed: int):
    run([
        sys.executable, "scripts/split_dataset.py",
        "--input", str(fused_path),
        "--output-a", str(a_path),
        "--output-b", str(b_path),
        "--ratio", str(ratio),
        "--seed", str(seed),
    ])


def do_self_distill(b_path: Path, output: Path, model_path: str, lora_path: Path,
                     temperature: float, gpu_mem: float):
    run([
        VENV_INFER, "scripts/self_distill.py",
        "--input", str(b_path),
        "--output", str(output),
        "--model-path", model_path,
        "--lora-path", str(lora_path),
        "--temperature", str(temperature),
        "--gpu-memory-utilization", str(gpu_mem),
        "--max-model-len", "4096",
        "--batch-size", "32",
        "--max-tokens", "1024",
        "--repetition-penalty", "1.08",
        "--on-filter-fail", "skip",
        "--filter-by-gold",
    ], env={"VLLM_USE_FLASHINFER_SAMPLER": "0"})


def do_train_eval(dataset: str, train_input: Path):
    """Call run.py for train + eval with a specific training data file."""
    run([
        sys.executable, "run.py",
        "--dataset", dataset,
        "--stages", "train", "eval",
        "--train-input", str(train_input),
    ])


def save_iter_results(iter_dir: Path, adapter_path: Path, phase_name: str):
    """Copy adapter and eval results to iteration directory."""
    # Copy adapter.
    if adapter_path.exists():
        copy_adapter(adapter_path, iter_dir / "adapter")
    else:
        print(f"[warn] adapter not found at {adapter_path}")

    # Copy eval results.
    results = find_eval_results()
    if results:
        summary = read_accuracy(results)
        shutil.copy2(results, iter_dir / "eval_results.json")
        if summary:
            print(f"[{phase_name}] accuracy: {summary['accuracy']:.4f} "
                  f"({summary['correct']}/{summary['total']})")
    else:
        print(f"[warn] no eval results found")


# --------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--iterations", type=int, default=3)
    ap.add_argument("--ratio", type=float, default=0.5, help="split ratio for A")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model-path", default="/workspace/models/google/gemma-7b-it",
                    help="base model path for self-distillation teacher")
    ap.add_argument("--temperature", type=float, default=0.0,
                    help="generation temperature (0.0 = greedy)")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.5)
    ap.add_argument("--start-phase", type=int, default=0,
                    help="skip phases before this (0=split, 1..n=iterations, "
                         "99=upper bound)")
    ap.add_argument("--skip-upper-bound", action="store_true")
    args = ap.parse_args()

    dataset = args.dataset
    n_iters = args.iterations

    # Paths.
    work = REPO / "workspace" / "self_distill" / dataset
    fused_path = REPO / "data-generate" / "fusion" / "data" / "output" / f"{dataset}_fused.json"
    a_path = work / "A.json"
    b_path = work / "B.json"

    # Standard adapter output path (where train writes).
    # train/adapters/{model}/{dataset}/multi_task/final
    adapter_path = REPO / "train" / "adapters" / "gemma-7b-it" / dataset / "multi_task" / "final"

    if not fused_path.exists():
        print(f"[error] fused data not found: {fused_path}")
        return 1

    # Phase 0: split + baseline SFT(A).
    if args.start_phase <= 0:
        print(f"\n{'#'*70}\n# Phase 0: split + SFT(A) baseline\n{'#'*70}")
        do_split(fused_path, a_path, b_path, args.ratio, args.seed)

        iter0 = work / "iter0"
        train_data = iter0 / "train_data.json"
        merge_json([a_path], train_data)

        do_train_eval(dataset, train_data)
        save_iter_results(iter0, adapter_path, "iter0 (A baseline)")

    # Phases 1..n: self-distill + merge + train + eval.
    for k in range(1, n_iters + 1):
        if args.start_phase > k:
            continue

        print(f"\n{'#'*70}\n# Phase {k}: self-distill (teacher=model_{k-1})\n{'#'*70}")
        iter_dir = work / f"iter{k}"
        iter_dir.mkdir(parents=True, exist_ok=True)

        # Self-distill: teacher = previous iteration's adapter.
        teacher = work / f"iter{k-1}" / "adapter"
        if not teacher.exists():
            print(f"[error] teacher adapter not found: {teacher}")
            print("        Run phase 0 first, or use --start-phase.")
            return 1

        generated_b = iter_dir / "generated_B.json"
        do_self_distill(b_path, generated_b, args.model_path, teacher,
                        args.temperature, args.gpu_memory_utilization)

        # Merge A + generated_B.
        train_data = iter_dir / "train_data.json"
        merge_json([a_path, generated_b], train_data)

        # Train + eval.
        do_train_eval(dataset, train_data)
        save_iter_results(iter_dir, adapter_path, f"iter{k} (A+B_{k})")

    # Upper bound: SFT(A + B_original).
    if not args.skip_upper_bound and args.start_phase <= 99:
        print(f"\n{'#'*70}\n# Upper bound: SFT(A + B_original)\n{'#'*70}")
        ub_dir = work / "upper_bound"
        ub_dir.mkdir(parents=True, exist_ok=True)

        train_data = ub_dir / "train_data.json"
        merge_json([a_path, b_path], train_data)

        do_train_eval(dataset, train_data)
        save_iter_results(ub_dir, adapter_path, "upper_bound (A+B_original)")

    # Summary.
    print(f"\n{'='*70}\n# Summary\n{'='*70}")
    print(f"dataset: {dataset}, iterations: {n_iters}, split: {args.ratio} (seed={args.seed})")
    print(f"temperature: {args.temperature}")

    for name in [f"iter{k}" for k in range(n_iters + 1)] + (["upper_bound"] if not args.skip_upper_bound else []):
        results = work / name / "eval_results.json"
        summary = read_accuracy(results)
        if summary:
            print(f"  {name:20s}: {summary['accuracy']:.4f} ({summary['correct']}/{summary['total']})")
        else:
            print(f"  {name:20s}: (no results)")


if __name__ == "__main__":
    main()
