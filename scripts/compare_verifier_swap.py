#!/usr/bin/env python3
"""对比"验证器 = 学生自己"(v4) 与"验证器 = Qwen3-1.7B"(v8) 的 DAG-val 各行。

输出四块：
  A. 验证结果本身：每题有几个候选、通过率、回落率（两个验证器的对比）；
  B. 六个 (学生 × 数据集) 格上四个条件的准确率与 Δ；
  C. 三集均值（DAG-val 各行的总体效应）；
  D. 换图题的配对检验（同一批图，仅"通过/不通过"的判定不同）。

用法：
  python scripts/compare_verifier_swap.py \
      --old-root workspace/dag_val_table/v4-studentverify \
      --new-root workspace/dag_val_table/v8-qwen17b-verifier \
      --old-verify workspace/dag_val_table/verify_v4 \
      --new-verify workspace/dag_val_table/verify_v8_qwen17b \
      --datasets SQA ARC GSM8K
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

CONDS = [("dag_llama", "DAG-val (llama)"), ("dag_qwen", "DAG-val (qwen)"),
         ("dag_mistral", "DAG-val (mistral)"), ("dag_val", "DAG-val (fused)")]
MODELS = [("gemma-7b-it", "gemma-7b-it"), ("mistral-7b", "mistral-7b")]


def mcnemar(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    try:
        from scipy.stats import binomtest
        return float(binomtest(min(b, c), n, 0.5, alternative="two-sided").pvalue)
    except Exception:
        from math import comb
        k = min(b, c)
        return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def load(root: Path, model: str, ds: str) -> dict:
    return json.loads((root / model / f"{ds}.json").read_text(encoding="utf-8"))


def acc(payload: dict, cond: str, idx: list[int] | None = None) -> float:
    s = payload["samples"][cond]
    idx = range(len(s)) if idx is None else idx
    return 100.0 * sum(bool(s[i]["is_correct"]) for i in idx) / max(len(list(idx)), 1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--old-root", required=True)
    ap.add_argument("--new-root", required=True)
    ap.add_argument("--old-verify", default=None)
    ap.add_argument("--new-verify", default=None)
    ap.add_argument("--old-verify-gsm8k", default=None,
                    help="GSM8K 的旧验证器输出（v5 那批从零重跑的图）；缺省时用 --old-verify")
    ap.add_argument("--datasets", nargs="+", default=["SQA", "ARC", "GSM8K"])
    ap.add_argument("--old-label", default="旧验证器")
    ap.add_argument("--new-label", default="Qwen3-1.7B 验证器")
    ap.add_argument("--markdown-out", default=None)
    args = ap.parse_args()

    old_root, new_root = Path(args.old_root), Path(args.new_root)
    old_v = Path(args.old_verify) if args.old_verify else None
    old_v_gsm = Path(args.old_verify_gsm8k) if args.old_verify_gsm8k else old_v
    new_v = Path(args.new_verify) if args.new_verify else None
    lines: list[str] = []

    def out(s: str = "") -> None:
        print(s)
        lines.append(s)

    if old_v and new_v:
        out(f"## A. 验证阶段：通过率 / 回落率（{args.old_label} → {args.new_label}）\n")
        out("| 学生+数据集 | 生成器 | 旧验证器通过率 | 新验证器通过率 | 旧回落 | 新回落 |")
        out("|---|---|---|---|---|---|")
        for model, _ in MODELS:
            for ds in args.datasets:
                vroot = old_v_gsm if ds == "GSM8K" else old_v
                vo = json.loads((vroot / model / f"{ds}.json").read_text(encoding="utf-8"))["stats"]
                vn = json.loads((new_v / model / f"{ds}.json").read_text(encoding="utf-8"))["stats"]
                for g in ("llama", "qwen", "mistral"):
                    po = 100 - vo["fallback_rate"][g]
                    pn = 100 - vn["fallback_rate"][g]
                    out(f"| {model} {ds} | {g} | {po:.1f}% | {pn:.1f}% | "
                        f"{vo['fallback_rate'][g]:.1f}% | {vn['fallback_rate'][g]:.1f}% |")
        out()

    out(f"## B. 四个 DAG-val 条件的准确率（{args.old_label} → {args.new_label}）\n")
    out("| 学生 | 数据集 | 条件 | 旧 | 新 | Δ |")
    out("|---|---|---|---|---|---|")
    means: dict[str, dict[str, list[float]]] = {c: {m: [] for m, _ in MODELS} for c, _ in CONDS}
    for model, _ in MODELS:
        for ds in args.datasets:
            po, pn = load(old_root, model, ds), load(new_root, model, ds)
            for cond, label in CONDS:
                a, b = acc(po, cond), acc(pn, cond)
                means[cond][model].append(b - a)
                out(f"| {model} | {ds} | {label} | {a:.1f} | {b:.1f} | {b - a:+.1f} |")
    out()

    out("## C. 三集均值\n")
    out("| 条件 | gemma 旧 → 新 (Δ) | mistral 旧 → 新 (Δ) |")
    out("|---|---|---|")
    for cond, label in CONDS:
        cells = []
        for model, _ in MODELS:
            olds = [acc(load(old_root, model, ds), cond) for ds in args.datasets]
            news = [acc(load(new_root, model, ds), cond) for ds in args.datasets]
            cells.append(f"{sum(olds) / len(olds):.1f} → {sum(news) / len(news):.1f} "
                         f"({sum(news) / len(news) - sum(olds) / len(olds):+.1f})")
        out(f"| {label} | {cells[0]} | {cells[1]} |")
    out()

    out(f"## D. 换图题上的配对检验（{args.new_label} 相对 {args.old_label}）\n")
    out("| 学生 | 数据集 | 条件 | 换图题数 | 仅旧对 | 仅新对 | Δ(pp) | p |")
    out("|---|---|---|---|---|---|---|---|")
    for model, _ in MODELS:
        for ds in args.datasets:
            po, pn = load(old_root, model, ds), load(new_root, model, ds)
            for cond, label in CONDS:
                idx = [i for i in range(len(po["rows"]))
                       if (po["rows"][i]["graphs"].get(cond) or "").strip()
                       != (pn["rows"][i]["graphs"].get(cond) or "").strip()]
                b = sum(1 for i in idx if po["samples"][cond][i]["is_correct"]
                        and not pn["samples"][cond][i]["is_correct"])
                c = sum(1 for i in idx if not po["samples"][cond][i]["is_correct"]
                        and pn["samples"][cond][i]["is_correct"])
                delta = acc(pn, cond, idx) - acc(po, cond, idx) if idx else 0.0
                out(f"| {model} | {ds} | {label} | {len(idx)} | {b} | {c} | {delta:+.1f} | "
                    f"{mcnemar(b, c):.3f} |")

    if args.markdown_out:
        p = Path(args.markdown_out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"\n[markdown] {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
