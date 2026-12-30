#!/usr/bin/env python3
"""按题配对比较"未验证图（dag_gen / dag_gen_<gen>）"与"该生成器验证后的图（dag_<gen>）"。

输出三列：
  same : 两个条件注入的图逐字相同（纯解码噪声对照），n 与净差
  diff : 图被验证换掉的题，n、未验证→验证后准确率、净差、McNemar 精确二项 p

用法：
  python scripts/analyze_gen_variants.py \
      --root workspace/dag_val_table/v4-studentverify \
      --datasets SQA ARC GSM8K
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

PAIRS = [("llama", "dag_gen", "dag_llama"),
         ("qwen", "dag_gen_qwen", "dag_qwen"),
         ("mistral", "dag_gen_mistral", "dag_mistral")]


def mcnemar(b: int, c: int) -> float:
    """b/c 为两种方向的翻转题数，精确二项检验（双侧）。"""
    n = b + c
    if n == 0:
        return 1.0
    try:
        from scipy.stats import binomtest
        return float(binomtest(min(b, c), n, 0.5, alternative="two-sided").pvalue)
    except Exception:  # 没有 scipy 时用 math.comb 精确算
        from math import comb
        k = min(b, c)
        tail = sum(comb(n, i) for i in range(k + 1)) / 2 ** n
        return min(1.0, 2 * tail)


def correct_flags(d: dict, cond: str) -> list[bool]:
    """按题目下标对齐（GSM8K 里有重复题干，不能按 question 字符串配对）。"""
    samples = d.get("samples", {}).get(cond) or []
    rows = d.get("rows") or []
    assert len(samples) == len(rows), f"{cond}: samples {len(samples)} != rows {len(rows)}"
    # 注意：samples 里保存的题干被截断到 200 字符，所以按下标对齐、用前缀校验题序
    bad = sum(1 for a, b in zip(samples, rows)
              if not b["question"].startswith(a["question"]))
    assert bad == 0, f"{cond}: {bad} 条题序不一致"
    return [bool(s.get("is_correct")) for s in samples]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="workspace/dag_val_table/v4-studentverify")
    ap.add_argument("--models", nargs="+", default=["gemma-7b-it", "mistral-7b"])
    ap.add_argument("--datasets", nargs="+", default=["SQA", "ARC", "GSM8K"])
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    root = Path(args.root)
    payload = {}
    print(f"{'model':11s} {'ds':6s} {'gen':8s} {'fb n':>5s} {'same n':>7s} {'same Δ':>7s} "
          f"{'diff n':>7s} {'before':>7s} {'after':>7s} {'Δ':>6s} {'p':>7s}")
    for model in args.models:
        for ds in args.datasets:
            d = json.loads((root / model / f"{ds}.json").read_text(encoding="utf-8"))
            for gen, cond_u, cond_v in PAIRS:
                have = d.get("samples") or {}
                if not have.get(cond_u) or not have.get(cond_v):
                    continue
                cu, cv = correct_flags(d, cond_u), correct_flags(d, cond_v)
                same_n = diff_n = 0
                same_u = same_v = diff_u = diff_v = 0
                b = c = 0
                for i, (ok_u, ok_v) in enumerate(zip(cu, cv)):
                    gu = (d["rows"][i].get("graphs") or {}).get(cond_u) or ""
                    gv = (d["rows"][i].get("graphs") or {}).get(cond_v) or ""
                    if gu == gv:
                        same_n += 1
                        same_u += ok_u
                        same_v += ok_v
                    else:
                        diff_n += 1
                        diff_u += ok_u
                        diff_v += ok_v
                        if ok_u and not ok_v:
                            b += 1
                        elif ok_v and not ok_u:
                            c += 1
                fb_n = sum(1 for r in d["rows"]
                           if (r.get("verify_failed") or {}).get(gen))
                same_d = (same_v - same_u) / same_n * 100 if same_n else float("nan")
                diff_d = (diff_v - diff_u) / diff_n * 100 if diff_n else float("nan")
                p = mcnemar(b, c) if diff_n else float("nan")
                print(f"{model:11s} {ds:6s} {gen:8s} {fb_n:5d} {same_n:7d} {same_d:+7.1f} "
                      f"{diff_n:7d} {diff_u / diff_n * 100 if diff_n else float('nan'):7.1f} "
                      f"{diff_v / diff_n * 100 if diff_n else float('nan'):7.1f} "
                      f"{diff_d:+6.1f} {p:7.3f}")
                payload[f"{model}/{ds}/{gen}"] = {
                    "verify_failed_n": fb_n,
                    "same_n": same_n, "same_delta_pp": round(same_d, 2) if same_n else None,
                    "diff_n": diff_n,
                    "diff_before_pct": round(diff_u / diff_n * 100, 2) if diff_n else None,
                    "diff_after_pct": round(diff_v / diff_n * 100, 2) if diff_n else None,
                    "diff_delta_pp": round(diff_d, 2) if diff_n else None,
                    "mcnemar_p": None if diff_n == 0 else round(p, 4),
                    "flip_b": b, "flip_c": c,
                }
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(payload, indent=2, ensure_ascii=False),
                                       encoding="utf-8")
        print(f"写入 {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
