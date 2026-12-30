#!/usr/bin/env python3
"""把多次"按生成器各自的验证器"跑出来的验证产物合并成一个可融合/可解码的目录。

用途（变体 "自己验证自己生成的图"）：
  llama 候选用 Llama-3.1-8B 验证 → verify_self_llama/<DS>.json
  qwen  候选用 Qwen3.5-4B  验证 → verify_qwen4b/<DS>.json（只取 qwen 部分）
  mistral 候选用 Mistral-7B 验证 → verify_student_mistral/<DS>.json（只取 mistral 部分）
合并后 rows[i].passing 同时含三种候选，fuse/解码脚本即可照常消费。

用法：
  python scripts/merge_verify_dirs.py --out DIR --dataset SQA \
      --source llama=DIR_A --source qwen=DIR_B --source mistral=DIR_C \
      [--label "self-verify"]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def load(root: Path, ds: str):
    return json.loads((root / f"{ds}.json").read_text(encoding="utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--source", action="append", required=True,
                    help="gen=DIR；可重复，gen 取该目录里同名分组的 passing/graphs")
    ap.add_argument("--label", default="")
    args = ap.parse_args()

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    sources = {}
    for spec in args.source:
        gen, _, d = spec.partition("=")
        if gen not in ("qwen", "llama", "mistral"):
            raise SystemExit(f"未知生成器 {gen!r}")
        sources[gen] = Path(d)

    # 每个来源目录必须存在该数据集
    payloads = {g: load(d, args.dataset) for g, d in sources.items()}
    base = payloads[list(sources)[0]]
    rows_out = []
    for i, r0 in enumerate(base["rows"]):
        row = {"question": r0["question"], "gold_answer": r0["gold_answer"],
               "graphs": {}, "verify_failed": {}, "passing": {}, "detail": {}}
        for gen, pay in payloads.items():
            r = pay["rows"][i]
            if r["question"] != row["question"]:
                raise SystemExit(f"题目顺序不一致：{gen} 第 {i} 行")
            row["graphs"][f"dag_{gen}"] = (r.get("graphs") or {}).get(f"dag_{gen}") or ""
            row["verify_failed"][gen] = bool((r.get("verify_failed") or {}).get(gen))
            row["passing"][gen] = list((r.get("passing") or {}).get(gen) or [])
            row["detail"][gen] = (r.get("detail") or {}).get(gen) or {}
        rows_out.append(row)

    stats = {"n": len(rows_out), "sources": {g: str(d) for g, d in sources.items()},
             "fallback": {}, "no_candidate": {}, "fallback_rate": {}, "passed": 0}
    for gen, pay in payloads.items():
        st = pay.get("stats") or {}
        stats["fallback"][gen] = (st.get("fallback") or {}).get(gen, 0)
        stats["no_candidate"][gen] = (st.get("no_candidate") or {}).get(gen, 0)
        stats["passed"] += (st.get("passed") or 0)
    n = max(len(rows_out), 1)
    stats["fallback_rate"] = {g: round((stats["fallback"][g] + stats["no_candidate"][g]) / n * 100, 2)
                              for g in sources}
    payload = {"dataset": args.dataset,
               "student": args.label or "+".join(f"{g}:{d}" for g, d in sources.items()),
               "verifier": "+".join(f"{g}:{payloads[g].get('verifier')}" for g in sources),
               "rows": rows_out, "stats": stats}
    (out_root / f"{args.dataset}.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[{args.dataset}] merged {len(rows_out)} 行 → {out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
