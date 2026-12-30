#!/usr/bin/env python3
"""把"某一格从零重跑"的结果合并回规范结果文件。

只替换指定的 condition（默认 dag_gen / dag_llama）：分数、样本、以及 rows 里该条件的注入图；
其余条件（dag_val / dag_qwen / dag_mistral / zero_shot）与它们的图、样本、统计一律不动。
验证统计只替换 llama 那三个字段（fallback / no_candidate / fallback_rate），因为重跑只重做了
llama 这一列的判定与图，其它生成器的验证结果没有换。

用法：
  python scripts/merge_cell_rerun.py \
      --canonical workspace/dag_val_table/v4-studentverify/mistral-7b/GSM8K.json \
      --fresh     workspace/dag_val_table/v5-fresh-gsm8k/mistral-7b/GSM8K.json \
      --conditions dag_gen dag_llama \
      --backup-dir workspace/dag_val_table/backup_v4_before_v5
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description="把某格的重跑结果并回规范文件（只动指定条件）")
    ap.add_argument("--canonical", required=True)
    ap.add_argument("--fresh", required=True)
    ap.add_argument("--conditions", nargs="+", default=["dag_gen", "dag_llama"])
    ap.add_argument("--backup-dir", default=None)
    ap.add_argument("--note", default="")
    ap.add_argument("--graphs-desc", default="Llama-3.1-8B 重新生成（dag_gen_llama_v2）")
    ap.add_argument("--verification-desc", default="学生重新判定（verify_v5）")
    ap.add_argument("--skip-verify-stats", action="store_true",
                    help="本次没有重做验证：不要用 fresh 里的验证统计覆盖规范文件"
                         "（fresh 可能读的是旧 verify 根目录）")
    args = ap.parse_args()

    cp, fp = Path(args.canonical), Path(args.fresh)
    old = json.loads(cp.read_text(encoding="utf-8"))
    new = json.loads(fp.read_text(encoding="utf-8"))

    if old["dataset"] != new["dataset"]:
        raise SystemExit("数据集不一致")
    if len(old["rows"]) != len(new["rows"]):
        raise SystemExit("题数不一致")
    for a, b in zip(old["rows"], new["rows"]):
        if a["question"] != b["question"]:
            raise SystemExit("题目顺序不一致，拒绝合并")

    if args.backup_dir:
        bd = Path(args.backup_dir)
        bd.mkdir(parents=True, exist_ok=True)
        stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        shutil.copy2(cp, bd / f"{cp.parent.name}__{cp.stem}.{stamp}.json")
        print(f"备份 -> {bd / (cp.parent.name + '__' + cp.stem + '.' + stamp + '.json')}")

    for cond in args.conditions:
        if cond not in new["conditions"]:
            raise SystemExit(f"fresh 里没有条件 {cond}")
        old["conditions"][cond] = new["conditions"][cond]
        if cond in new.get("samples", {}):
            old.setdefault("samples", {})[cond] = new["samples"][cond]

    # rows 里只换这两条的注入图
    for a, b in zip(old["rows"], new["rows"]):
        for cond in args.conditions:
            if cond in b["graphs"]:
                a["graphs"][cond] = b["graphs"][cond]

    # llama 的验证统计（通过/回落题数会随重做验证而变）
    if args.skip_verify_stats:
        new = {k: v for k, v in new.items() if k not in ("verify_fail", "verify_stats")}
    if "verify_fail" in old and "verify_fail" in new:
        if "llama" in new["verify_fail"]:
            old["verify_fail"]["llama"] = new["verify_fail"]["llama"]
    st_old, st_new = old.get("verify_stats"), new.get("verify_stats")
    if isinstance(st_old, dict) and isinstance(st_new, dict):
        for key in ("fallback", "no_candidate", "fallback_rate"):
            if isinstance(st_old.get(key), dict) and isinstance(st_new.get(key), dict) \
                    and "llama" in st_new[key]:
                st_old[key]["llama"] = st_new[key]["llama"]

    entry = {
        "from": str(fp),
        "conditions": list(args.conditions),
        "date": dt.datetime.now().strftime("%Y-%m-%d %H:%M"),
        "graphs": args.graphs_desc,
        "verification": args.verification_desc,
        "note": args.note,
    }
    # 保留历次合并记录（旧字段 cell_rerun 指向最近一次）
    old.setdefault("cell_reruns", [])
    if old.get("cell_rerun"):
        old["cell_reruns"].append(old["cell_rerun"])
    old["cell_reruns"].append(entry)
    old["cell_rerun"] = entry
    cp.write_text(json.dumps(old, indent=2, ensure_ascii=False), encoding="utf-8")

    for cond in args.conditions:
        o, n = old["conditions"][cond], new["conditions"][cond]
        print(f"{cond:10s} 旧 {o.get('accuracy'):.4f} → 新 {n['accuracy']:.4f} "
              f"({n['correct']}/{n['total']})")
    if "verify_fail" in new:
        print(f"llama 回落题数 {new['verify_fail'].get('llama')}")
    print(f"写入 {cp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
