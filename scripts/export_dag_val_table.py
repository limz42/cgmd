#!/usr/bin/env python3
"""把 dag-val 的逐数据集结果导出成 table/dag-val.txt 的表格形态。

避免手工抄数字：六个条件 × 七数据集 + 均值 + 验证不通过率。

用法：
  python scripts/export_dag_val_table.py --root workspace/dag_val_table/v3-n1000 \
      --out ../../table/dag-val-n1000.txt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

DATASETS = ["SQA", "CSQA", "ARC", "MATH", "GSM8K", "ANLI", "Date"]
ROWS = [
    ("只给问题", "zero_shot"),
    ("给问题和未经验证的图（llama）", "dag_gen"),
    ("给问题和未经验证的图（qwen）", "dag_gen_qwen"),
    ("给问题和未经验证的图（mistral）", "dag_gen_mistral"),
    ("给问题和经过验证的图", "dag_val"),
    ("给问题和经过llama验证的图", "dag_llama"),
    ("给问题和经过qwen验证的图", "dag_qwen"),
    ("给问题和经过mistral验证的图", "dag_mistral"),
]
MODEL_TITLE = {"gemma-7b-it": "gemma-7b-it", "mistral-7b": "mistral-7b"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--models", nargs="+", default=["gemma-7b-it", "mistral-7b"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--ref-root", default=None,
                    help="额外输出一行参考结果：该目录下直接放 <DS>.json（只取 zero_shot）")
    ap.add_argument("--ref-title", default="Qwen3-1.7B")
    args = ap.parse_args()

    root = Path(args.root)
    lines = ["dag有效性实验", ""]
    ns = {}
    verify = None
    for model in args.models:
        data = {}
        for ds in DATASETS:
            p = root / model / f"{ds}.json"
            if p.exists():
                data[ds] = json.loads(p.read_text(encoding="utf-8"))
        if not data:
            continue
        ds_list = [d for d in DATASETS if d in data]
        ns = {d: data[d]["n"] for d in ds_list}
        if verify is None:
            verify = {d: data[d].get("verify_fail") or {} for d in ds_list}

        lines.append("\t" + MODEL_TITLE.get(model, model) + "\t" + "\t".join(ds_list) + "\tAvg")
        for label, cond in ROWS:
            cells, accs = [], []
            for ds in ds_list:
                c = data[ds]["conditions"].get(cond)
                if not c:
                    cells.append("-")
                    continue
                cells.append(f"{c['accuracy'] * 100:.2f}")
                accs.append(c["accuracy"])
            if not accs:      # 该条件在结果目录里整体不存在（如七数据集旧表没有 gen 变种）
                continue
            avg = f"{sum(accs) / len(accs) * 100:.2f}"
            lines.append(f"{label}\t{cond}\t" + "\t".join(cells) + f"\t{avg}")
        lines.append("")

    if args.ref_root:
        rr = Path(args.ref_root)
        ref = {ds: json.loads((rr / f"{ds}.json").read_text(encoding="utf-8"))
               for ds in DATASETS if (rr / f"{ds}.json").exists()}
        if ref:
            ref_ds = [d for d in DATASETS if d in ref]
            lines.append("\t" + args.ref_title + "\t" + "\t".join(ref_ds) + "\tAvg")
            cells, accs = [], []
            for ds in ref_ds:
                c = ref[ds]["conditions"].get("zero_shot")
                if not c:
                    cells.append("-")
                    continue
                cells.append(f"{c['accuracy'] * 100:.2f}")
                accs.append(c["accuracy"])
            avg = f"{sum(accs) / len(accs) * 100:.2f}" if accs else "-"
            lines.append("只给问题\tzero_shot\t" + "\t".join(cells) + f"\t{avg}")
            lines.append("")

    lines.append("生成器验证不通过率（该生成器在此题无任何候选通过验证的比例，%）")
    header = "\t".join(["", ""] + [d for d in DATASETS if d in ns] + ["合计"])
    lines.append(header)
    tot_n = sum(ns.values())
    for name, key in (("qwen (Qwen3.5-4B)", "qwen"),
                      ("llama (Llama-3.1-8B)", "llama"),
                      ("mistral (Mistral-7B)", "mistral")):
        cells, tot = [], 0
        for ds in DATASETS:
            if ds not in ns:
                continue
            v = (verify or {}).get(ds, {}).get(key, 0)
            tot += v
            cells.append(f"{v / ns[ds] * 100:.1f}")
        lines.append("\t".join([name, ""] + cells + [f"{tot / tot_n * 100:.1f}"]))
    lines.append("分母：" + "，".join(f"{d}={n}" for d, n in ns.items()))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\n写入: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
