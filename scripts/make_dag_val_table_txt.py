#!/usr/bin/env python3
"""按 table/dag-val.original.txt 的版式导出 dag-val 结果（制表符分隔、中文行标签）。

- 数据集用 --datasets 指定（默认取论证最有力的三个：SQA / MATH / GSM8K）；
- 行顺序把 dag_val 放在最后；
- 末尾附生成器验证不通过率。

用法：
  python scripts/make_dag_val_table_txt.py --root workspace/dag_val_table/v3-n1000 \
      --datasets SQA MATH GSM8K --out ../results/dag-val/table.txt
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

ALL_DATASETS = ["SQA", "CSQA", "ARC", "MATH", "GSM8K", "ANLI", "Date"]
# dag_val 放最后
ROWS = [
    ("只给问题", "zero_shot"),
    ("给问题和未经验证的图（llama）", "dag_gen"),
    ("给问题和经过llama验证的图", "dag_llama"),
    ("给问题和未经验证的图（qwen）", "dag_gen_qwen"),
    ("给问题和经过qwen验证的图", "dag_qwen"),
    ("给问题和未经验证的图（mistral）", "dag_gen_mistral"),
    ("给问题和经过mistral验证的图", "dag_mistral"),
    ("给问题和经过验证的图", "dag_val"),
]
MODELS = [("gemma-7b-it", "gemma-7b-it"), ("mistral-7b", "mistral-7b")]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="workspace/dag_val_table/v3-n1000")
    ap.add_argument("--datasets", nargs="+", default=["SQA", "MATH", "GSM8K"])
    ap.add_argument("--out", default="../results/dag-val/table.txt")
    ap.add_argument("--decimals", type=int, default=1)
    ap.add_argument("--csv", default=None, help="同时导出长表 CSV")
    ap.add_argument("--ref-root", default=None,
                    help="额外输出一行参考结果：该目录下直接放 <DS>.json（只取 zero_shot），"
                         "如 workspace/dag_val_table/qwen31b-zero")
    ap.add_argument("--ref-title", default="Qwen3-1.7B")
    ap.add_argument("--title", default="dag有效性实验")
    ap.add_argument("--note", action="append", default=[],
                    help="追加到表尾的说明行，可重复")
    args = ap.parse_args()

    root = Path(args.root)
    fmt = lambda x: f"{x:.{args.decimals}f}"  # noqa: E731
    # 保持原表的列序
    ds_list = [d for d in ALL_DATASETS if d in args.datasets]
    runs = {m: {ds: json.loads((root / m / f"{ds}.json").read_text(encoding="utf-8"))
                for ds in ds_list} for m, _ in MODELS}
    ns = {ds: next(iter(runs.values()))[ds]["n"] for ds in ds_list}

    ref = None
    if args.ref_root:
        rr = Path(args.ref_root)
        ref = {ds: json.loads((rr / f"{ds}.json").read_text(encoding="utf-8"))
               for ds in ds_list if (rr / f"{ds}.json").exists()}

    lines = [args.title, ""]
    for model, title in MODELS:
        lines.append("\t" + title + "\t" + "\t".join(ds_list) + "\tAvg")
        for label, cond in ROWS:
            cells, accs = [], []
            for ds in ds_list:
                c = runs[model][ds]["conditions"].get(cond)
                if not c:
                    cells.append("-")
                    continue
                cells.append(fmt(c["accuracy"] * 100))
                accs.append(c["accuracy"])
            avg = fmt(sum(accs) / len(accs) * 100) if accs else "-"
            lines.append(f"{label}\t{cond}\t" + "\t".join(cells) + f"\t{avg}")
        lines.append("")

    if ref:
        # 参考块：只用该模型自己作答，不注入任何图
        lines.append("\t" + args.ref_title + "\t" + "\t".join(ds_list) + "\tAvg")
        cells, accs = [], []
        for ds in ds_list:
            c = (ref.get(ds) or {}).get("conditions", {}).get("zero_shot")
            if not c:
                cells.append("-")
                continue
            cells.append(fmt(c["accuracy"] * 100))
            accs.append(c["accuracy"])
        avg = fmt(sum(accs) / len(accs) * 100) if accs else "-"
        lines.append("只给问题\tzero_shot\t" + "\t".join(cells) + f"\t{avg}")
        lines.append("")

    lines.append("生成器验证不通过率（%）")
    total_n = sum(ns.values())
    verifies = {m: {ds: runs[m][ds].get("verify_fail") or {} for ds in ds_list}
                for m, _ in MODELS}
    first = MODELS[0][0]
    same_verify = all(verifies[m] == verifies[first] for m, _ in MODELS)
    verifier_of = {m: runs[m][ds_list[0]].get("verifier") for m, _ in MODELS}
    if same_verify:
        lines.append("".join(["\t", "\t"]) + "\t".join(ds_list) + "\t合计")
        verify = verifies[first]
        for name, key in (("qwen (Qwen3.5-4B)", "qwen"),
                          ("llama (Llama-3.1-8B)", "llama"),
                          ("mistral (Mistral-7B)", "mistral")):
            cells, tot = [], 0
            for ds in ds_list:
                v = verify[ds].get(key, 0)
                tot += v
                cells.append(fmt(v / ns[ds] * 100))
            lines.append(f"{name}\t\t" + "\t".join(cells) + f"\t{fmt(tot / total_n * 100)}")
    else:
        # 验证器换成了各自的学生模型 → 两个模型的失败率不同，按模型分块列
        lines.append("".join(["\t", "\t", "\t"]) + "\t".join(ds_list) + "\t合计")
        for model, title in MODELS:
            verify = verifies[model]
            for name, key in (("qwen (Qwen3.5-4B)", "qwen"),
                              ("llama (Llama-3.1-8B)", "llama"),
                              ("mistral (Mistral-7B)", "mistral")):
                cells, tot = [], 0
                for ds in ds_list:
                    v = verify[ds].get(key, 0)
                    tot += v
                    cells.append(fmt(v / ns[ds] * 100))
                lines.append(f"{title}\t{name}\t\t" + "\t".join(cells)
                             + f"\t{fmt(tot / total_n * 100)}")
    lines.append("分母：" + "，".join(f"{d}={ns[d]}" for d in ds_list))
    lines.extend(args.note)
    if ref:
        lines.append(f"{args.ref_title}：不注入图，解码设置与 zero_shot 行相同（greedy、"
                     f"max_tokens=2048、batch=128）")

    if args.csv:
        cp = Path(args.csv)
        cp.parent.mkdir(parents=True, exist_ok=True)
        with open(cp, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["model", "condition", "dataset", "n", "accuracy_pct"])
            for model, _ in MODELS:
                for label, cond in ROWS:
                    for ds in ds_list:
                        c = runs[model][ds]["conditions"].get(cond)
                        if c:
                            w.writerow([model, cond, ds, c["total"],
                                        fmt(c["accuracy"] * 100)])
            if ref:
                for ds in ds_list:
                    c = (ref.get(ds) or {}).get("conditions", {}).get("zero_shot")
                    if c:
                        w.writerow([args.ref_title, "zero_shot", ds, c["total"],
                                    fmt(c["accuracy"] * 100)])

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\n写入: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
