#!/usr/bin/env python3
"""汇总 dag-val 有效性表的逐数据集结果。

读取 workspace/dag_val_table/<model>/<DS>.json，输出：
 1) 与 table/dag-val.txt 同形的表格（两行块）
 2) 相对 zero_shot 的差值表
 3) 每个条件的 n（MATH/Date 因"三模型候选齐全"的约束会少于 200）
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

CONDITIONS = ["zero_shot", "dag_gen", "dag_val", "dag_qwen", "dag_llama", "dag_mistral"]
LABELS = {
    "zero_shot": ("只给问题", "zero_shot"),
    "dag_gen": ("给问题和未经验证的图", "dag_gen"),
    "dag_val": ("给问题和经过验证的图（三模型融合）", "dag_val"),
    "dag_qwen": ("经过 qwen(Qwen3.5-4B) 验证的图", "dag_qwen"),
    "dag_llama": ("经过 llama(Llama-3.1-8B) 验证的图", "dag_llama"),
    "dag_mistral": ("经过 mistral(Mistral-7B) 验证的图", "dag_mistral"),
}
DATASETS = ["SQA", "CSQA", "ARC", "MATH", "GSM8K", "ANLI", "Date"]


def load(root: Path, model: str) -> dict[str, dict]:
    out = {}
    for ds in DATASETS:
        p = root / model / f"{ds}.json"
        if not p.exists():
            continue
        out[ds] = json.loads(p.read_text(encoding="utf-8"))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="workspace/dag_val_table")
    ap.add_argument("--models", nargs="+", default=["gemma-7b-it", "mistral-7b"])
    ap.add_argument("--output", default="workspace/dag_val_table/table.md")
    args = ap.parse_args()

    root = Path(args.root)
    lines: list[str] = ["# dag 有效性表（实测）", ""]
    per_model: dict[str, dict] = {}

    for model in args.models:
        data = load(root, model)
        if not data:
            lines.append(f"## {model}\n\n（无结果）\n")
            continue
        per_model[model] = data
        ns = {ds: data[ds]["n"] for ds in DATASETS if ds in data}
        n_note = "、".join(f"{ds}={n}" for ds, n in ns.items())

        lines.append(f"## {model}（n：{n_note}）")
        lines.append("")
        header = "| 条件 | " + " | ".join(d for d in DATASETS if d in data) + " | Avg |"
        sep = "|---" * (len([d for d in DATASETS if d in data]) + 2) + "|"
        lines += [header, sep]

        for cond in CONDITIONS:
            cells, accs = [], []
            for ds in DATASETS:
                if ds not in data:
                    continue
                c = data[ds]["conditions"].get(cond)
                if not c:
                    cells.append("-")
                    continue
                cells.append(f"{c['accuracy'] * 100:.2f}")
                accs.append(c["accuracy"])
            if not accs:
                continue
            avg = sum(accs) / len(accs) * 100
            label = LABELS[cond][0]
            lines.append(f"| {label} (`{cond}`) | " + " | ".join(cells) + f" | {avg:.2f} |")
        lines.append("")

        # 相对 zero_shot 的差值
        lines.append(f"### {model}：相对 zero_shot 的差值（百分点）")
        lines.append("")
        lines += [header.replace("Avg", "Avg"), sep]
        ds_list = [d for d in DATASETS if d in data]
        base = {ds: data[ds]["conditions"]["zero_shot"]["accuracy"] for ds in ds_list
                if "zero_shot" in data[ds]["conditions"]}
        for cond in CONDITIONS[1:]:
            cells, deltas = [], []
            for ds in ds_list:
                c = data[ds]["conditions"].get(cond)
                if not c or ds not in base:
                    cells.append("-")
                    continue
                d = (c["accuracy"] - base[ds]) * 100
                cells.append(f"{d:+.2f}")
                deltas.append(d)
            if not deltas:
                continue
            lines.append(f"| {LABELS[cond][0]} (`{cond}`) | " + " | ".join(cells)
                         + f" | {sum(deltas) / len(deltas):+.2f} |")
        lines.append("")

    # 验证不通过率（与具体学生模型无关，取第一个有数据的模型）
    for model, data in per_model.items():
        if not any("verify_fail" in data[ds] for ds in data):
            continue
        lines.append(f"## 生成器验证不通过率（{model} 那一轮统计，与学生模型无关）")
        lines.append("")
        ds_list = [d for d in DATASETS if d in data]
        lines.append("| 生成器 | " + " | ".join(ds_list) + " | 合计 |")
        lines.append("|---" * (len(ds_list) + 2) + "|")
        for short, key in (("qwen(Qwen3.5-4B)", "qwen"),
                           ("llama(Llama-3.1-8B)", "llama"),
                           ("mistral(Mistral-7B)", "mistral")):
            cells, tot, n_tot = [], 0, 0
            for ds in ds_list:
                f = data[ds].get("verify_fail") or {}
                n = data[ds]["n"]
                v = f.get(key, 0)
                tot += v
                n_tot += n
                cells.append(f"{v}/{n} ({v / n * 100:.1f}%)")
            lines.append(f"| {short} | " + " | ".join(cells)
                         + f" | {tot}/{n_tot} ({tot / max(n_tot, 1) * 100:.1f}%) |")
        lines.append("")
        break

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\n写入: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
