#!/usr/bin/env python3
"""统计注入的 causal graph 里"直接写出答案"的比例，用来解释 dag_val 偏高。

对数值类（GSM8K/MATH/Date）：看图里是否出现 gold 数值；
对 ANLI：看图的结论子句是否出现 entail / neutral / contradict；
对 SQA：看是否出现 "answer is yes/no" 这类句式。
"""
from __future__ import annotations

import json
import re
from pathlib import Path

CONDS = ["dag_val", "dag_qwen", "dag_llama", "dag_mistral"]
DATASETS = ["SQA", "CSQA", "ARC", "MATH", "GSM8K", "ANLI", "Date"]


def num_tokens(value) -> list[str]:
    try:
        v = f"{float(value):g}"
    except (TypeError, ValueError):
        return []
    out = {v}
    if v.endswith(".0"):
        out.add(v[:-2])
    return [t for t in out if len(t) >= 1]


OPT_RE = re.compile(r"\(([A-F])\)\s*([^()]+?)(?=\s*\([A-F]\)|\s*$)")


def option_text(question: str, gold) -> str:
    """从题干里取出 gold 选项的文本，用来判断图里是否直接写出了正确选项。"""
    opts = {m.group(1): m.group(2).strip(" .;,") for m in OPT_RE.finditer(question or "")}
    return opts.get(str(gold).strip().upper(), "")


def leaks(ds: str, dag: str, gold, question: str = "") -> bool:
    g = (dag or "").lower()
    if not g:
        return False
    if ds in ("GSM8K", "MATH"):
        for tok in num_tokens(gold):
            if re.search(rf"(?<![\d.]){re.escape(tok)}(?![\d.])", g):
                return True
        return False
    if ds == "Date":
        # 选项是一串日期，图里常常直接写出算好的日期（如 yesterday is 11/10/2019）
        txt = option_text(question, gold).lower()
        return bool(txt) and txt in g
    if ds == "ANLI":
        return bool(re.search(r"\b(entail|contradict|neutral)\w*", g))
    if ds == "SQA":
        return bool(re.search(r"(answer|conclusion|so|therefore)[^.\n]{0,40}\b(yes|no)\b", g))
    if ds in ("CSQA", "ARC"):
        # 图里直接出现正确选项的文字（选项通常 2-4 个词），视为泄漏
        txt = option_text(question, gold).lower()
        if len(txt.split()) >= 2:
            return txt in g
        return bool(txt) and re.search(rf"\b{re.escape(txt)}\b", g) is not None
    return False


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="workspace/dag_val_table")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    root = Path(a.root)
    lines = ["# 注入图里的答案泄漏率", ""]
    for model in ["gemma-7b-it", "mistral-7b"]:
        lines.append(f"## {model}")
        lines.append("")
        lines.append("| 条件 | " + " | ".join(DATASETS) + " |")
        lines.append("|---" * (len(DATASETS) + 1) + "|")
        per = {ds: json.loads((root / model / f"{ds}.json").read_text(encoding="utf-8"))
               for ds in DATASETS if (root / model / f"{ds}.json").exists()}
        for cond in CONDS:
            cells = []
            for ds in DATASETS:
                if ds not in per:
                    cells.append("-")
                    continue
                rows = per[ds]["rows"]
                hit = sum(leaks(ds, r["graphs"][cond], r["gold_answer"], r["question"]) for r in rows)
                cells.append(f"{hit}/{len(rows)} ({hit / len(rows) * 100:.0f}%)")
            lines.append(f"| {cond} | " + " | ".join(cells) + " |")
        lines.append("")
    text = "\n".join(lines) + "\n"
    out = Path(a.out) if a.out else root / "leakage.md"
    out.write_text(text, encoding="utf-8")
    print(text)
    print(f"写入: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
