#!/usr/bin/env python3
"""把本地原始数据转换成 eval 的统一 schema，用于论文 Table 3 的泛化评测。

eval 的统一 schema（eval/data/*_test.json）只有：

    [{"question": "<完全展开成一句话/一段话的题面>", "gold_answer": "<标准化答案>"}]

因为 `BaseEvaluator.build_prompt` 只会把 `question` 注入模板，所以选择题的
选项、NLI 的 premise/hypothesis、BoolQ 的 passage 都必须在转换时**拼进
question**。

支持的数据源格式（自动识别或 --format 指定）：

  boolq    jsonl/json: {question, passage, answer(bool)}         -> yes/no
  obqa     json:        {question_stem, choices[{label,text}], answerKey}
  esnli    jsonl:       {premise, hypothesis, label(0/1/2)}
  gsm8k_r  json/jsonl:  {question, answer}（answer 可含 #### 或 \boxed{}）

用法：
  python eval/script/prepare_table3_data.py \
      --format boolq --src /path/to/boolq_valid.jsonl \
      --out eval/data/BoolQ_test.json --max-samples 500

  python eval/script/prepare_table3_data.py --format obqa \
      --src /path/to/openbookqa_test.json --out eval/data/OBQA_test.json
  python eval/script/prepare_table3_data.py --format esnli \
      --src /path/to/esnli_test.jsonl --out eval/data/eSNLI_test.json
  python eval/script/prepare_table3_data.py --format gsm8k_r \
      --src /path/to/gsm8k_reverse_test.json --out eval/data/GSM8K_R_test.json
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys

LETTERS = "ABCD"


def _load(path: str) -> list:
    if path.endswith(".jsonl"):
        rows = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        for key in ("data", "examples", "rows", "test"):
            if isinstance(data.get(key), list):
                return data[key]
        return [data]
    return data


def _extract_final_answer(text: str) -> str:
    if text is None:
        return ""
    s = str(text)
    m = re.search(r"####\s*(.+)", s)
    if m:
        return m.group(1).strip()
    m = re.search(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", s)
    if m:
        return m.group(1).strip()
    m = re.search(r"[Ff]inal\s*[Aa]nswer\s*[:：]\s*(.+?)(?:\n|$)", s)
    if m:
        return m.group(1).strip()
    return s.strip()


def convert_boolq(row: dict) -> dict | None:
    passage = (row.get("passage") or "").strip()
    question = (row.get("question") or "").strip()
    answer = row.get("answer", row.get("label"))
    if answer is None:
        return None
    if isinstance(answer, str):
        answer = answer.strip().lower() in ("true", "yes", "1")
    prompt = f"{passage}\n\nQuestion: {question}\nAnswer:" if passage else question
    return {"question": prompt, "gold_answer": "yes" if answer else "no"}


def convert_obqa(row: dict) -> dict | None:
    stem = (row.get("question_stem") or row.get("question") or "").strip()
    choices = row.get("choices") or {}
    labels, texts = [], []
    if isinstance(choices, dict):
        for label, text in zip(choices.get("label", []), choices.get("text", [])):
            labels.append(str(label).strip())
            texts.append(str(text).strip())
    elif isinstance(choices, list):
        for i, c in enumerate(choices):
            if isinstance(c, dict):
                labels.append(str(c.get("label", LETTERS[i] if i < len(LETTERS) else i)).strip())
                texts.append(str(c.get("text", "")).strip())
            else:
                labels.append(LETTERS[i] if i < len(LETTERS) else str(i + 1))
                texts.append(str(c).strip())
    answer = row.get("answerKey", row.get("answer", row.get("label")))
    if not stem or not labels or answer is None:
        return None
    opts = " ".join(f"({lab}) {txt}" for lab, txt in zip(labels, texts))
    ans = str(answer).strip().upper()
    if ans.isdigit() and 1 <= int(ans) <= len(labels):
        ans = labels[int(ans) - 1].upper()
    return {"question": f"{stem}\n{opts}", "gold_answer": ans}


_NLI_MAP = {0: "A", 1: "B", 2: "C", "entailment": "A", "neutral": "B", "contradiction": "C"}
_NLI_TEXT = {"A": "entailment", "B": "neutral", "C": "contradiction"}


def convert_esnli(row: dict) -> dict | None:
    premise = (row.get("premise") or row.get("sentence1") or "").strip()
    hypothesis = (row.get("hypothesis") or row.get("sentence2") or "").strip()
    label = row.get("label", row.get("gold_label"))
    if not premise or not hypothesis or label is None:
        return None
    key = label.strip().lower() if isinstance(label, str) else label
    letter = _NLI_MAP.get(key)
    if letter is None:
        return None
    question = (
        "What is the relationship between the following two sentences?\n"
        f"Sentence 1: {premise}\n"
        f"Sentence 2: {hypothesis}\n"
        f"(A) {_NLI_TEXT['A']} (B) {_NLI_TEXT['B']} (C) {_NLI_TEXT['C']}"
    )
    return {"question": question, "gold_answer": letter}


def convert_gsm8k_r(row: dict) -> dict | None:
    question = (row.get("question") or row.get("problem") or "").strip()
    answer = row.get("answer", row.get("gold_answer", row.get("solution")))
    if not question or answer is None:
        return None
    return {"question": question, "gold_answer": _extract_final_answer(answer)}


CONVERTERS = {
    "boolq": convert_boolq,
    "obqa": convert_obqa,
    "esnli": convert_esnli,
    "gsm8k_r": convert_gsm8k_r,
}


def main() -> int:
    ap = argparse.ArgumentParser(description="转换 Table 3 泛化评测数据到 eval schema")
    ap.add_argument("--format", required=True, choices=sorted(CONVERTERS),
                    help="源数据格式")
    ap.add_argument("--src", required=True, help="源文件（.json 或 .jsonl）")
    ap.add_argument("--out", required=True, help="输出路径，如 eval/data/BoolQ_test.json")
    ap.add_argument("--max-samples", type=int, default=0, help="最多保留多少条（0=全部）")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rows = _load(args.src)
    convert = CONVERTERS[args.format]
    out, skipped = [], 0
    for row in rows:
        item = convert(row)
        if item is None or not item["question"]:
            skipped += 1
            continue
        item["gold_answer"] = str(item["gold_answer"]).strip()
        out.append(item)

    if args.max_samples and len(out) > args.max_samples:
        out = random.Random(args.seed).sample(out, args.max_samples)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print(f"[{args.format}] 转换完成: {len(out)} 条 -> {args.out}"
          f"{f'（跳过 {skipped} 条无法解析）' if skipped else ''}")
    if out:
        print("样例:", json.dumps(out[0], ensure_ascii=False)[:300])
    return 0


if __name__ == "__main__":
    sys.exit(main())
