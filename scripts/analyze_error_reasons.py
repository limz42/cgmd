#!/usr/bin/env python3
"""Classify eval errors into reproducible heuristic reason buckets.

The evaluator's final results already contain per-sample `is_correct`,
`predicted`, `gold`, and `response` fields. This script does not re-run model
inference; it audits wrong samples and reports likely failure reasons.

It emits two views:
- primary_reason: one mutually-exclusive bucket per wrong sample
- tags: overlapping diagnostic labels that explain format/extraction symptoms
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any


NO_FINAL = "missing_final_answer"
TOOL_CALLS = "tool_calls_prefix"
EMPTY_PRED = "empty_prediction"
EXTRACTION_NOISE = "answer_extraction_noise"
FINAL_MISMATCH = "final_answer_mismatch"
POSSIBLE_NORMALIZATION = "possible_normalization_mismatch"
OTHER = "other_wrong"


def load_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def normalize_results(raw: Any) -> list[dict[str, Any]]:
    if isinstance(raw, list) and len(raw) == 1 and isinstance(raw[0], dict) and "results" in raw[0]:
        results = raw[0].get("results", [])
    elif isinstance(raw, dict) and "results" in raw:
        results = raw.get("results", [])
    elif isinstance(raw, list):
        results = raw
    else:
        results = []
    if not isinstance(results, list):
        raise ValueError("results payload must be a list")
    return [r for r in results if isinstance(r, dict)]


def normalize_math_answer(ans: Any) -> str:
    """Mirror eval/src/evaluators/math.py normalization for diagnostics."""
    text = "" if ans is None else str(ans)
    text = re.sub(r"\s+", "", text)
    text = re.sub(r"\\boxed\{([^}]*)\}", r"\1", text)
    for token in ("\\", "frac", "dfrac", "sqrt", "left", "right", "cdot", "times"):
        text = text.replace(token, "")
    return text.strip("()[]{}").strip()


def extract_explicit_final_answer(response: str) -> str | None:
    lines = response.splitlines()
    for i in range(len(lines) - 1, -1, -1):
        if re.search(r"Final Answer\s*:", lines[i], re.IGNORECASE):
            answer = re.sub(r"^.*?Final Answer\s*:\s*", "", lines[i], flags=re.IGNORECASE).strip()
            answer = answer.strip("*`). ").strip()
            if answer:
                return answer
            for follow in lines[i + 1:]:
                follow = follow.strip().strip("*`). ").strip()
                if follow:
                    return follow
            return ""
    return None


def has_extraction_noise(predicted: str) -> bool:
    if len(predicted) > 50:
        return True
    noisy_markers = ("Causes", "Effect", "Step", "Reasoning", "DAG", "Integrated")
    return any(marker in predicted for marker in noisy_markers)


def classify_wrong(record: dict[str, Any]) -> tuple[str, list[str]]:
    response = str(record.get("response") or "")
    predicted = str(record.get("predicted") or "")
    gold = str(record.get("gold") or "")
    final_answer = extract_explicit_final_answer(response)

    tags: list[str] = []
    if not predicted.strip():
        tags.append(EMPTY_PRED)
    if response.startswith("[TOOL_CALLS]"):
        tags.append(TOOL_CALLS)
    if final_answer is None:
        tags.append(NO_FINAL)
    if has_extraction_noise(predicted):
        tags.append(EXTRACTION_NOISE)

    if final_answer is not None:
        final_norm = normalize_math_answer(final_answer)
        gold_norm = normalize_math_answer(gold)
        pred_norm = normalize_math_answer(predicted)
        if final_norm and gold_norm and final_norm != gold_norm:
            tags.append(FINAL_MISMATCH)
        elif final_norm and gold_norm and final_norm == gold_norm and pred_norm != gold_norm:
            tags.append(POSSIBLE_NORMALIZATION)

    # Primary bucket priority: protocol/extraction failures before semantic wrong.
    if EMPTY_PRED in tags:
        primary = EMPTY_PRED
    elif NO_FINAL in tags:
        primary = NO_FINAL
    elif TOOL_CALLS in tags:
        primary = TOOL_CALLS
    elif EXTRACTION_NOISE in tags:
        primary = EXTRACTION_NOISE
    elif FINAL_MISMATCH in tags:
        primary = FINAL_MISMATCH
    elif POSSIBLE_NORMALIZATION in tags:
        primary = POSSIBLE_NORMALIZATION
    else:
        primary = OTHER
    return primary, tags or [OTHER]


def analyze_one(label: str, path: Path) -> dict[str, Any]:
    records = normalize_results(load_json(path))
    wrong_rows = []
    primary_counts: Counter[str] = Counter()
    tag_counts: Counter[str] = Counter()

    for pos, record in enumerate(records):
        if record.get("is_correct", False):
            continue
        primary, tags = classify_wrong(record)
        primary_counts[primary] += 1
        tag_counts.update(tags)
        wrong_rows.append({
            "sample_index": record.get("sample_index", pos),
            "primary_reason": primary,
            "tags": tags,
            "predicted": record.get("predicted"),
            "gold": record.get("gold"),
            "has_final_answer": extract_explicit_final_answer(str(record.get("response") or "")) is not None,
        })

    total = len(records)
    correct = total - len(wrong_rows)
    return {
        "label": label,
        "path": str(path),
        "total_samples": total,
        "correct": correct,
        "wrong": len(wrong_rows),
        "accuracy": correct / total if total else 0.0,
        "primary_reason_counts": dict(primary_counts.most_common()),
        "tag_counts": dict(tag_counts.most_common()),
        "wrong_samples": wrong_rows,
    }


def parse_result_arg(value: str) -> tuple[str, Path]:
    if "=" in value:
        label, path = value.split("=", 1)
        return label.strip(), Path(path).expanduser()
    path = Path(value).expanduser()
    return path.parent.parent.parent.name or path.stem, path


def print_table(report: dict[str, Any]) -> None:
    for result in report["results"]:
        wrong = result["wrong"] or 1
        print(f"\n[{result['label']}] total={result['total_samples']} correct={result['correct']} "
              f"wrong={result['wrong']} accuracy={result['accuracy']:.4f}")
        print("primary_reason,count,wrong_pct,total_pct")
        for reason, count in result["primary_reason_counts"].items():
            print(f"{reason},{count},{count / wrong:.4f},{count / result['total_samples']:.4f}")
        print("tags,count,wrong_pct,total_pct")
        for tag, count in result["tag_counts"].items():
            print(f"{tag},{count},{count / wrong:.4f},{count / result['total_samples']:.4f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze eval error reason distribution")
    parser.add_argument(
        "--results",
        nargs="+",
        required=True,
        help="Result JSON paths. Use label=path to name each run.",
    )
    parser.add_argument("--output", default=None, help="Optional JSON report path")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    results = []
    for value in args.results:
        label, path = parse_result_arg(value)
        if not path.exists():
            raise FileNotFoundError(path)
        results.append(analyze_one(label, path))

    report = {"results": results}
    print_table(report)
    if args.output:
        save_json(report, Path(args.output).expanduser())
        print(f"\nreport_saved={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
