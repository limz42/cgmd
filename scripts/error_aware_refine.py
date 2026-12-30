#!/usr/bin/env python3
"""Error-aware training data refinement for DAG reasoning SFT.

This utility is intentionally decoupled from the training code. It consumes a
regular data-generate/fusion JSON file and optionally an eval results.json file.
When eval results are unavailable, it performs a metadata-preserving passthrough
so the pipeline remains runnable in smoke/dry environments.

The output schema remains compatible with train/src/data_utils.py: each sample
still contains question/gold_answer and either a positive list or a positive
dict. If fused fields exist, they are preserved for run.py's
prefer_fused_positive wiring transform.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any


def load_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def normalize_eval_results(raw: Any) -> list[dict]:
    """Normalize eval final results into a list of sample-level records."""
    if isinstance(raw, list) and len(raw) == 1 and isinstance(raw[0], dict) and "results" in raw[0]:
        return raw[0].get("results", [])
    if isinstance(raw, dict) and "results" in raw:
        return raw.get("results", [])
    if isinstance(raw, list):
        return raw
    return []


def load_error_map(eval_results_path: Path | None) -> dict[int, dict]:
    if eval_results_path is None or not eval_results_path.exists():
        return {}
    records = normalize_eval_results(load_json(eval_results_path))
    error_map: dict[int, dict] = {}
    for idx, rec in enumerate(records):
        if rec.get("is_correct", False):
            continue
        sample_idx = rec.get("sample_index", idx)
        if isinstance(sample_idx, int):
            error_map[sample_idx] = rec
    return error_map


def first_positive(sample: dict) -> dict:
    positive = sample.get("positive")
    if isinstance(positive, dict):
        return positive
    if isinstance(positive, list) and positive:
        return positive[0]
    return {}


def build_refined_reasoning(sample: dict, error: dict, base_reasoning: str) -> str:
    """Create an error-aware revised reasoning target without model calls.

    This is a conservative refinement: it preserves the teacher/fused reasoning
    and appends a compact error-awareness note. A later model-backed refinement
    can replace this function while keeping the script interface unchanged.
    """
    predicted = error.get("predicted") or error.get("predicted_answer") or ""
    gold = error.get("gold") or sample.get("gold_answer", "")
    response = (error.get("response") or error.get("model_output") or "").strip()

    note_parts = [
        "\n\n## Error-aware refinement note:",
        "- A previous student attempt failed on this example.",
    ]
    if predicted != "":
        note_parts.append(f"- Student predicted: {predicted}")
    if gold != "":
        note_parts.append(f"- Gold answer: {gold}")
    if response:
        compact = " ".join(response.split())[:500]
        note_parts.append(f"- Failed response summary: {compact}")
    note_parts.append("- Keep the corrected reasoning aligned with the DAG and final answer.")

    return (base_reasoning or "").rstrip() + "\n".join(note_parts)


def refine_sample(sample: dict, error: dict | None) -> tuple[dict, bool]:
    out = copy.deepcopy(sample)
    if not error:
        out.setdefault("refinement_metadata", {})["status"] = "not_targeted"
        return out, False

    positive = first_positive(out)
    base_reasoning = out.get("fused_dag_reasoning") or positive.get("dag_reasoning", "")
    refined = build_refined_reasoning(out, error, base_reasoning)

    if out.get("fused_dag_reasoning"):
        out["original_fused_dag_reasoning"] = out.get("fused_dag_reasoning")
        out["fused_dag_reasoning"] = refined

    if isinstance(out.get("positive"), dict):
        out["positive"]["original_dag_reasoning"] = out["positive"].get("dag_reasoning", "")
        out["positive"]["dag_reasoning"] = refined
    elif isinstance(out.get("positive"), list) and out["positive"]:
        out["positive"][0]["original_dag_reasoning"] = out["positive"][0].get("dag_reasoning", "")
        out["positive"][0]["dag_reasoning"] = refined

    out["refinement_metadata"] = {
        "status": "refined_from_student_error",
        "student_predicted": error.get("predicted") or error.get("predicted_answer"),
        "gold": error.get("gold") or out.get("gold_answer"),
        "sample_index": error.get("sample_index"),
    }
    return out, True


def refine_dataset(
    data: list[dict],
    error_map: dict[int, dict],
    max_refinements: int | None = None,
) -> tuple[list[dict], dict]:
    refined: list[dict] = []
    refined_count = 0
    for idx, sample in enumerate(data):
        error = error_map.get(idx)
        if max_refinements is not None and refined_count >= max_refinements:
            error = None
        out, changed = refine_sample(sample, error)
        if changed:
            refined_count += 1
        refined.append(out)
    stats = {
        "total_samples": len(data),
        "error_records": len(error_map),
        "refined_samples": refined_count,
    }
    return refined, stats


def generative_refine_dataset(
    data: list[dict],
    error_map: dict[int, dict],
    args: argparse.Namespace,
) -> tuple[list[dict], dict]:
    """Refine error samples by generating corrected reasoning via vLLM."""
    import os
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

    from vllm import LLM, SamplingParams  # lazy import

    # 1. Collect error sample indices
    error_indices = sorted(k for k in error_map if 0 <= k < len(data))

    # If no errors, return dataset with not_targeted metadata
    if not error_indices:
        refined: list[dict] = []
        for sample in data:
            out = copy.deepcopy(sample)
            out.setdefault("refinement_metadata", {})["status"] = "not_targeted"
            refined.append(out)
        stats = {
            "total_samples": len(data),
            "error_records": len(error_map),
            "refined_samples": 0,
            "mode": "generative",
            "model_path": args.model_path,
        }
        return refined, stats

    # 2. Build prompts for error samples
    prompts: list[str] = []
    prompt_to_idx: list[int] = []  # maps prompt position -> data index
    for idx in error_indices:
        sample = data[idx]
        question = sample.get("question", "")
        dag = sample.get("fused_dag") or first_positive(sample).get("dag", "")
        gold_answer = sample.get("gold_answer", "")
        prompt = (
            "# Instruct\n"
            "Your task is to perform step-by-step reasoning following the causal graph (DAG) "
            "to solve a math problem correctly. A previous student attempt failed on this "
            "problem — analyze the causal structure and arrive at the correct answer.\n"
            "\n"
            f"# Question\n{question}\n"
            "\n"
            f"# Causal DAG\n{dag}\n"
            "\n"
            f"# Correct Answer\n{gold_answer}\n"
            "\n"
            "Finally, print \"Final Answer: [ANS]\" where [ANS] is the final answer, "
            "at the end of your response.\n"
            "\n"
            "# Reasoning\n"
        )
        prompts.append(prompt)
        prompt_to_idx.append(idx)

    # 3. Batch-generate via vLLM
    sampling_params = SamplingParams(temperature=0.3, max_tokens=1024)
    llm = LLM(
        model=args.model_path,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
    )
    outputs = llm.generate(prompts, sampling_params)

    # 4. Apply generated text to error samples
    generated_text: dict[int, str] = {}
    for i, output in enumerate(outputs):
        text = output.outputs[0].text.strip()
        data_idx = prompt_to_idx[i]
        generated_text[data_idx] = text

    # 5. Build refined dataset
    refined = []
    refined_count = 0
    for idx, sample in enumerate(data):
        out = copy.deepcopy(sample)
        if idx in generated_text:
            gen_text = generated_text[idx]
            error = error_map[idx]
            gold = error.get("gold") or sample.get("gold_answer", "")

            # Replace fused_dag_reasoning
            if out.get("fused_dag_reasoning"):
                out["original_fused_dag_reasoning"] = out.get("fused_dag_reasoning")
                out["fused_dag_reasoning"] = gen_text

            # Replace positive.dag_reasoning
            if isinstance(out.get("positive"), dict):
                out["positive"]["original_dag_reasoning"] = out["positive"].get("dag_reasoning", "")
                out["positive"]["dag_reasoning"] = gen_text
            elif isinstance(out.get("positive"), list) and out["positive"]:
                out["positive"][0]["original_dag_reasoning"] = out["positive"][0].get("dag_reasoning", "")
                out["positive"][0]["dag_reasoning"] = gen_text

            out["refinement_metadata"] = {
                "status": "generative_refined",
                "original_predicted": error.get("predicted") or error.get("predicted_answer"),
                "gold": gold,
                "sample_index": idx,
            }
            refined_count += 1
        else:
            out.setdefault("refinement_metadata", {})["status"] = "not_targeted"
        refined.append(out)

    stats = {
        "total_samples": len(data),
        "error_records": len(error_map),
        "refined_samples": refined_count,
        "mode": "generative",
        "model_path": args.model_path,
    }
    return refined, stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Error-aware refinement for DAG reasoning datasets")
    parser.add_argument("--input", required=True, help="Input data JSON")
    parser.add_argument("--output", required=True, help="Output refined JSON")
    parser.add_argument("--eval-results", default=None, help="Optional eval final/results.json")
    parser.add_argument("--mode", default="error_aware", choices=["error_aware", "passthrough", "generative"])
    parser.add_argument("--on-missing", default="passthrough", choices=["passthrough", "fail"])
    parser.add_argument("--max-refinements", type=int, default=None)
    # Generative mode args
    parser.add_argument("--model-path", default=None, help="Path to the generator model (e.g. Qwen3.5-4B)")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.4)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=16)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)
    eval_path = Path(args.eval_results) if args.eval_results else None

    if not input_path.exists():
        raise FileNotFoundError(f"Input data not found: {input_path}")

    data = load_json(input_path)
    if not isinstance(data, list):
        raise ValueError(f"Input data must be a list: {input_path}")

    if args.mode == "passthrough":
        save_json(data, output_path)
        print(json.dumps({"mode": "passthrough", "total_samples": len(data)}, ensure_ascii=False))
        return 0

    if eval_path is not None and not eval_path.exists() and args.on_missing == "fail":
        raise FileNotFoundError(f"Eval results not found: {eval_path}")

    error_map = load_error_map(eval_path)

    if args.mode == "generative":
        if not args.model_path:
            raise ValueError("--model-path is required for generative mode")
        refined, stats = generative_refine_dataset(data, error_map, args)
    elif args.mode == "error_aware":
        refined, stats = refine_dataset(data, error_map, args.max_refinements)
        stats["mode"] = "error_aware"
    else:
        raise ValueError(f"Unknown mode: {args.mode}")

    stats["eval_results"] = str(eval_path) if eval_path else None
    stats["input"] = str(input_path)
    stats["output"] = str(output_path)
    save_json(refined, output_path)
    save_json(stats, output_path.with_suffix(".stats.json"))
    print(json.dumps(stats, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
