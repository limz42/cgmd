#!/usr/bin/env python3
"""Self-distillation: use an SFT'd model (LoRA adapter) as teacher to extract
DAG + structured reasoning from existing forward reasoning.

The teacher receives the question plus the original fused reasoning (forward
reasoning), and produces both a causal graph (DAG) and structured step-by-step
reasoning following the DAG — the same output format as the combined task.

This is an information-extraction / restructuring task: the model restructures
a free-form solution into DAG + structured reasoning, rather than solving from
scratch.

The generated output is accepted when it has valid structure (DAG with
``[Causes]...[Effect]`` lines AND reasoning with ``Final Answer``).

Usage:
    python scripts/self_distill.py \
        --input     workspace/self_distill/MATH_B.json \
        --output    workspace/self_distill/iter1/generated_B.json \
        --model-path  /workspace/models/.../google/gemma-7b-it \
        --lora-path   workspace/self_distill/iter0/adapter \
        --temperature 0.0 --max-tokens 1024 --batch-size 32

Run in the ``.venv-infer`` venv (vLLM 0.23).
"""
import argparse
import json
import re
from pathlib import Path


# --------------------------------------------------------------------- prompt
# Identical to train/prompts/user/self_teacher_prompt.md.
# The teacher sees question + forward reasoning and outputs DAG + reasoning.
DAG_REASONING_EXTRACTION_PROMPT_TEMPLATE = """\
# Role
You are an expert causal reasoning assistant specialized in analyzing problems and their reasoning processes to identify causal relationships between variables and events.

# Instructions
Your task is to analyze the given question and its forward reasoning process, then:
1. **Construct a causal graph (DAG)** that captures the causal relationships between key variables and events.
2. **Write structured step-by-step reasoning** following the causal structure to arrive at the correct answer.

## Output Format:
You must output in the following format:

# DAG
[Causes]: <cause1>, <cause2>, ...  [Effect]: <effect1>
[Causes]: <cause3>, <cause4>, ...  [Effect]: <effect2>
...

# Reasoning
Step 1: ...
Step 2: ...
...

Final Answer: <answer>

## Important Guidelines:
- Base your DAG and reasoning strictly on the provided forward reasoning process
- Ensure the graph is acyclic (no circular dependencies)
- Be specific and precise in your causal relationships
- Each cause and effect should be clearly labeled and understandable
- The reasoning should follow the causal structure captured in the DAG
- Print "Final Answer: [ANS]" at the end, where [ANS] is the final answer

# Your Task

Now, analyze the following question and reasoning process, and construct the DAG and structured reasoning following the format above.

**Question:**
{question}

**Forward Reasoning:**
{forward_reasoning}
"""


def clip_text(text: object, max_chars: int) -> str:
    text = str(text or "").strip()
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + "\n...[truncated]"


def normalize_answer(answer: object) -> str:
    """Lightweight answer normalization for comparison."""
    text = str(answer or "").strip()
    text = re.sub(r"\\boxed\{([^{}]+)\}", r"\1", text)
    text = text.replace("$", "").replace(",", "")
    text = text.strip().rstrip(".")
    return text


def answers_match(predicted: object, gold: object) -> bool:
    pred = normalize_answer(predicted)
    ref = normalize_answer(gold)
    if not pred or not ref:
        return False
    try:
        return abs(float(pred) - float(ref)) < 1e-6
    except ValueError:
        return pred == ref


def build_prompt(sample: dict, template: str) -> str:
    """Build DAG+reasoning extraction prompt from sample."""
    return (template
            .replace("{question}", sample.get("question", ""))
            .replace("{forward_reasoning}",
                     clip_text(sample.get("forward_reasoning", ""), 1800)))


# --------------------------------------------------------------------- parsing
def parse_dag_reasoning_output(text: str) -> dict:
    """Parse teacher output into dag + dag_reasoning.

    Expected format::

        # DAG
        [Causes]: ... [Effect]: ...
        ...
        # Reasoning
        Step 1: ...
        ...
        Final Answer: X

    Returns dict with keys ``dag``, ``dag_reasoning``, ``dag_answer``.
    Falls back gracefully if markers are missing.
    """
    # Strip <think>...</think> blocks if present.
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

    dag = None
    reasoning = None
    answer = None

    # Split on "# Reasoning" marker.
    if "# Reasoning" in text:
        parts = text.split("# Reasoning", 1)
        dag_part = parts[0]
        reasoning = parts[1].strip()
        # Extract DAG from dag_part.
        if "# DAG" in dag_part:
            dag = dag_part.split("# DAG", 1)[1].strip()
        else:
            # Fall back: extract [Causes]...[Effect] lines from dag_part.
            dag_lines = re.findall(r"\[Causes\][^\n]*?\[Effect\][^\n]*", dag_part, re.IGNORECASE)
            dag = "\n".join(dag_lines) if dag_lines else None
    else:
        # No "# Reasoning" marker: try to split by [Causes] pattern.
        dag_lines = re.findall(r"\[Causes\][^\n]*?\[Effect\][^\n]*", text, re.IGNORECASE)
        dag = "\n".join(dag_lines) if dag_lines else None
        reasoning = text

    # Extract DAG lines if dag still contains non-DAG text.
    if dag:
        clean_lines = re.findall(r"\[Causes\][^\n]*?\[Effect\][^\n]*", dag, re.IGNORECASE)
        if clean_lines:
            dag = "\n".join(clean_lines)

    # Extract Final Answer from reasoning.
    if reasoning:
        fa_matches = re.findall(
            r"\**\s*Final Answer\s*\**\s*:\s*(.+?)(?:\n|$)",
            reasoning, flags=re.IGNORECASE,
        )
        if fa_matches:
            answer = fa_matches[-1].strip()

    return {"dag": dag, "dag_reasoning": reasoning, "dag_answer": answer}


def is_valid_output(parsed: dict) -> bool:
    """Check if output has valid DAG structure AND reasoning with Final Answer."""
    dag = parsed.get("dag") or ""
    reasoning = parsed.get("dag_reasoning") or ""
    answer = parsed.get("dag_answer")

    has_dag = bool(re.search(r"\[Causes\].*\[Effect\]", dag, re.IGNORECASE))
    has_reasoning = len(reasoning.strip()) > 20  # at least some reasoning text
    has_answer = answer is not None and answer.strip() != ""

    return has_dag and has_reasoning and has_answer


# --------------------------------------------------------------------- generation
def generate_with_lora(
    prompts: list[str],
    model_path: str,
    lora_path: str,
    temperature: float,
    max_tokens: int,
    gpu_memory_utilization: float,
    max_model_len: int,
    batch_size: int,
    repetition_penalty: float,
) -> list[str]:
    """Generate completions for *prompts* using vLLM with a LoRA adapter."""
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False)

    formatted_prompts = []
    for raw_prompt in prompts:
        messages = [{"role": "user", "content": raw_prompt}]
        formatted = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        formatted_prompts.append(formatted)

    llm = LLM(
        model=model_path,
        enable_lora=True,
        max_loras=1,
        max_lora_rank=16,
        gpu_memory_utilization=gpu_memory_utilization,
        tensor_parallel_size=1,
        max_model_len=max_model_len,
        dtype="auto",
    )

    lora_request = LoRARequest(
        lora_name="teacher_lora",
        lora_int_id=1,
        lora_path=lora_path,
    )

    sampling_params = SamplingParams(
        temperature=temperature,
        max_tokens=max_tokens,
        top_p=1.0,
        top_k=-1,
        repetition_penalty=repetition_penalty,
    )

    all_outputs = []
    for start in range(0, len(formatted_prompts), batch_size):
        batch = formatted_prompts[start : start + batch_size]
        outputs = llm.generate(batch, sampling_params, lora_request=lora_request)
        all_outputs.extend(outputs)
        done = min(start + batch_size, len(formatted_prompts))
        print(f"  generated {done}/{len(formatted_prompts)}", flush=True)

    return [out.outputs[0].text for out in all_outputs]


# --------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True, help="B partition JSON")
    ap.add_argument("--output", required=True, help="output enhanced B JSON")
    ap.add_argument("--model-path", required=True, help="base model path (HF dir)")
    ap.add_argument("--lora-path", required=True, help="trained LoRA adapter dir")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.5)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--repetition-penalty", type=float, default=1.08)
    ap.add_argument("--on-filter-fail", choices=("skip", "fallback"), default="skip",
                    help="skip failed generations or fallback to original data")
    ap.add_argument("--filter-by-gold", action="store_true",
                    help="also require extracted Final Answer to match gold_answer")
    args = ap.parse_args()

    template = DAG_REASONING_EXTRACTION_PROMPT_TEMPLATE

    with open(args.input, "r", encoding="utf-8") as f:
        data = json.load(f)
    print(f"loaded {len(data)} samples from {args.input}")

    prompts = [build_prompt(sample, template) for sample in data]

    print(f"generating DAG+reasoning with LoRA adapter: {args.lora_path}")
    raw_outputs = generate_with_lora(
        prompts=prompts,
        model_path=args.model_path,
        lora_path=args.lora_path,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        batch_size=args.batch_size,
        repetition_penalty=args.repetition_penalty,
    )

    n_accepted = 0
    n_rejected = 0
    output_data = []
    rejected_records = []
    for sample, raw in zip(data, raw_outputs):
        parsed = parse_dag_reasoning_output(raw)
        valid = is_valid_output(parsed)

        # Optional gold-answer check.
        gold_match = True
        if valid and args.filter_by_gold:
            gold_match = answers_match(parsed.get("dag_answer"),
                                       sample.get("gold_answer"))

        accepted = valid and gold_match

        if not accepted:
            n_rejected += 1
            rejected_records.append({
                "question": sample.get("question", "")[:200],
                "gold_answer": sample.get("gold_answer"),
                "parsed_dag": bool(parsed.get("dag")),
                "parsed_answer": parsed.get("dag_answer"),
                "gold_match": gold_match,
                "fail_reason": ("invalid_structure" if not valid
                                else "answer_mismatch"),
                "generated_raw": raw[:2000],
            })
            if args.on_filter_fail == "skip":
                continue
        else:
            # Update fused fields with teacher-extracted DAG + reasoning.
            sample["original_fused_dag"] = sample.get("fused_dag", "")
            sample["original_fused_dag_reasoning"] = sample.get("fused_dag_reasoning", "")
            sample["fused_dag"] = parsed["dag"]
            sample["fused_dag_reasoning"] = parsed["dag_reasoning"]
            if parsed.get("dag_answer"):
                sample["fused_dag_answer"] = parsed["dag_answer"]
            n_accepted += 1

        sample.setdefault("self_distill_meta", {})
        sample["self_distill_meta"]["generated_raw"] = raw[:500]
        sample["self_distill_meta"]["extracted_valid"] = valid
        sample["self_distill_meta"]["gold_match"] = gold_match
        sample["self_distill_meta"]["status"] = (
            "accepted_dag_reasoning_extracted" if accepted
            else ("rejected_invalid" if not valid
                  else "rejected_answer_mismatch")
            if args.on_filter_fail == "skip"
            else "rejected_fallback_original")
        output_data.append(sample)

    print(f"filter: accepted={n_accepted}/{len(data)}, "
          f"rejected={n_rejected}/{len(data)}, "
          f"saved={len(output_data)}/{len(data)}, "
          f"on_filter_fail={args.on_filter_fail}")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)
    print(f"saved enhanced dataset -> {out}")

    if rejected_records:
        rejected_path = out.with_suffix(".rejected.json")
        with open(rejected_path, "w", encoding="utf-8") as f:
            json.dump(rejected_records, f, ensure_ascii=False, indent=2)
        print(f"saved rejected report -> {rejected_path}")


if __name__ == "__main__":
    main()
