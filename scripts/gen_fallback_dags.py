#!/usr/bin/env python3
"""为"单个生成器在 200 抽样里从未通过验证"的问题补一张图。

背景：data-generate/data/format/<DS>.json 的 positive 只保留**通过可执行性验证**的
候选，失败尝试没有落盘（negative 为空）。所以对被抽中、但某生成器无验证通过候选的
问题，这里用该生成器**按论文式(1)的生成提示**再生成一次，取这一次的输出作为
"该模型最后一次生成的图"（未验证）注入。

提示与采样参数复刻数据生成阶段：
  prompts/pos_generate/dag_generation.md + generation_fewshot.md，fewshot_num=3
  temperature=0.3, top_p=0.9（论文 Implementation Details）

用法：
  CUDA_VISIBLE_DEVICES=0 python scripts/gen_fallback_dags.py \
    --model-name Qwen/Qwen3.5-4B --tag qwen --output workspace/dag_val_table/fallback/qwen
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
EVAL_ROOT = REPO_ROOT / "eval"
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "data-generate"))
sys.path.insert(0, str(EVAL_ROOT))  # 放最后 insert → 排在最前，确保 src 解析到 eval/src

from src.vllm_client import VLLMClient  # noqa: E402


def extract_clauses(text: str) -> str:
    """只保留 [Causes]...[Effect] 子句行（与 dag_val_table.py 保持一致）。"""
    raw = (text or "").strip()
    if not raw:
        return ""
    lines = [ln.strip() for ln in raw.splitlines()]
    clauses = [ln for ln in lines if "[Causes]" in ln and "[Effect]" in ln]
    if not clauses:
        import re
        chunks = re.split(r"(?=\[Causes\])", raw, flags=re.IGNORECASE)
        clauses = [c.strip() for c in chunks if "[Causes]" in c and "[Effect]" in c]
    return ("\n".join(clauses) or raw[:4000])[:4000]

PROMPT_DIR = REPO_ROOT / "data-generate" / "prompts" / "pos_generate"
CTX_DIR = EVAL_ROOT / "context_test" / "data"
FMT_DIR = REPO_ROOT / "data-generate" / "data" / "format"
FEWSHOT_NUM = 3

MODEL_KEY = {"qwen": ("qwen",), "llama": ("llama",), "mistral": ("mistral",)}


def load_fewshot(dataset: str) -> list[dict]:
    for name in (f"{dataset}.json", "default.json"):
        p = PROMPT_DIR / "fewshot" / name
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    return []


def build_prompts(dataset: str, samples: list[dict]) -> list[str]:
    gen_tpl = (PROMPT_DIR / "dag_generation.md").read_text(encoding="utf-8")
    fs_tpl = (PROMPT_DIR / "generation_fewshot.md").read_text(encoding="utf-8")
    fewshot = load_fewshot(dataset)[:FEWSHOT_NUM]
    block = "\n".join(
        fs_tpl.format(index=i + 1, **ex) for i, ex in enumerate(fewshot)
    )
    return [
        gen_tpl.replace("{examples}", block)
                .replace("{question}", s.get("question", ""))
                .replace("{forward_reasoning}", s.get("forward_reasoning", ""))
        for s in samples
    ]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-name", required=True)
    ap.add_argument("--model-base-path", default=os.environ.get("DDST_MODEL_ROOT"))
    ap.add_argument("--tag", required=True, help="qwen / llama / mistral")
    ap.add_argument("--datasets", nargs="+", default=["SQA", "CSQA", "ARC", "MATH", "GSM8K", "ANLI", "Date"])
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.45)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    keys = MODEL_KEY[args.tag]
    model_path = (os.path.join(args.model_base_path, args.model_name)
                  if args.model_base_path else args.model_name)

    client = VLLMClient(
        model_path=model_path,
        temperature=0.3,
        top_p=0.9,
        max_tokens=args.max_tokens,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        enforce_eager=True,
    )

    summary = {}
    for ds in args.datasets:
        ctx = json.loads((CTX_DIR / f"{ds}.json").read_text(encoding="utf-8"))
        fmt = {x["question"]: x for x in
               json.loads((FMT_DIR / f"{ds}.json").read_text(encoding="utf-8"))}
        idx = sorted(random.Random(args.seed).sample(range(len(ctx)), min(args.n, len(ctx))))
        picked = [ctx[i] for i in idx]

        todo = []
        for s in picked:
            pos = (fmt.get(s["question"]) or {}).get("positive") or []
            models = {str(p.get("model", "")).lower() for p in pos}
            if not any(k in m for m in models for k in keys):
                todo.append(s)

        if todo:
            prompts = build_prompts(ds, todo)
            outs = []
            for i in range(0, len(prompts), args.batch_size):
                outs.extend(client.generate_batch(prompts[i:i + args.batch_size]))
            dag = {s["question"]: extract_clauses(o) for s, o in zip(todo, outs)}
        else:
            dag = {}

        (out_dir / f"{ds}.json").write_text(
            json.dumps(dag, ensure_ascii=False, indent=2), encoding="utf-8")
        summary[ds] = {"sampled": len(picked), "fallback_generated": len(todo)}
        print(f"[{ds}] 抽样 {len(picked)}，需补图 {len(todo)}", flush=True)

    (out_dir / "_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
