#!/usr/bin/env python3
"""用 Llama-3.1-8B 生成 dag_gen 用的图（只生成一次、不做可执行性验证）。

与 dag_llama 那几列的差别只在"有没有验证"：同一生成器、同一提示、同一采样
（dag_generation.md + 3-shot，题目 + 教师前向推理，T=0.3 / top-p=0.9）。

输出：<out>/<DS>.json = {question: 图（已裁成子句行）}
两个学生共用这一份图。

用法：
  CUDA_VISIBLE_DEVICES=0 python scripts/gen_dag_gen_llama.py \
      --out workspace/dag_val_table/dag_gen_llama
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
EVAL_ROOT = REPO_ROOT / "eval"
sys.path.insert(0, str(EVAL_ROOT))
sys.path.insert(0, str(REPO_ROOT))

from src.vllm_client import VLLMClient  # noqa: E402

PROMPT_DIR = REPO_ROOT / "data-generate" / "prompts" / "pos_generate"
CTX_DIR = EVAL_ROOT / "context_test" / "data"
RUN_DIR = REPO_ROOT / "workspace" / "dag_val_table" / "v3-n1000"
FEWSHOT_NUM = 3
DATASETS = ["SQA", "CSQA", "ARC", "MATH", "GSM8K", "ANLI", "Date"]


def build_prompts(dataset: str, samples: list[dict]) -> list[str]:
    gen_tpl = (PROMPT_DIR / "dag_generation.md").read_text(encoding="utf-8")
    fs_tpl = (PROMPT_DIR / "generation_fewshot.md").read_text(encoding="utf-8")
    fewshot = []
    for name in (f"{dataset}.json", "default.json"):
        p = PROMPT_DIR / "fewshot" / name
        if p.exists():
            fewshot = json.loads(p.read_text(encoding="utf-8"))[:FEWSHOT_NUM]
            break
    block = "\n".join(fs_tpl.format(index=i + 1, **ex) for i, ex in enumerate(fewshot))
    return [
        gen_tpl.replace("{examples}", block)
                .replace("{question}", s.get("question", ""))
                .replace("{forward_reasoning}", s.get("forward_reasoning", ""))
        for s in samples
    ]


def parse_graph(text: str) -> str:
    """按块解析成 "[Causes]: ...  [Effect]: ..." 单行子句（容忍多行/加粗）。"""
    import re
    raw = (text or "").replace("**", "").strip()
    if not raw:
        return ""

    def clean(seg: str) -> str:
        seg = re.split(r"\[[A-Za-z][A-Za-z ]*\]", seg)[0]
        seg = re.sub(r"^\s*[-*•]\s*", "", seg, flags=re.M)
        seg = re.sub(r"\s*\n\s*", " ", seg)
        return seg.strip(" .;:\t\n-")

    chunks = re.split(r"\[Causes\]\s*:?", raw, flags=re.I)[1:]
    out = []
    for ch in chunks:
        m = re.search(r"\[Effect\]\s*:?", ch, flags=re.I)
        if not m:
            continue
        cause, effect = clean(ch[:m.start()]), clean(ch[m.end():])
        if cause and effect:
            out.append(f"[Causes]: {cause}  [Effect]: {effect}")
    return "\n".join(out)[:4000]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-name", default="meta-llama/Llama-3.1-8B-Instruct")
    ap.add_argument("--model-base-path", default=os.environ.get("DDST_MODEL_ROOT"))
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.5)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-thinking", action="store_true",
                    help="apply_chat_template 时传 enable_thinking=False（Qwen3.5 系列必须）")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = (os.path.join(args.model_base_path, args.model_name)
                  if args.model_base_path else args.model_name)
    client = VLLMClient(model_path=model_path, temperature=0.3, top_p=0.9,
                        max_tokens=args.max_tokens,
                        gpu_memory_utilization=args.gpu_memory_utilization,
                        max_model_len=args.max_model_len, enforce_eager=True,
                        chat_template_kwargs=({"enable_thinking": False}
                                              if args.no_thinking else None))
    print(f"[cfg] {model_path} T=0.3 top_p=0.9 max_tokens={args.max_tokens} "
          f"thinking={'off' if args.no_thinking else 'default'}（单次生成、不验证）",
          flush=True)

    summary = {}
    for ds in args.datasets:
        t0 = time.time()
        rows = json.loads((RUN_DIR / "gemma-7b-it" / f"{ds}.json")
                          .read_text(encoding="utf-8"))["rows"]
        ctx = {s["question"]: s.get("forward_reasoning", "")
               for s in json.loads((CTX_DIR / f"{ds}.json").read_text(encoding="utf-8"))}
        samples = [{"question": r["question"],
                    "forward_reasoning": ctx.get(r["question"], "")} for r in rows]

        prompts = build_prompts(ds, samples)
        raws = []
        for i in range(0, len(prompts), args.batch_size):
            raws.extend(client.generate_batch_with_chat(prompts[i:i + args.batch_size]))
            print(f"  [{ds}] {min(i + args.batch_size, len(prompts))}/{len(prompts)}", flush=True)

        graphs = {r["question"]: parse_graph(g) for r, g in zip(rows, raws)}
        empty = sum(1 for g in graphs.values() if not g)
        (out_dir / f"{ds}.json").write_text(
            json.dumps(graphs, ensure_ascii=False, indent=2), encoding="utf-8")
        summary[ds] = {"n": len(graphs), "empty": empty,
                       "sec": round(time.time() - t0, 1)}
        print(f"[{ds}] 解析出图 {len(graphs) - empty}/{len(graphs)}，空 {empty}，"
              f"{summary[ds]['sec']}s", flush=True)

    (out_dir / "_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
