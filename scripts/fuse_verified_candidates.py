#!/usr/bin/env python3
"""阶段 2/3：把"学生自己验证通过"的候选图融合成 dag-val 用的融合图。

与 data-generate/fusion 完全同一套提示词与解码参数（fusion_dag.md + 该数据集的
fusion fewshot、temperature 0.2、max_tokens 1024），只是把输入从"旧验证器的
positive"换成"学生验证器判定通过的候选"，并把 batch 放大到 128（引擎默认 4）。
按论文，融合模型仍是 Qwen3.5-9B，与验证器无关。

某题一个候选都没通过时**不融合**（注入端按 "(no causal graph)" 处理），
这与 pipeline 对 `positive` 为空的问题的处理一致。

用法：
  python scripts/fuse_verified_candidates.py \
      --verify-root workspace/dag_val_table/verify_v4/gemma-7b-it \
      --datasets SQA ARC GSM8K \
      --out workspace/dag_val_table/verify_v4/gemma-7b-it
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
FUSION_DIR = REPO / "data-generate" / "fusion"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pb = _load("fusion_prompt_builder", FUSION_DIR / "src" / "prompt_builder.py")
FusionPromptBuilder = pb.FusionPromptBuilder


def _load_vllm_client():
    path = REPO / "eval" / "src" / "vllm_client.py"
    spec = importlib.util.spec_from_file_location("eval_vllm_client_f", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.VLLMClient


VLLMClient = _load_vllm_client()

SHORT = ["qwen", "llama", "mistral"]
MODEL_NAME = {"qwen": "Qwen/Qwen3.5-4B",
              "llama": "meta-llama/Llama-3.1-8B-Instruct",
              "mistral": "mistralai/Mistral-7B-Instruct-v0.3"}


def main() -> int:
    ap = argparse.ArgumentParser(description="融合学生验证通过的候选图")
    ap.add_argument("--verify-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--datasets", nargs="+", default=["SQA", "ARC", "GSM8K"])
    ap.add_argument("--model-name", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--model-base-path", default="/workspace/models")
    ap.add_argument("--templates-dir", default=str(FUSION_DIR / "templates"))
    ap.add_argument("--fewshot-dir", default=str(FUSION_DIR / "data" / "fewshot"))
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--fewshot-num", type=int, default=1)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.75)
    ap.add_argument("--tensor-parallel-size", type=int, default=1,
                    help="vLLM 张量并行度（多卡分摊权重）")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only-missing", action="store_true",
                    help="只补融合上一次被跳过的题（问题里没有学生验证通过的候选），"
                         "用三生成器'最后一次生成的图'作输入，写到 <DS>_fused_fb.json。"
                         "这样 dag-val 与单生成器行在'无图可用'时的待遇一致（都注入未验证图），"
                         "表的可比性不被'有的注入、有的不注入'污染。")
    args = ap.parse_args()

    verify_root, out_root = Path(args.verify_root), Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    builder = FusionPromptBuilder(args.templates_dir)

    model_path = (str(Path(args.model_base_path) / args.model_name)
                  if args.model_base_path else args.model_name)
    print(f"[cfg] fusion model={model_path} T={args.temperature} "
          f"max_tokens={args.max_tokens} batch={args.batch_size}", flush=True)
    client = VLLMClient(model_path=model_path, temperature=args.temperature,
                        max_tokens=args.max_tokens,
                        gpu_memory_utilization=args.gpu_memory_utilization,
                        max_model_len=args.max_model_len, enforce_eager=True,
                        tensor_parallel_size=args.tensor_parallel_size)
    client._lazy_init()
    tokenizer = client._llm.get_tokenizer()

    def to_chat(prompt: str) -> str:
        """与 pipeline 的 ModelManager.format_chat_prompt 一致：enable_thinking=False。

        Qwen3.5 默认会先输出整段 "Thinking Process:"，1024 token 会被截断、
        拿不到 [Causes]/[Effect] 行；原 pipeline 一直是关思考的，这里保持一致。
        """
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)


    for ds in args.datasets:
        t0 = time.time()
        payload = json.loads((verify_root / f"{ds}.json").read_text(encoding="utf-8"))
        rows = payload["rows"][:args.limit] if args.limit else payload["rows"]
        fewshot = json.loads((Path(args.fewshot_dir) / f"{ds}_fewshot.json")
                             .read_text(encoding="utf-8"))[:args.fewshot_num]

        out_name = f"{ds}_fused.json"
        if args.only_missing:
            prev = json.loads((out_root / f"{ds}_fused.json").read_text(encoding="utf-8"))
            missing = set(prev.get("no_candidate") or [])
            rows = [r for r in rows if r["question"] in missing]
            out_name = f"{ds}_fused_fb.json"
            print(f"[{ds}] 只补已跳过的问题：{len(rows)} 题", flush=True)

        todo, skipped = [], []
        budget = args.max_model_len - args.max_tokens - 100

        def fit_prompt(sample: dict):
            """与 fusion_engine._build_dag_prompt_with_token_check 同策略：先减 fewshot。"""
            for n_fs in range(len(fewshot), -1, -1):
                p = builder.build_dag_prompt(sample, fewshot, n_fs)
                if len(tokenizer.encode(to_chat(p))) <= budget:
                    return p
            return None

        for r in rows:
            pos, seen = [], set()
            if args.only_missing:
                # 没有学生验证通过的候选 → 用三生成器"最后一次生成的图"作输入（未验证）
                for short in SHORT:
                    dag = (r.get("graphs") or {}).get(f"dag_{short}") or ""
                    key = dag.strip()
                    if not key or key in seen:
                        continue
                    seen.add(key)
                    pos.append({"model": MODEL_NAME[short], "dag": dag})
            else:
                for short in SHORT:
                    for dag in (r.get("passing") or {}).get(short) or []:
                        key = dag.strip()
                        if not key or key in seen:
                            continue
                        seen.add(key)
                        pos.append({"model": MODEL_NAME[short], "dag": dag})
            if not pos:
                skipped.append(r["question"])
                continue
            sample = {"question": r["question"],
                      "gold_answer": r["gold_answer"], "positive": pos}
            prompt = fit_prompt(sample)
            while prompt is None and len(sample["positive"]) > 1:
                # 仍然超长：从最后一个候选开始丢，直到能放进 4096
                sample["positive"].pop()
                prompt = fit_prompt(sample)
            if prompt is None:
                skipped.append(r["question"])
                continue
            todo.append((sample, prompt))

        print(f"\n=== {ds}: {len(rows)} 题，可融合 {len(todo)}，无通过候选/超长跳过 "
              f"{len(skipped)} ===", flush=True)
        fused: dict[str, str] = {}
        t1 = time.time()
        for start in range(0, len(todo), args.batch_size):
            batch = todo[start:start + args.batch_size]
            outs = client.generate_batch([to_chat(p) for _s, p in batch])
            for (s, _p), o in zip(batch, outs):
                fused[s["question"]] = (o or "").strip()
            done = min(start + args.batch_size, len(todo))
            print(f"  [{ds}] 融合 {done}/{len(todo)}  ({done / max(time.time() - t1, 1e-6):.2f} 条/秒)",
                  flush=True)

        out = {"dataset": ds, "student": payload.get("student"),
               "fusion_model": args.model_name, "temperature": args.temperature,
               "max_tokens": args.max_tokens, "n_candidates_per_q": {},
               "fused": fused, "no_candidate": skipped}
        (out_root / out_name).write_text(
            json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"  [{ds}] 融合完成 {len(fused)} 题（{time.time() - t0:.0f}s）", flush=True)

    print(f"\n输出目录: {out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
