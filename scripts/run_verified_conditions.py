#!/usr/bin/env python3
"""阶段 3/3：用「学生自己验证」的图重跑四个图条件，并把 zero_shot / dag_gen 从 v3 继承。

产出目录结构与 v3-n1000 完全一致（同样的 JSON schema），因此
scripts/make_dag_val_table_txt.py / plot_dag_val.py / export_dag_val_table.py
可以原样指向它。

  dag_val     ← 融合"学生验证通过"的候选（阶段 2 的输出）
  dag_qwen    ← 该生成器第一个被学生判定通过的候选；全不通过 → 最后一次生成的图
  dag_llama   同上（--fallback-dag-gen llama 时，全不通过 → 与 dag_gen 相同的图）
  dag_mistral 同上
  zero_shot / dag_gen ← 直接继承 v3（同一批题目、同一解码，不重复跑以免引入抖动）

用法：
  python scripts/run_verified_conditions.py \
      --student google/gemma-7b-it \
      --rows-root workspace/dag_val_table/v3-n1000/gemma-7b-it \
      --verify-root workspace/dag_val_table/verify_v4/gemma-7b-it \
      --out workspace/dag_val_table/v4-studentverify/gemma-7b-it
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


dvt = _load("dag_val_table", REPO / "eval" / "context_test" / "src" / "dag_val_table.py")

CONDS = ["dag_gen", "dag_gen_qwen", "dag_gen_mistral",
         "dag_val", "dag_qwen", "dag_llama", "dag_mistral"]
# dag_gen=未验证的 llama 图（历史键名）；dag_gen_qwen / dag_gen_mistral 为同一协议下
# 另外两个生成器单次采样、未经任何验证的图。


def main() -> int:
    ap = argparse.ArgumentParser(description="用学生验证过的图重跑图条件")
    ap.add_argument("--student", required=True)
    ap.add_argument("--rows-root", required=True, help="v3 结果目录（题目顺序 + zero/dag_gen）")
    ap.add_argument("--verify-root", required=True, help="阶段 1/2 的输出目录")
    ap.add_argument("--out", required=True)
    ap.add_argument("--datasets", nargs="+", default=["SQA", "ARC", "GSM8K"])
    ap.add_argument("--conditions", nargs="+", default=CONDS,
                    help="要解码的条件名（可以是 CONDS 之外的、由 --graph-dirs 注入的新条件）")
    ap.add_argument("--model-base-path", default="/workspace/models")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.5)
    ap.add_argument("--tensor-parallel-size", type=int, default=1)
    ap.add_argument("--prefix-caching", action="store_true",
                    help="启用 vLLM prefix caching（共享前缀复用 KV）")
    ap.add_argument("--max-num-seqs", type=int, default=0,
                    help="vLLM 最大并发序列数（0 用默认值）")
    ap.add_argument("--dag-gen-graphs", default=None,
                    help="dag_gen 注入的图目录（<dir>/<DS>.json = {question: dag}）。"
                         "给定则不再让学生现生成，用这张表里原有的共享图，等价于纯粹的"
                         "'同一输入再解码一次'。")
    ap.add_argument("--fallback-dag-gen", nargs="+", default=None,
                    choices=["qwen", "llama", "mistral"],
                    help="这些生成器条件在'学生无论如何都验证不通过'时，回退成与 dag_gen "
                         "完全相同的图（而不是注入最后一次生成的、已被拒绝的图），"
                         "使该行与 dag_gen 的唯一差别是'验证通过即替换'。")
    ap.add_argument("--graph-dirs", nargs="+", default=None, metavar="COND=DIR",
                    help="额外的图条件：<cond>=<dir>，dir 下 <DS>.json = {question: dag}。"
                         "条件名原样写入 rows[i]['graphs'][cond] 并解码（用于只给问题生成的 *-q 行等）。")
    ap.add_argument("--extra-gen-graphs", nargs="+", default=None, metavar="GEN=DIR",
                    help="额外的'未验证图'条件：<gen>=<dir>，dir 下 <DS>.json = {question: dag}。"
                         "条件名记为 dag_gen_<gen>，与 dag_gen 是同一协议（生成器单次采样、"
                         "不做验证），只是换了生成器。")
    ap.add_argument("--fallback-dag-gen-rows", action="store_true",
                    help="回退用的 dag_gen 图按行号取自 --rows-root 的 rows[i]['graphs']['dag_gen']"
                         "（避免用 {question: dag} 字典，GSM8K 有重复题干）")
    ap.add_argument("--no-verify", action="store_true",
                    help="跳过验证产物（阶段 A 只解码不依赖验证器的图条件）")
    ap.add_argument("--merge-existing", action="store_true",
                    help="输出目录已有 <DS>.json 时只覆盖本次跑的 condition")
    args = ap.parse_args()

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    rows_root, verify_root = Path(args.rows_root), Path(args.verify_root)
    model_path = (str(Path(args.model_base_path) / args.student)
                  if args.model_base_path else args.student)

    print(f"[cfg] student={model_path}", flush=True)
    print(f"[cfg] datasets={args.datasets} conditions={args.conditions} "
          f"batch={args.batch_size}", flush=True)
    client = dvt.VLLMClient(model_path=model_path, temperature=0.0,
                            max_tokens=args.max_tokens,
                            gpu_memory_utilization=args.gpu_memory_utilization,
                            max_model_len=args.max_model_len, enforce_eager=True,
                            tensor_parallel_size=args.tensor_parallel_size,
                            enable_prefix_caching=True if args.prefix_caching else None,
                            max_num_seqs=args.max_num_seqs or None)
    evaluators = {ds: dvt.get_evaluator(f"{ds}_test.json", client,
                                        template_path=str(dvt.TEMPLATE_DIR / "zero_shot.md"))
                  for ds in args.datasets}

    for ds in args.datasets:
        t0 = time.time()
        v3 = json.loads((rows_root / f"{ds}.json").read_text(encoding="utf-8"))
        if args.no_verify:
            v4 = {"rows": [{"question": r["question"], "gold_answer": r["gold_answer"],
                            "graphs": {}, "verify_failed": {}} for r in v3["rows"]]}
        else:
            v4 = json.loads((verify_root / f"{ds}.json").read_text(encoding="utf-8"))
        rows_gen_graphs = [(r.get("graphs") or {}).get("dag_gen") or "" for r in v3["rows"]]
        fused_path = verify_root / f"{ds}_fused.json"
        fused = (json.loads(fused_path.read_text(encoding="utf-8")).get("fused") or {}
                 if (fused_path.exists() and not args.no_verify) else {})
        # 没有学生验证通过的题的"补融合"（输入是三生成器最后一次生成的图，未验证）
        fb_path = verify_root / f"{ds}_fused_fb.json"
        fused_fb = (json.loads(fb_path.read_text(encoding="utf-8")).get("fused") or {}
                    if (fb_path.exists() and not args.no_verify) else {})

        rows, no_fused, fb_used = [], 0, 0
        for r3, r4 in zip(v3["rows"], v4["rows"]):
            assert r3["question"] == r4["question"], "题目顺序与 v3 不一致"
            g = {f"dag_{s}": dvt.extract_clauses(r4["graphs"].get(f"dag_{s}") or "")
                 for s in ("qwen", "llama", "mistral")}
            # 未验证图按行号继承（dag_gen=llama、dag_gen_qwen、dag_gen_mistral）
            for k in ("dag_gen", "dag_gen_qwen", "dag_gen_mistral"):
                gv = (r3.get("graphs") or {}).get(k)
                if gv:
                    g[k] = dvt.extract_clauses(gv)
            fd = dvt.extract_clauses(fused.get(r4["question"], ""))
            if not fd:
                fd = dvt.extract_clauses(fused_fb.get(r4["question"], ""))
                if fd:
                    fb_used += 1
            if not fd:
                no_fused += 1
            g["dag_val"] = fd or "(no causal graph)"
            rows.append({"question": r4["question"], "gold_answer": r4["gold_answer"],
                         "graphs": g, "verify_failed": r4.get("verify_failed", {})})

        n = len(rows)
        print(f"\n=== {ds}: {n} 题，dag_val 用回退融合图 {fb_used} 题，完全无图 {no_fused} 题 ===",
              flush=True)
        instr = dvt.DATASET_INSTRUCT[ds]
        dag_tpl = (f"# Instruct\n{instr}\n{{hint}}\n\n# Question\n{{question}}\n\n"
                   f"# Causal Graph\n{{dag}}\n")
        # dag_gen：学生自己（重新）生成一张图，再把该图注入——与 dag_val_table.py 同一套
        # DAG_GENERATION_PROMPT + 贪心解码，唯一差别是"重新生成一次图"。
        gen_graphs = None
        if args.dag_gen_graphs or "dag_gen" in args.conditions:
            if args.dag_gen_graphs:
                # 用表里原有的共享图（Llama-3.1-8B 单次生成、未验证），只重新解码
                shared = json.loads((Path(args.dag_gen_graphs) / f"{ds}.json")
                                    .read_text(encoding="utf-8"))
                gen_graphs = [shared.get(r["question"]) or "" for r in rows]
                print(f"  [{ds}] dag_gen 复用共享图 {sum(1 for g in gen_graphs if g)}/{len(rows)}",
                      flush=True)
            else:
                gp = [dvt.DAG_GENERATION_PROMPT.replace("{question}", r["question"]) for r in rows]
                raw = dvt.chunked_generate(client, gp, args.batch_size, f"{ds}/dag-gen-stage1")
                gen_graphs = [dvt.extract_clauses(g) for g in raw]
        # 额外生成器的"未验证图"：同一协议、只换生成器（qwen / mistral）
        extra_shared, extra_prompts = {}, {}
        for spec in (args.extra_gen_graphs or []):
            gen, _, d = spec.partition("=")
            if not gen or not d:
                sys.exit(f"--extra-gen-graphs 需要 GEN=DIR，收到 {spec!r}")
            extra_shared[gen] = json.loads((Path(d) / f"{ds}.json")
                                           .read_text(encoding="utf-8"))
        graph_dirs = {}
        for spec in (args.graph_dirs or []):
            cond, _, d = spec.partition("=")
            if not cond or not d:
                sys.exit(f"--graph-dirs 需要 COND=DIR，收到 {spec!r}")
            graph_dirs[cond] = json.loads((Path(d) / f"{ds}.json")
                                          .read_text(encoding="utf-8"))
        for cond, shared in graph_dirs.items():
            for r in rows:
                r["graphs"][cond] = (dvt.extract_clauses(shared.get(r["question"]) or "")
                                     or "(no causal graph)")
            n_ok = sum(1 for r in rows if r["graphs"][cond] != "(no causal graph)")
            print(f"  [{ds}] {cond} 注入图 {n_ok}/{len(rows)}（--graph-dirs）", flush=True)
        for gen, shared in extra_shared.items():
            cond = f"dag_gen_{gen}"
            graphs = [shared.get(r["question"]) or "" for r in rows]
            for r, g in zip(rows, graphs):
                r["graphs"][cond] = dvt.extract_clauses(g) or "(no causal graph)"
            n_ok = sum(1 for r in rows if r["graphs"][cond] != "(no causal graph)")
            print(f"  [{ds}] {cond} 注入未验证图 {n_ok}/{len(rows)}（{gen}）", flush=True)
            if cond in args.conditions:
                extra_prompts[cond] = [dvt.render(dag_tpl, r["question"], r["graphs"][cond])
                                       for r in rows]

        if "dag_gen" in args.conditions:
            for r, g in zip(rows, gen_graphs):
                r["graphs"]["dag_gen"] = dvt.extract_clauses(g) or "(no causal graph)"
        # 回退规则：学生无论如何都验证不通过时，改用与 dag_gen 完全相同的图。
        # 这样该条件与 dag_gen 的唯一差别就是"验证通过的题被换成通过的图"。
        fb_gen = {s: 0 for s in (args.fallback_dag_gen or [])}
        if args.fallback_dag_gen:
            if gen_graphs is None and args.fallback_dag_gen_rows:
                gen_graphs = rows_gen_graphs
                print(f"  [{ds}] dag_gen 回退图按行号取自 rows（{sum(1 for g in gen_graphs if g)}/{n} 有图）",
                      flush=True)
            if gen_graphs is None:
                sys.exit("--fallback-dag-gen 需要 --dag-gen-graphs / --fallback-dag-gen-rows "
                         "或 --conditions dag_gen")
            for i, r4 in enumerate(v4["rows"]):
                for s in args.fallback_dag_gen:
                    if (r4.get("passing") or {}).get(s):
                        continue
                    r = rows[i]
                    r["graphs"][f"dag_{s}"] = (dvt.extract_clauses(gen_graphs[i] or "")
                                               or "(no causal graph)")
                    fb_gen[s] += 1
            for s, c in fb_gen.items():
                print(f"  [{ds}] dag_{s} 回退到 dag_gen 的图 {c}/{n} 题", flush=True)
        prompts = dict(extra_prompts)
        for cond in graph_dirs:
            if cond in args.conditions and cond not in prompts:
                prompts[cond] = [dvt.render(dag_tpl, r["question"], r["graphs"][cond])
                                 for r in rows]
        for c in args.conditions:
            if c in prompts:
                continue
            if c == "dag_gen":
                prompts[c] = [dvt.render(dag_tpl, r["question"], r["graphs"]["dag_gen"]) for r in rows]
            else:
                prompts[c] = [dvt.render(dag_tpl, r["question"], r["graphs"][c]) for r in rows]

        results = {}
        for cond in args.conditions:
            tc = time.time()
            resp = dvt.chunked_generate(client, prompts[cond], args.batch_size, f"{ds}/{cond}")
            res = dvt.score_all(evaluators[ds], rows, resp)
            res["elapsed_s"] = round(time.time() - tc, 1)
            results[cond] = res
            print(f"  [{ds}/{cond}] acc={res['accuracy'] * 100:.2f}% "
                  f"({res['correct']}/{res['total']}) {res['elapsed_s']}s", flush=True)

        conditions = {}
        samples = {}
        for cond in ("zero_shot", "dag_gen"):
            if cond in v3.get("conditions", {}):
                conditions[cond] = v3["conditions"][cond]
                if cond in v3.get("samples", {}):
                    samples[cond] = v3["samples"][cond]
        for cond, res in results.items():
            conditions[cond] = {k: v for k, v in res.items() if k != "samples"}
            samples[cond] = res["samples"]

        payload = {
            "dataset": ds,
            "model": args.student,
            "n": n,
            "seed": v3.get("seed", 42),
            "batch_size": args.batch_size,
            "max_tokens": args.max_tokens,
            "scoring": "chat_template + src.evaluators",
            "prompt_mode": "per_dataset",
            "verifier": (v4.get("verifier") or f"student:{args.student}"),
            "graphs": {c: "clause-only ([Causes]/[Effect])"
                       for c in set(CONDS) | set(graph_dirs)},
            "dag_gen_generators": {"dag_gen": "meta-llama/Llama-3.1-8B-Instruct",
                                   **{f"dag_gen_{g}": g for g in extra_shared}},
            "inherited_conditions": [c for c in ("zero_shot", "dag_gen")
                                     if c not in args.conditions],
            "regenerated_dags": bool(gen_graphs is not None),
            "no_fused_graph": no_fused,
            "fallback_fused": fb_used,
            "fallback_dag_gen": fb_gen,
            "conditions": conditions,
            "samples": samples,
            "verify_fail": {s: (v4.get("stats", {}).get("fallback", {}).get(s, 0)
                                + v4.get("stats", {}).get("no_candidate", {}).get(s, 0))
                            for s in ("qwen", "llama", "mistral")},
            "verify_stats": v4.get("stats", {}),
            "rows": rows,
        }
        target = out_root / f"{ds}.json"
        if args.merge_existing and target.exists():
            old_payload = json.loads(target.read_text(encoding="utf-8"))
            merged = dict(old_payload.get("conditions") or {})
            merged.update(payload["conditions"])
            merged_samples = dict(old_payload.get("samples") or {})
            merged_samples.update(payload["samples"])
            old_payload.update(payload)
            old_payload["conditions"] = merged
            old_payload["samples"] = merged_samples
            payload = old_payload
        target.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"  [{ds}] 用时 {time.time() - t0:.0f}s", flush=True)

    print(f"\n结果目录: {out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
