"""J-light 生产采样：N 采样 + gold 过滤 → 导出正确链（训练就绪格式）。

输出 JSON 数组，每条 = {question, gold_answer, fused_dag, fused_dag_reasoning,
fused_dag_answer, source_idx}，可与 teacher 数据合并喂入现有 SFT 流水线（base.yaml 已用
model_sources=[fused_dag, fused_dag_reasoning]）。
"""
import json, re, os, time, argparse

# 模型存储根目录（迁移机器用 env var DDST_MODEL_ROOT 设置）
MODEL_ROOT = os.environ.get("DDST_MODEL_ROOT", "/workspace/models")

def normalize(ans):
    ans = re.sub(r"\s+", "", ans or "")
    ans = re.sub(r"\\boxed\{([^}]*)\}", r"\1", ans)
    ans = re.sub(r"\\d?frac\{([^{}]+)\}\{([^{}]+)\}", r"\1/\2", ans)
    ans = ans.replace("\\left","").replace("\\right","")
    ans = ans.replace("\\cdot","*").replace("\\times","*")
    ans = ans.replace("\\","").replace("$","")
    ans = ans.strip("()[]{}")
    return ans.strip()
def extract_final(resp):
    m = re.search(r"[Ff]inal\s*[Aa]nswer\s*[:：]\s*(.+?)(?:\n|$)", resp or "")
    return m.group(1).strip() if m else ""
def extract_dag(resp):
    m = re.search(r'#\s*DAG\b(.*?)#\s*Reasoning', resp or "", re.DOTALL)
    return m.group(1).strip() if m else ""
def extract_reasoning(resp):
    m = re.search(r'#\s*Reasoning\b(.*?)(?:[Ff]inal\s*[Aa]nswer|$)', resp or "", re.DOTALL)
    return m.group(1).strip() if m else ""
def match(pred_resp, gold):
    pred = extract_final(pred_resp)
    if not pred: return False
    return normalize(pred) == normalize(gold)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.path.join(MODEL_ROOT, "google/gemma-7b-it"))
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--data", default="train/data/input/MATH.json")
    ap.add_argument("--template", default="eval/prompts/eval_lora_template.txt")
    ap.add_argument("--output", required=True)
    ap.add_argument("--nqs", type=int, default=500)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--max_per_q", type=int, default=2, help="每题最多保留多少条正确链（去冗余）")
    ap.add_argument("--gpu_mem", type=float, default=0.5)
    ap.add_argument("--keep_all", action="store_true",
                    help="置位时 N=1 greedy 采样全部问题，不做过滤，导出 {question,gold_answer,resp,dag,source_idx}")
    args = ap.parse_args()

    data = json.load(open(args.data))
    data = data if isinstance(data, list) else data.get("data", data)
    data = data[: args.nqs]
    template = open(args.template).read().strip()
    convos = [[{"role":"user","content": template.replace("{question}", s["question"])}] for s in data]

    # --keep_all 模式：强制 N=1 greedy，不过滤
    if args.keep_all:
        args.n = 1
        args.temp = 0.0

    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    t0 = time.time()
    llm = LLM(model=args.base, enable_lora=True, max_lora_rank=16,
              gpu_memory_utilization=args.gpu_mem, max_model_len=4096, dtype="bfloat16",
              enforce_eager=True,
              attention_config={"backend": os.environ.get("DDST_VLLM_ATTENTION_BACKEND", "TRITON_ATTN")})
    sp = SamplingParams(n=args.n, temperature=args.temp, top_p=0.95, max_tokens=2048)
    outs = llm.chat(convos, sp, lora_request=LoRARequest("lora", 1, args.adapter))

    if args.keep_all:
        # keep_all 模式：导出全部问题各一条，不过滤
        all_chains = []
        for i, (s, out) in enumerate(zip(data, outs)):
            resp = out.outputs[0].text  # N=1，取第一条
            dag = extract_dag(resp)
            all_chains.append({
                "question": s["question"], "gold_answer": s["gold_answer"],
                "resp": resp, "dag": dag, "source_idx": i,
            })
        os.makedirs(os.path.dirname(args.output), exist_ok=True)
        json.dump(all_chains, open(args.output, "w"), ensure_ascii=False, indent=2)
        print("="*60, flush=True)
        print(f"J-light keep_all 采样完成 ({args.nqs}题 × N=1, temp=0)", flush=True)
        print(f"  adapter: {args.adapter}", flush=True)
        print(f"  耗时 {time.time()-t0:.0f}s", flush=True)
        print(f"  dag 非空: {sum(1 for c in all_chains if c['dag'])}/{len(all_chains)}", flush=True)
        print(f"  输出: {args.output}", flush=True)
        print("="*60, flush=True)
        return

    # 原有逻辑：正确性过滤
    correct_chains = []
    accepted_q = 0; total_correct = 0; total_gen = 0; parsed = 0
    per_q = []
    for i, (s, out) in enumerate(zip(data, outs)):
        gold = s["gold_answer"]
        kept = 0
        for o in out.outputs:
            total_gen += 1
            resp = o.text
            if extract_final(resp): parsed += 1
            if match(resp, gold) and kept < args.max_per_q:
                dag = extract_dag(resp); reas = extract_reasoning(resp); ans = extract_final(resp)
                if dag and reas:  # 必须可解析为 dag+reasoning
                    correct_chains.append({
                        "question": s["question"], "gold_answer": gold,
                        "fused_dag": dag, "fused_dag_reasoning": reas, "fused_dag_answer": ans,
                        "positive": {"model":"rejection_sample","dag":dag,"dag_reasoning":reas,"dag_answer":ans},
                        "source_idx": i,
                    })
                    kept += 1; total_correct += 1
        if kept > 0: accepted_q += 1
        per_q.append(kept)

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    json.dump(correct_chains, open(args.output, "w"), ensure_ascii=False, indent=2)
    print("="*60, flush=True)
    print(f"J-light 采样完成 ({args.nqs}题 × N={args.n}, temp={args.temp})", flush=True)
    print(f"  adapter: {args.adapter}", flush=True)
    print(f"  耗时 {time.time()-t0:.0f}s", flush=True)
    print(f"  parse_rate: {parsed}/{total_gen} = {100*parsed/total_gen:.1f}%", flush=True)
    print(f"  pass@{args.n}: {accepted_q}/{args.nqs} = {100*accepted_q/args.nqs:.1f}%", flush=True)
    print(f"  正确链(保留<= {args.max_per_q}/题): {len(correct_chains)}", flush=True)
    print(f"  输出: {args.output}", flush=True)
    print("="*60, flush=True)

if __name__ == "__main__":
    main()
