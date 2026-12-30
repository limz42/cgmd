"""J-light smoke：验证拒绝采样可行性（接受率 >0%）。

用 combined 生成 prompt（eval_lora_template）+ N 采样（temp>0）对 gemma A0 adapter，
每题采 N 条，用 MATHEvaluator 比对 gold_answer，统计：
  - pass@N（至少 1 条对的题占比）
  - 总正确链数 / 总生成数
  - parse_rate（含 Final Answer）
若 pass@N > 0，J-light 可行。
"""
import json, re, os, sys, time

BASE = "/workspace/models/google/gemma-7b-it"
ADAPTER = "./train/adapters/schemeA/gemma-7b-it/A0/final"
DATA = "./train/data/input/MATH.json"
TPL = "./eval/prompts/eval_lora_template.txt"
N = 4
TEMP = 0.7
NQS = 16

# --- 复用 MATHEvaluator 的 normalize/extract/compare（忠实）---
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
def match(pred_resp, gold):
    pred = extract_final(pred_resp)
    if not pred: return False, ""
    return normalize(pred) == normalize(gold), normalize(pred)

# --- 数据 + prompt ---
data = json.load(open(DATA))
data = data if isinstance(data, list) else data.get("data", data)
data = data[:NQS]
template = open(TPL).read().strip()
# vLLM chat: 每题一个 messages 列表
convos = [[{"role":"user","content": template.replace("{question}", s["question"])}] for s in data]

# --- vLLM 生成 ---
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest
t0=time.time()
llm = LLM(model=BASE, enable_lora=True, max_lora_rank=16,
          gpu_memory_utilization=0.5, max_model_len=4096, dtype="bfloat16")
sp = SamplingParams(n=N, temperature=TEMP, top_p=0.95, max_tokens=2048)
outs = llm.chat(convos, sp, lora_request=LoRARequest("lora", 1, ADAPTER))

# --- 统计 ---
accepted_q = 0
total_correct = 0
total_gen = 0
parsed = 0
rows = []
for s, out in zip(data, outs):
    gold = s["gold_answer"]
    nc = 0
    for o in out.outputs:
        total_gen += 1
        resp = o.text
        if extract_final(resp): parsed += 1
        ok, pred = match(resp, gold)
        if ok: nc += 1; total_correct += 1
    if nc > 0: accepted_q += 1
    rows.append((s["question"][:60], gold, nc, N))

print("="*70)
print(f"J-light smoke: {NQS} 题 × N={N} 采样, temp={TEMP}, adapter=A0")
print(f"  耗时 {time.time()-t0:.0f}s")
print(f"  parse_rate (含 Final Answer): {parsed}/{total_gen} = {100*parsed/total_gen:.1f}%")
print(f"  pass@{N} (至少 1 条对的题): {accepted_q}/{NQS} = {100*accepted_q/NQS:.1f}%")
print(f"  总正确链 / 总生成: {total_correct}/{total_gen} = {100*total_correct/total_gen:.1f}%")
print("="*70)
print(f"{'题(前60字)':<62}{'gold':<12}{'correct':>8}")
for q, g, nc, n in rows:
    print(f"{q:<62}{str(g)[:11]:<12}{f'{nc}/{n}':>8}")
print("="*70)
print("判定:", "✅ J-light 可行 (pass@N>0)" if accepted_q>0 else "❌ 接受率 0%，需排查生成-解析链路")
