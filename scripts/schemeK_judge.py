#!/usr/bin/env python3
"""方案K judge：用 Qwen3.5-9B 逐条因果对比对，找出学生生成 DAG 中 missing 的 gold 因果对。

读 keep_all 输出（generated DAGs）+ MATH.json（gold）。逐问题：
  - gold DAG 切成因果对序列
  - 每对构造 judge prompt，问 Qwen3.5-9B "学生的 DAG 是否包含与此等价的因果关系？"
  - YES → 覆盖，NO → missing
导出 missing_pairs_<model>.json = {question原文: [missing 对下标]}
"""
import json, re, argparse, time, os, random

# 复用与 data_utils._find_structure_spans 相同的正则
_DAG_CLAUSE_RE = re.compile(r'\[Causes\]:\s*(.*?)\s*\[Effect\]:\s*(.*)')

JUDGE_SYSTEM = (
    "你是一个因果图比对助手。你的任务是判断一个参考因果图中的因果关系是否"
    "在学生生成的因果图里被等价覆盖。"
    "\"等价\"意味着相同的因导致了相同的果，即使措辞、符号、变量名不同也算覆盖。"
    "不要要求字面完全匹配。如果因→果的关系在生成图中任何地方能找到"
    "（可能由多条边组合而成），判定为覆盖。"
)

JUDGE_PROMPT = """/no_think
# 参考因果图中的因果对
因 (Causes): {causes}
果 (Effect): {effect}

# 学生生成的因果图（在此图中搜索）
{gen_dag}

# 输出要求
学生的因果图是否包含与此等价的因果关系（即存在一条因果覆盖该 因→果）？
不要输出任何思考过程或解释，第一个词必须是 YES（覆盖）或 NO（未覆盖）。"""


def parse_verdict(text: str) -> bool:
    """解析 judge 输出，返回 True=覆盖(YES), False=missing(NO)。"""
    # 取【最后一个】YES/NO：thinking 若泄漏，真正 verdict 在末尾；首个常是规则复述。
    matches = re.findall(r'\b(YES|NO)\b', text, re.IGNORECASE)
    if not matches:
        return False  # 解析失败，保守判 missing
    return matches[-1].upper() == "YES"


def parse_gold_dag_pairs(dag_text: str) -> list:
    """将 gold DAG 文本切成因果对序列 [(causes, effect), ...]"""
    return [(m.group(1), m.group(2)) for m in _DAG_CLAUSE_RE.finditer(dag_text)]


def get_gold_dag(sample: dict) -> str:
    """从 gold sample 中提取 DAG 文本。优先 fused_dag，回退 positive.dag。"""
    return sample.get("fused_dag") or sample.get("positive", {}).get("dag") or ""


def build_judge_messages(causes: str, effect: str, gen_dag: str) -> list:
    """构造 judge 的 chat messages（Qwen3.5 chat template）。"""
    prompt = JUDGE_PROMPT.format(causes=causes, effect=effect, gen_dag=gen_dag)
    return [
        {"role": "system", "content": JUDGE_SYSTEM},
        {"role": "user", "content": prompt},
    ]


def main():
    ap = argparse.ArgumentParser(description="方案K judge: 逐条因果对比对")
    ap.add_argument("--judge", required=True, help="Qwen3.5-9B 模型路径")
    ap.add_argument("--generated", required=True, help="keep_all 采样输出 JSON")
    ap.add_argument("--gold", required=True, help="MATH.json（gold DAG 来源）")
    ap.add_argument("--output", required=True, help="输出 missing_pairs JSON 路径")
    ap.add_argument("--gpu_mem", type=float, default=0.45)
    ap.add_argument("--max_model_len", type=int, default=4096)
    ap.add_argument("--spot_check", type=int, default=0, help="打印 N 个 judge 输入输出样本供人工抽检")
    ap.add_argument("--limit", type=int, default=0, help="只判前 N 个问题（快速验证用，0=全部）")
    args = ap.parse_args()

    # 加载数据
    gen_data = json.load(open(args.generated))
    if args.limit > 0:
        gen_data = gen_data[:args.limit]
        print(f"快速验证模式：只判前 {args.limit} 个问题", flush=True)
    gold_data = json.load(open(args.gold))
    gold_data = gold_data if isinstance(gold_data, list) else gold_data.get("data", gold_data)
    # 建立 source_idx -> gold sample 映射
    gold_by_idx = {}
    for s in gold_data:
        idx = s.get("source_idx", gold_data.index(s))
        gold_by_idx[idx] = s

    # 加载 judge 模型
    from vllm import LLM, SamplingParams
    t0 = time.time()
    llm = LLM(model=args.judge, gpu_memory_utilization=args.gpu_mem,
              max_model_len=args.max_model_len, dtype="bfloat16", trust_remote_code=True,
              enforce_eager=True, language_model_only=True,
              attention_config={"backend": os.environ.get("DDST_VLLM_ATTENTION_BACKEND", "TRITON_ATTN")})
    print(f"Judge 模型加载完成 ({time.time()-t0:.0f}s)", flush=True)

    sp = SamplingParams(temperature=0.0, max_tokens=32)

    # 收集所有 judge 调用
    all_calls = []  # [(question, gen_dag, gold_pairs, pair_idx)]
    for item in gen_data:
        idx = item["source_idx"]
        gen_dag = item.get("dag", "")
        gold_sample = gold_by_idx.get(idx, {})
        gold_dag = get_gold_dag(gold_sample)
        gold_pairs = parse_gold_dag_pairs(gold_dag)
        for pi, (causes, effect) in enumerate(gold_pairs):
            all_calls.append((item["question"], gen_dag, causes, effect, pi))

    # 批量调用 judge（禁 Qwen3.5 thinking 模式，输出干净 YES/NO）
    print(f"共 {len(all_calls)} 条 judge 调用，开始推理...", flush=True)
    judge_inputs = [build_judge_messages(c, e, g) for (_, g, c, e, _) in all_calls]
    t1 = time.time()
    judge_outputs = llm.chat(judge_inputs, sp, chat_template_kwargs={"enable_thinking": False})
    print(f"Judge 推理完成 ({time.time()-t1:.0f}s, {len(all_calls)} calls)", flush=True)

    # 解析结果
    missing_pairs = {}  # question -> [missing_pair_idx]
    spot_check_samples = []  # 抽检样本

    call_idx = 0
    for item in gen_data:
        question = item["question"]
        idx = item["source_idx"]
        gen_dag = item.get("dag", "")
        gold_sample = gold_by_idx.get(idx, {})
        gold_dag = get_gold_dag(gold_sample)
        gold_pairs = parse_gold_dag_pairs(gold_dag)

        if not gen_dag or not gold_pairs:
            # 兜底：gen DAG 为空/解析失败，全部判 missing
            if gold_pairs:
                missing_pairs[question] = list(range(len(gold_pairs)))
            continue

        miss_idx = []
        for pi, (causes, effect) in enumerate(gold_pairs):
            verdict_text = judge_outputs[call_idx].outputs[0].text
            is_covered = parse_verdict(verdict_text)
            if not is_covered:
                miss_idx.append(pi)
            # 抽检
            if len(spot_check_samples) < args.spot_check and random.random() < 0.05:
                spot_check_samples.append({
                    "question": question[:80] + "...",
                    "pair_idx": pi,
                    "causes": causes[:100],
                    "effect": effect[:100],
                    "gen_dag_preview": gen_dag[:200],
                    "judge_output": verdict_text.strip(),
                    "verdict": "YES" if is_covered else "NO",
                })
            call_idx += 1

        if miss_idx:
            missing_pairs[question] = miss_idx

    # 导出
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    json.dump(missing_pairs, open(args.output, "w"), ensure_ascii=False, indent=2)

    # 统计
    total_q = len(gen_data)
    q_with_missing = len(missing_pairs)
    total_gold_pairs = sum(len(parse_gold_dag_pairs(
        get_gold_dag(gold_by_idx.get(item["source_idx"], {})))
    ) for item in gen_data)
    total_missing = sum(len(v) for v in missing_pairs.values())
    avg_missing_rate = total_missing / total_gold_pairs if total_gold_pairs > 0 else 0

    print("=" * 60, flush=True)
    print("方案K Judge 完成", flush=True)
    print(f"  判定问题数: {total_q}", flush=True)
    print(f"  有 missing 的问题: {q_with_missing}/{total_q}", flush=True)
    print(f"  gold 因果对总数: {total_gold_pairs}", flush=True)
    print(f"  missing 因果对总数: {total_missing}", flush=True)
    print(f"  平均 missing 比例: {100*avg_missing_rate:.1f}%", flush=True)
    print(f"  judge 调用总数: {len(all_calls)}", flush=True)
    print(f"  耗时: {time.time()-t0:.0f}s", flush=True)
    print(f"  输出: {args.output}", flush=True)
    print("=" * 60, flush=True)

    # Spot check
    if spot_check_samples:
        print(f"\n--- Spot Check ({len(spot_check_samples)} samples) ---", flush=True)
        for sc in spot_check_samples:
            print(json.dumps(sc, ensure_ascii=False, indent=2), flush=True)
            print("---", flush=True)


if __name__ == "__main__":
    main()
