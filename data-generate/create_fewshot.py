# 为缺少fewshot文件的数据集创建对应的fewshot文件
# 从all目录中选取样本，生成fused_dag等字段，保存为fewshot文件

import json
import os
import random

# ==================== 配置 ====================
ALL_DIR = os.path.join(os.path.dirname(__file__), "fusion/data/all")
FEWSHOT_DIR = os.path.join(os.path.dirname(__file__), "fusion/data/fewshot")
NUM_FEWSHOT = 8
RANDOM_SEED = 42
DATASETS = ["GSM8K", "CSQA", "TabMWP", "MATH"]
# =============================================


def load_json(filepath):
    """加载JSON文件"""
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data, filepath):
    """保存JSON文件"""
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def select_examples(data, n, seed=RANDOM_SEED):
    """从数据中均匀选取n个样本，确保样本多样性"""
    rng = random.Random(seed)
    if len(data) <= n:
        return data
    indices = sorted(rng.sample(range(len(data)), n))
    return [data[i] for i in indices]


def fuse_dag_from_positives(positive_list, gold_answer):
    """根据positive样本列表融合生成fused_dag、fused_dag_reasoning、fused_dag_answer

    融合策略：
    1. 提取所有positive样本的dag和dag_reasoning
    2. 选取最简洁且完整的dag作为fused_dag基础
    3. 选取最简洁且完整的dag_reasoning作为fused_dag_reasoning基础
    4. fused_dag_answer统一使用gold_answer
    """
    if not positive_list:
        return {
            "fused_dag": "",
            "fused_dag_reasoning": "",
            "fused_dag_answer": str(gold_answer),
        }

    valid_positives = [p for p in positive_list if p.get("dag") and p.get("dag_reasoning")]
    if not valid_positives:
        return {
            "fused_dag": "",
            "fused_dag_reasoning": "",
            "fused_dag_answer": str(gold_answer),
        }

    fused_dag = _fuse_dag_content(valid_positives)
    fused_dag_reasoning = _fuse_reasoning_content(valid_positives)

    return {
        "fused_dag": fused_dag,
        "fused_dag_reasoning": fused_dag_reasoning,
        "fused_dag_answer": str(gold_answer),
    }


def _fuse_dag_content(positives):
    """融合多个模型的DAG，生成简洁的fused_dag

    策略：提取所有DAG的因果对，去重后按出现频率排序，
    选取高频且关键的因果对组成融合DAG
    """
    all_pairs = []
    for p in positives:
        dag_text = p.get("dag", "")
        pairs = _parse_dag_pairs(dag_text)
        all_pairs.extend(pairs)

    pair_freq = {}
    for cause, effect in all_pairs:
        key = (cause.strip().lower(), effect.strip().lower())
        if key not in pair_freq:
            pair_freq[key] = {"cause": cause.strip(), "effect": effect.strip(), "count": 0}
        pair_freq[key]["count"] += 1

    sorted_pairs = sorted(pair_freq.values(), key=lambda x: -x["count"])

    num_models = len(positives)
    selected = []
    for pair in sorted_pairs:
        if pair["count"] >= num_models * 0.5 or len(selected) < len(sorted_pairs) * 0.6:
            selected.append(pair)
        if len(selected) >= max(4, len(sorted_pairs) // num_models + 2):
            break

    if not selected:
        shortest = min(positives, key=lambda x: len(x.get("dag", "")))
        return shortest.get("dag", "")

    fused_lines = []
    for pair in selected:
        fused_lines.append(f"[Causes]: {pair['cause']}  [Effect]: {pair['effect']}")
    return "\n".join(fused_lines)


def _parse_dag_pairs(dag_text):
    """解析DAG文本中的因果对"""
    pairs = []
    lines = dag_text.strip().split("\n")
    for line in lines:
        line = line.strip()
        if "[Causes]:" in line and "[Effect]:" in line:
            parts = line.split("[Causes]:", 1)
            if len(parts) < 2:
                continue
            rest = parts[1]
            cause_effect = rest.split("[Effect]:", 1)
            if len(cause_effect) < 2:
                continue
            cause = cause_effect[0].strip()
            effect = cause_effect[1].strip()
            if cause and effect:
                pairs.append((cause, effect))
    return pairs


def _fuse_reasoning_content(positives):
    """融合多个模型的推理过程，生成简洁的fused_dag_reasoning

    策略：选取最简洁的推理过程作为基础，提取关键步骤
    """
    valid = [p for p in positives if p.get("dag_reasoning")]
    if not valid:
        return ""

    shortest = min(valid, key=lambda x: len(x.get("dag_reasoning", "")))
    reasoning = shortest.get("dag_reasoning", "")

    steps = _parse_reasoning_steps(reasoning)
    if len(steps) <= 5:
        return reasoning

    fused_steps = []
    step_interval = max(1, len(steps) // 4)
    selected_indices = list(range(0, len(steps), step_interval))
    if (len(steps) - 1) not in selected_indices:
        selected_indices.append(len(steps) - 1)

    for i in selected_indices:
        if i < len(steps):
            fused_steps.append(steps[i])

    return "\n\n".join(fused_steps)


def _parse_reasoning_steps(reasoning_text):
    """解析推理过程中的步骤"""
    steps = []
    current_step = []
    for line in reasoning_text.split("\n"):
        line = line.strip()
        if line.startswith("Step ") and current_step:
            steps.append("\n".join(current_step))
            current_step = [line]
        else:
            current_step.append(line)
    if current_step:
        steps.append("\n".join(current_step))
    return [s.strip() for s in steps if s.strip()]


def create_fewshot_file(dataset_name):
    """为指定数据集创建fewshot文件"""
    all_path = os.path.join(ALL_DIR, f"{dataset_name}.json")
    fewshot_path = os.path.join(FEWSHOT_DIR, f"{dataset_name}_fewshot.json")

    if os.path.exists(fewshot_path):
        print(f"[跳过] {dataset_name} fewshot文件已存在: {fewshot_path}")
        return False

    if not os.path.exists(all_path):
        print(f"[错误] {dataset_name} all文件不存在: {all_path}")
        return False

    print(f"[处理] 正在为 {dataset_name} 创建fewshot文件...")
    data = load_json(all_path)
    print(f"  - 原始数据量: {len(data)}")

    examples = select_examples(data, NUM_FEWSHOT)
    print(f"  - 选取样本数: {len(examples)}")

    for i, example in enumerate(examples):
        positive = example.get("positive", [])
        gold_answer = example.get("gold_answer", "")
        fused = fuse_dag_from_positives(positive, gold_answer)
        example["fused_dag"] = fused["fused_dag"]
        example["fused_dag_reasoning"] = fused["fused_dag_reasoning"]
        example["fused_dag_answer"] = fused["fused_dag_answer"]
        print(f"  - 样本 {i + 1}/{len(examples)} 处理完成")

    save_json(examples, fewshot_path)
    print(f"[完成] {dataset_name} fewshot文件已保存: {fewshot_path}")
    return True


def main():
    """主函数：为所有缺少fewshot文件的数据集创建对应的fewshot文件"""
    os.makedirs(FEWSHOT_DIR, exist_ok=True)

    stats = {"success": [], "skipped": [], "failed": []}

    for dataset in DATASETS:
        fewshot_path = os.path.join(FEWSHOT_DIR, f"{dataset}_fewshot.json")
        if os.path.exists(fewshot_path):
            stats["skipped"].append(dataset)
            print(f"[跳过] {dataset} fewshot文件已存在")
            continue

        result = create_fewshot_file(dataset)
        if result:
            stats["success"].append(dataset)
        else:
            stats["failed"].append(dataset)

    print("\n" + "=" * 50)
    print("处理统计:")
    print(f"  成功创建: {len(stats['success'])} 个 - {stats['success']}")
    print(f"  已存在跳过: {len(stats['skipped'])} 个 - {stats['skipped']}")
    print(f"  失败: {len(stats['failed'])} 个 - {stats['failed']}")

    stats_path = os.path.join(FEWSHOT_DIR, "creation_stats.json")
    save_json(stats, stats_path)
    print(f"统计信息已保存: {stats_path}")


if __name__ == "__main__":
    main()
