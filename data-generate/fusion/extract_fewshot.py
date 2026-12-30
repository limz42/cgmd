"""
从ANLI数据集中抽取有代表性的样本作为fewshot示例
将每个样本中三个模型的回答融合为一个统一的回答
"""

import json
import os
from typing import List, Dict, Any

# ==================== 配置参数 ====================
INPUT_FILE = "./data-generate/fusion/data/input/ANLI.json"
OUTPUT_DIR = "./data-generate/fusion/data/fewshot"
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "ANLI_fewshot.json")
NUM_SAMPLES = 10  # 抽取的样本数量
SAMPLES_PER_ANSWER = {  # 每种答案类型抽取的样本数
    "A": 3,  # entailment
    "B": 4,  # neutral
    "C": 3   # contradiction
}


def load_json_data(file_path: str) -> List[Dict[str, Any]]:
    """
    加载JSON数据文件
    
    Args:
        file_path: JSON文件路径
        
    Returns:
        数据列表
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def save_json_data(data: Any, file_path: str) -> None:
    """
    保存数据到JSON文件
    
    Args:
        data: 要保存的数据
        file_path: 输出文件路径
    """
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def select_representative_samples(data: List[Dict[str, Any]], 
                                   num_per_answer: Dict[str, int]) -> List[Dict[str, Any]]:
    """
    选择有代表性的样本，按照答案类型均衡抽取
    
    Args:
        data: 完整数据集
        num_per_answer: 每种答案类型抽取的样本数量
        
    Returns:
        选中的样本列表
    """
    samples_by_answer = {"A": [], "B": [], "C": []}
    
    for sample in data:
        answer = sample.get("gold_answer", "")
        if answer in samples_by_answer:
            samples_by_answer[answer].append(sample)
    
    selected_samples = []
    for answer, count in num_per_answer.items():
        available = samples_by_answer[answer]
        selected_count = min(count, len(available))
        selected_samples.extend(available[:selected_count])
        print(f"从答案类型 {answer} 中抽取了 {selected_count} 个样本")
    
    return selected_samples


def fuse_responses(positive_responses: List[Dict[str, Any]]) -> Dict[str, str]:
    """
    融合三个模型的回答为一个统一的回答，不标注模型来源
    
    Args:
        positive_responses: 三个模型的正向回答列表
        
    Returns:
        融合后的回答字典，包含融合的dag、dag_reasoning和dag_answer
    """
    if not positive_responses:
        return {"fused_dag": "", "fused_dag_reasoning": "", "fused_dag_answer": ""}
    
    fused_dag_parts = []
    fused_reasoning_parts = []
    answer_votes = {}
    
    for response in positive_responses:
        dag = response.get("dag", "")
        reasoning = response.get("dag_reasoning", "")
        answer = response.get("dag_answer", "")
        
        if dag:
            fused_dag_parts.append(dag)
        if reasoning:
            fused_reasoning_parts.append(reasoning)
        
        answer_votes[answer] = answer_votes.get(answer, 0) + 1
    
    fused_dag = "\n\n".join(fused_dag_parts)
    fused_reasoning = "\n\n".join(fused_reasoning_parts)
    fused_answer = max(answer_votes, key=answer_votes.get) if answer_votes else ""
    
    return {
        "fused_dag": fused_dag,
        "fused_dag_reasoning": fused_reasoning,
        "fused_dag_answer": fused_answer
    }


def process_samples(samples: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    处理样本，添加融合回答字段
    
    Args:
        samples: 原始样本列表
        
    Returns:
        处理后的样本列表
    """
    processed_samples = []
    
    for i, sample in enumerate(samples, 1):
        print(f"处理样本 {i}/{len(samples)}...")
        
        positive_responses = sample.get("positive", [])
        fused = fuse_responses(positive_responses)
        
        processed_sample = sample.copy()
        processed_sample["fused_dag"] = fused["fused_dag"]
        processed_sample["fused_dag_reasoning"] = fused["fused_dag_reasoning"]
        processed_sample["fused_dag_answer"] = fused["fused_dag_answer"]
        
        processed_samples.append(processed_sample)
    
    return processed_samples


def main():
    """主函数"""
    print("=" * 50)
    print("开始抽取fewshot样本")
    print("=" * 50)
    
    print(f"\n加载数据文件: {INPUT_FILE}")
    data = load_json_data(INPUT_FILE)
    print(f"总共加载 {len(data)} 个样本")
    
    print(f"\n按答案类型抽取样本...")
    selected_samples = select_representative_samples(data, SAMPLES_PER_ANSWER)
    print(f"共抽取 {len(selected_samples)} 个样本")
    
    print(f"\n处理样本，融合回答...")
    processed_samples = process_samples(selected_samples)
    
    print(f"\n保存到: {OUTPUT_FILE}")
    save_json_data(processed_samples, OUTPUT_FILE)
    print("保存完成！")
    
    print("\n样本统计:")
    answer_counts = {"A": 0, "B": 0, "C": 0}
    for sample in processed_samples:
        answer = sample.get("gold_answer", "")
        if answer in answer_counts:
            answer_counts[answer] += 1
    for answer, count in answer_counts.items():
        print(f"  答案类型 {answer}: {count} 个样本")


if __name__ == "__main__":
    main()