#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
分析因果图few-shot推理的错误案例中受示例干扰的比例
"""

import json
from pathlib import Path

# 配置路径
RESULTS_DIR = Path("/workspace/eval/code/eval/context_test/results")

def analyze_fewshot_interference():
    """分析few-shot示例干扰情况"""
    
    # 读取两个实验的结果
    causal_graph_results = json.loads(
        (RESULTS_DIR / "gemma-7b-it_CSQA_few_shot_with_causal_graph" / "results.json").read_text()
    )
    reasoning_results = json.loads(
        (RESULTS_DIR / "gemma-7b-it_CSQA_reasoning_few_shot" / "results.json").read_text()
    )
    
    # 统计因果图方法的错误案例
    causal_errors = [r for r in causal_graph_results if not r["is_correct"]]
    
    # 示例答案是E，统计回答E的错误案例
    e_answer_errors = [r for r in causal_errors if r["predicted"] == "E"]
    
    # 统计回答E但正确答案不是E的情况（真正的示例干扰）
    e_interference_errors = [r for r in e_answer_errors if r["gold"] != "E"]
    
    # 统计回答E且正确答案确实是E的情况（不是干扰，只是其他原因错误）
    # 这里需要检查：如果正确答案是E但预测也是E，那应该是正确的，不应该在错误列表中
    # 所以e_answer_errors中的所有案例都是干扰
    
    print("=" * 60)
    print("因果图Few-shot方法错误分析")
    print("=" * 60)
    
    print(f"\n总样本数: {len(causal_graph_results)}")
    print(f"错误案例数: {len(causal_errors)}")
    print(f"回答'E'的错误案例数: {len(e_answer_errors)}")
    print(f"受示例干扰(回答E但正确答案非E)的比例: {len(e_answer_errors) / len(causal_errors) * 100:.2f}%")
    
    # 进一步分析：对比两种方法的错误差异
    reasoning_errors = [r for r in reasoning_results if not r["is_correct"]]
    
    print(f"\n无因果图Few-shot方法错误案例数: {len(reasoning_errors)}")
    
    # 统计无因果图方法中回答E的错误案例
    reasoning_e_errors = [r for r in reasoning_errors if r["predicted"] == "E"]
    print(f"无因果图方法回答'E'的错误案例数: {len(reasoning_e_errors)}")
    print(f"无因果图方法中'E'错误占比: {len(reasoning_e_errors) / len(reasoning_errors) * 100:.2f}%")
    
    # 对比分析：找出因果图方法因干扰而错，但无因果图方法正确的案例
    interference_only_errors = []
    for r in causal_errors:
        if r["predicted"] == "E" and r["gold"] != "E":
            # 查找对应的无因果图结果
            idx = r["sample_index"]
            corresponding = reasoning_results[idx]
            if corresponding["is_correct"]:
                interference_only_errors.append({
                    "sample_index": idx,
                    "question": r["question"],
                    "gold": r["gold"],
                    "causal_predicted": r["predicted"],
                    "reasoning_predicted": corresponding["predicted"]
                })
    
    print(f"\n因示例干扰导致错误(无因果图方法正确)的案例数: {len(interference_only_errors)}")
    print(f"纯干扰导致的错误占比: {len(interference_only_errors) / len(causal_errors) * 100:.2f}%")
    
    # 显示部分典型案例
    print("\n" + "=" * 60)
    print("典型案例展示（前10个受干扰案例）")
    print("=" * 60)
    
    for i, case in enumerate(interference_only_errors[:10]):
        print(f"\n案例 {i+1} (索引 {case['sample_index']}):")
        print(f"问题: {case['question'][:100]}...")
        print(f"正确答案: {case['gold']}")
        print(f"因果图方法预测: {case['causal_predicted']} (受干扰)")
        print(f"无因果图方法预测: {case['reasoning_predicted']} (正确)")
    
    # 统计其他类型的错误模式
    print("\n" + "=" * 60)
    print("错误答案分布对比")
    print("=" * 60)
    
    # 因果图方法的错误答案分布
    causal_pred_dist = {}
    for r in causal_errors:
        pred = r["predicted"]
        causal_pred_dist[pred] = causal_pred_dist.get(pred, 0) + 1
    
    print("\n因果图方法错误答案分布:")
    for pred, count in sorted(causal_pred_dist.items(), key=lambda x: -x[1]):
        print(f"  {pred}: {count} ({count/len(causal_errors)*100:.1f}%)")
    
    # 无因果图方法的错误答案分布
    reasoning_pred_dist = {}
    for r in reasoning_errors:
        pred = r["predicted"]
        reasoning_pred_dist[pred] = reasoning_pred_dist.get(pred, 0) + 1
    
    print("\n无因果图方法错误答案分布:")
    for pred, count in sorted(reasoning_pred_dist.items(), key=lambda x: -x[1]):
        print(f"  {pred}: {count} ({count/len(reasoning_errors)*100:.1f}%)")
    
    # 保存详细分析结果
    analysis_result = {
        "total_samples": len(causal_graph_results),
        "causal_graph_method": {
            "total_errors": len(causal_errors),
            "e_answer_errors": len(e_answer_errors),
            "e_interference_ratio": len(e_answer_errors) / len(causal_errors) * 100,
            "pure_interference_errors": len(interference_only_errors),
            "pure_interference_ratio": len(interference_only_errors) / len(causal_errors) * 100,
            "error_distribution": causal_pred_dist
        },
        "reasoning_method": {
            "total_errors": len(reasoning_errors),
            "e_answer_errors": len(reasoning_e_errors),
            "e_error_ratio": len(reasoning_e_errors) / len(reasoning_errors) * 100,
            "error_distribution": reasoning_pred_dist
        },
        "interference_cases": interference_only_errors
    }
    
    output_path = RESULTS_DIR / "fewshot_interference_analysis.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(analysis_result, f, ensure_ascii=False, indent=2)
    
    print(f"\n详细分析结果已保存至: {output_path}")
    
    return analysis_result

if __name__ == "__main__":
    analyze_fewshot_interference()