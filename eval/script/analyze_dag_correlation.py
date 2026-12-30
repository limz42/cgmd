#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
统计因果图格式正确性与答案正确性之间的相关性

该脚本分析模型输出的因果图（DAG）格式是否正确，并计算其与答案正确性之间的相关性指标。
"""

import json
import re
from pathlib import Path
from collections import Counter
from scipy import stats
import numpy as np

# ==================== 配置 ====================
# 输入文件路径
INPUT_FILE = "/workspace/eval/code/eval/results/Date_test/google/gemma-7b-it/eval_lora_template/final/results.json"

# 输出文件路径
OUTPUT_DIR = Path(INPUT_FILE).parent
STATS_FILE = OUTPUT_DIR / "dag_correctness_correlation_stats.json"


# ==================== 函数定义 ====================

def extract_dag_section(response: str) -> str:
    """
    从模型回复中提取DAG部分

    Args:
        response: 模型的完整回复

    Returns:
        DAG部分的文本，如果不存在则返回空字符串
    """
    # 匹配 # DAG 到 # Reasoning 之间的内容
    dag_match = re.search(r'# DAG\s*(.*?)(?=# Reasoning|$)', response, re.DOTALL | re.IGNORECASE)
    if dag_match:
        return dag_match.group(1).strip()
    return ""


def parse_dag_edges(dag_text: str) -> list:
    """
    解析DAG文本，提取因果边

    Args:
        dag_text: DAG部分的文本

    Returns:
        因果边列表，每个元素为 (cause, effect) 元组
    """
    edges = []
    # 匹配 [Causes]: xxx [Effect]: xxx 格式
    pattern = r'\[Causes\]:\s*(.+?)\s*\[Effect\]:\s*(.+?)(?=\[Causes\]|$)'
    matches = re.findall(pattern, dag_text, re.DOTALL)

    for cause, effect in matches:
        cause = cause.strip()
        effect = effect.strip()
        if cause and effect:
            edges.append((cause, effect))

    return edges


def check_dag_format(response: str) -> dict:
    """
    检查DAG格式是否正确

    Args:
        response: 模型的完整回复

    Returns:
        包含检查结果的字典：
        - has_dag_section: 是否有DAG部分
        - has_valid_edges: 是否有有效的因果边
        - edge_count: 边的数量
        - edges: 边列表
        - is_format_correct: 格式是否正确
    """
    result = {
        'has_dag_section': False,
        'has_valid_edges': False,
        'edge_count': 0,
        'edges': [],
        'is_format_correct': False
    }

    # 提取DAG部分
    dag_text = extract_dag_section(response)
    if not dag_text:
        return result

    result['has_dag_section'] = True

    # 解析边
    edges = parse_dag_edges(dag_text)
    result['edges'] = edges
    result['edge_count'] = len(edges)

    # 检查是否有有效边
    if edges:
        result['has_valid_edges'] = True
        result['is_format_correct'] = True

    return result


def calculate_correlation(dag_correctness: list, answer_correctness: list) -> dict:
    """
    计算因果图格式正确性与答案正确性之间的相关性

    Args:
        dag_correctness: 因果图格式正确性列表 (True/False)
        answer_correctness: 答案正确性列表 (True/False)

    Returns:
        包含各种相关性指标的字典
    """
    # 转换为numpy数组
    dag_arr = np.array(dag_correctness, dtype=int)
    ans_arr = np.array(answer_correctness, dtype=int)

    # 计算皮尔逊相关系数
    pearson_corr, pearson_pvalue = stats.pearsonr(dag_arr, ans_arr)

    # 计算斯皮尔曼相关系数
    spearman_corr, spearman_pvalue = stats.spearmanr(dag_arr, ans_arr)

    # 计算点二列相关系数（等同于皮尔逊）
    point_biserial_corr, point_biserial_pvalue = stats.pointbiserialr(dag_arr, ans_arr)

    # 计算卡方检验
    contingency_table = Counter(zip(dag_correctness, answer_correctness))

    # 构建列联表
    #                answer_correct  answer_wrong
    # dag_correct        a              b
    # dag_wrong          c              d
    a = contingency_table.get((True, True), 0)
    b = contingency_table.get((True, False), 0)
    c = contingency_table.get((False, True), 0)
    d = contingency_table.get((False, False), 0)

    # 卡方检验
    chi2, chi2_pvalue, dof, expected = stats.chi2_contingency([[a, b], [c, d]])

    # 计算Phi系数（2x2列联表的相关系数）
    phi_coefficient = (a * d - b * c) / np.sqrt((a + b) * (c + d) * (a + c) * (b + d)) if (a + b) * (c + d) * (a + c) * (b + d) > 0 else 0

    return {
        'pearson_correlation': float(pearson_corr),
        'pearson_p_value': float(pearson_pvalue),
        'spearman_correlation': float(spearman_corr),
        'spearman_p_value': float(spearman_pvalue),
        'point_biserial_correlation': float(point_biserial_corr),
        'point_biserial_p_value': float(point_biserial_pvalue),
        'chi_square': float(chi2),
        'chi_square_p_value': float(chi2_pvalue),
        'chi_square_dof': int(dof),
        'phi_coefficient': float(phi_coefficient),
        'contingency_table': {
            'dag_correct_answer_correct': a,
            'dag_correct_answer_wrong': b,
            'dag_wrong_answer_correct': c,
            'dag_wrong_answer_wrong': d
        }
    }


def analyze_results(input_file: str) -> dict:
    """
    分析结果文件，计算因果图格式正确性与答案正确性之间的相关性

    Args:
        input_file: 结果文件路径

    Returns:
        包含分析结果的字典
    """
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # 存储每个样本的分析结果
    sample_results = []
    dag_correctness = []
    answer_correctness = []

    # 遍历所有结果
    for batch in data:
        for result in batch['results']:
            response = result['response']
            is_answer_correct = result['is_correct']

            # 检查DAG格式
            dag_check = check_dag_format(response)

            sample_result = {
                'sample_index': result['sample_index'],
                'is_answer_correct': is_answer_correct,
                'has_dag_section': dag_check['has_dag_section'],
                'has_valid_edges': dag_check['has_valid_edges'],
                'edge_count': dag_check['edge_count'],
                'is_dag_format_correct': dag_check['is_format_correct']
            }

            sample_results.append(sample_result)
            dag_correctness.append(dag_check['is_format_correct'])
            answer_correctness.append(is_answer_correct)

    # 计算相关性
    correlation_stats = calculate_correlation(dag_correctness, answer_correctness)

    # 计算总体统计
    total_samples = len(sample_results)
    dag_correct_count = sum(dag_correctness)
    answer_correct_count = sum(answer_correctness)

    # 计算条件概率
    # P(answer_correct | dag_correct)
    dag_correct_indices = [i for i, x in enumerate(dag_correctness) if x]
    if dag_correct_indices:
        answer_correct_given_dag_correct = sum(answer_correctness[i] for i in dag_correct_indices) / len(dag_correct_indices)
    else:
        answer_correct_given_dag_correct = 0

    # P(answer_correct | dag_wrong)
    dag_wrong_indices = [i for i, x in enumerate(dag_correctness) if not x]
    if dag_wrong_indices:
        answer_correct_given_dag_wrong = sum(answer_correctness[i] for i in dag_wrong_indices) / len(dag_wrong_indices)
    else:
        answer_correct_given_dag_wrong = 0

    return {
        'total_samples': total_samples,
        'dag_correct_count': dag_correct_count,
        'dag_correct_rate': dag_correct_count / total_samples if total_samples > 0 else 0,
        'answer_correct_count': answer_correct_count,
        'answer_correct_rate': answer_correct_count / total_samples if total_samples > 0 else 0,
        'conditional_probabilities': {
            'p_answer_correct_given_dag_correct': answer_correct_given_dag_correct,
            'p_answer_correct_given_dag_wrong': answer_correct_given_dag_wrong
        },
        'correlation_statistics': correlation_stats,
        'sample_details': sample_results
    }


def main():
    """主函数"""
    print(f"正在分析文件: {INPUT_FILE}")

    # 分析结果
    results = analyze_results(INPUT_FILE)

    # 保存统计结果（不包含详细样本信息）
    stats_output = {
        'total_samples': results['total_samples'],
        'dag_correct_count': results['dag_correct_count'],
        'dag_correct_rate': results['dag_correct_rate'],
        'answer_correct_count': results['answer_correct_count'],
        'answer_correct_rate': results['answer_correct_rate'],
        'conditional_probabilities': results['conditional_probabilities'],
        'correlation_statistics': results['correlation_statistics']
    }

    with open(STATS_FILE, 'w', encoding='utf-8') as f:
        json.dump(stats_output, f, ensure_ascii=False, indent=2)

    print(f"\n统计结果已保存到: {STATS_FILE}")

    # 打印关键结果
    print("\n" + "=" * 60)
    print("因果图格式正确性与答案正确性相关性分析结果")
    print("=" * 60)
    print(f"\n总样本数: {results['total_samples']}")
    print(f"因果图格式正确数: {results['dag_correct_count']} ({results['dag_correct_rate']*100:.2f}%)")
    print(f"答案正确数: {results['answer_correct_count']} ({results['answer_correct_rate']*100:.2f}%)")

    print("\n列联表:")
    ct = results['correlation_statistics']['contingency_table']
    print(f"  DAG正确 & 答案正确: {ct['dag_correct_answer_correct']}")
    print(f"  DAG正确 & 答案错误: {ct['dag_correct_answer_wrong']}")
    print(f"  DAG错误 & 答案正确: {ct['dag_wrong_answer_correct']}")
    print(f"  DAG错误 & 答案错误: {ct['dag_wrong_answer_wrong']}")

    print("\n条件概率:")
    cp = results['conditional_probabilities']
    print(f"  P(答案正确 | DAG正确): {cp['p_answer_correct_given_dag_correct']*100:.2f}%")
    print(f"  P(答案正确 | DAG错误): {cp['p_answer_correct_given_dag_wrong']*100:.2f}%")

    print("\n相关性指标:")
    cs = results['correlation_statistics']
    print(f"  皮尔逊相关系数: {cs['pearson_correlation']:.4f} (p={cs['pearson_p_value']:.4f})")
    print(f"  斯皮尔曼相关系数: {cs['spearman_correlation']:.4f} (p={cs['spearman_p_value']:.4f})")
    print(f"  Phi系数: {cs['phi_coefficient']:.4f}")
    print(f"  卡方检验: χ²={cs['chi_square']:.4f}, p={cs['chi_square_p_value']:.4f}")

    # 判断相关性显著性
    alpha = 0.05
    if cs['pearson_p_value'] < alpha:
        print(f"\n结论: 皮尔逊相关系数在α={alpha}水平上显著")
    else:
        print(f"\n结论: 皮尔逊相关系数在α={alpha}水平上不显著")


if __name__ == "__main__":
    main()