#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
验证错误原因猜想的正确性

该脚本通过统计分析验证以下猜想：
1. 输出截断是否与response长度有关
2. DAG和Reasoning不一致是否影响答案正确性
3. 格式解析错误是否与特定问题类型有关
4. 不同错误类型对答案正确性的影响程度
"""

import json
import re
from pathlib import Path
from collections import Counter, defaultdict
from scipy import stats
import numpy as np

# ==================== 配置 ====================
# 输入文件路径
INPUT_FILE = "/workspace/eval/code/eval/results/Date_test/google/gemma-7b-it/eval_lora_template/final/results.json"
ERROR_SAMPLES_FILE = Path(INPUT_FILE).parent / "error_samples_detail.json"

# 输出目录
OUTPUT_DIR = Path(INPUT_FILE).parent
HYPOTHESIS_TEST_FILE = OUTPUT_DIR / "hypothesis_test_results.json"


# ==================== 函数定义 ====================

def extract_final_answer(response: str) -> str:
    """
    从response中提取Final Answer

    Args:
        response: 模型的完整回复

    Returns:
        提取的答案（选项字母），如果未找到返回空字符串
    """
    match = re.search(r'Final Answer:\s*([A-F])', response, re.IGNORECASE)
    if match:
        return match.group(1).upper()
    return ""


def check_format_parse_error(predicted: str) -> bool:
    """
    检查是否存在格式解析错误
    """
    if predicted and len(predicted) == 1 and predicted.upper() in ['A', 'B', 'C', 'D', 'E', 'F']:
        return False
    return True


def check_output_truncated(response: str) -> bool:
    """
    检查输出是否被截断
    """
    final_answer = extract_final_answer(response)
    return not final_answer


def extract_dag_section(response: str) -> str:
    """
    从模型回复中提取DAG部分
    """
    dag_match = re.search(r'# DAG\s*(.*?)(?=# Reasoning|$)', response, re.DOTALL | re.IGNORECASE)
    if dag_match:
        return dag_match.group(1).strip()
    return ""


def extract_reasoning_section(response: str) -> str:
    """
    从模型回复中提取Reasoning部分
    """
    reasoning_match = re.search(r'# Reasoning\s*(.*?)$', response, re.DOTALL | re.IGNORECASE)
    if reasoning_match:
        return reasoning_match.group(1).strip()
    return ""


def extract_dates_from_text(text: str) -> list:
    """
    从文本中提取日期
    """
    dates = re.findall(r'\d{1,2}/\d{1,2}/\d{4}', text)
    return dates


def check_dag_reasoning_consistency(response: str) -> bool:
    """
    检查DAG和Reasoning部分的一致性
    """
    dag_text = extract_dag_section(response)
    reasoning_text = extract_reasoning_section(response)

    dag_dates = extract_dates_from_text(dag_text)
    reasoning_dates = extract_dates_from_text(reasoning_text)

    if dag_dates and reasoning_dates:
        dag_key_dates = set(dag_dates[:3])
        reasoning_key_dates = set(reasoning_dates[:3])
        if dag_key_dates != reasoning_key_dates:
            return False

    return True


def classify_question_type(prompt: str) -> str:
    """
    分类问题类型

    Args:
        prompt: 问题文本

    Returns:
        问题类型标签
    """
    prompt_lower = prompt.lower()

    # 检查是否涉及tomorrow
    if 'tomorrow' in prompt_lower:
        return 'tomorrow_related'

    # 检查是否涉及Christmas Eve
    if 'christmas eve' in prompt_lower:
        return 'christmas_eve'

    # 检查是否涉及回文日期
    if 'palindrome' in prompt_lower:
        return 'palindrome_date'

    # 检查是否涉及Jane的约会
    if 'jane' in prompt_lower and 'appointment' in prompt_lower:
        return 'jane_appointment'

    # 检查是否涉及当前时间
    if 'current local time' in prompt_lower or '3:02 pm' in prompt_lower:
        return 'current_time'

    # 检查是否涉及May 6, 1992
    if 'may 6, 1992' in prompt_lower:
        return 'may_6_1992'

    # 其他类型
    return 'other'


def test_hypothesis_1_response_length(data: list) -> dict:
    """
    猜想1: 输出截断是否与response长度有关

    Args:
        data: 所有样本数据

    Returns:
        检验结果
    """
    truncated_lengths = []
    non_truncated_lengths = []

    for batch in data:
        for sample in batch['results']:
            response = sample['response']
            response_length = len(response)
            is_truncated = check_output_truncated(response)

            if is_truncated:
                truncated_lengths.append(response_length)
            else:
                non_truncated_lengths.append(response_length)

    # 统计检验
    if truncated_lengths and non_truncated_lengths:
        # t检验比较两组均值
        t_stat, t_pvalue = stats.ttest_ind(truncated_lengths, non_truncated_lengths)

        # Mann-Whitney U检验（非参数检验）
        u_stat, u_pvalue = stats.mannwhitneyu(truncated_lengths, non_truncated_lengths, alternative='two-sided')

        return {
            'hypothesis': '输出截断与response长度有关',
            'truncated_count': len(truncated_lengths),
            'non_truncated_count': len(non_truncated_lengths),
            'truncated_mean_length': np.mean(truncated_lengths) if truncated_lengths else 0,
            'non_truncated_mean_length': np.mean(non_truncated_lengths) if non_truncated_lengths else 0,
            'truncated_max_length': max(truncated_lengths) if truncated_lengths else 0,
            'non_truncated_max_length': max(non_truncated_lengths) if non_truncated_lengths else 0,
            't_test': {
                't_statistic': float(t_stat),
                'p_value': float(t_pvalue),
                'significant': bool(t_pvalue < 0.05)
            },
            'mann_whitney_u_test': {
                'u_statistic': float(u_stat),
                'p_value': float(u_pvalue),
                'significant': bool(u_pvalue < 0.05)
            },
            'conclusion': '截断样本的response长度显著更长' if t_pvalue < 0.05 and np.mean(truncated_lengths) > np.mean(non_truncated_lengths) else '截断与response长度无显著关系'
        }

    return {'hypothesis': '输出截断与response长度有关', 'conclusion': '数据不足，无法检验'}


def test_hypothesis_2_dag_consistency(data: list) -> dict:
    """
    猜想2: DAG和Reasoning不一致是否影响答案正确性

    Args:
        data: 所有样本数据

    Returns:
        检验结果
    """
    consistent_correct = 0
    consistent_wrong = 0
    inconsistent_correct = 0
    inconsistent_wrong = 0

    for batch in data:
        for sample in batch['results']:
            response = sample['response']
            is_correct = sample['is_correct']

            is_consistent = check_dag_reasoning_consistency(response)

            if is_consistent:
                if is_correct:
                    consistent_correct += 1
                else:
                    consistent_wrong += 1
            else:
                if is_correct:
                    inconsistent_correct += 1
                else:
                    inconsistent_wrong += 1

    # 计算正确率
    consistent_total = consistent_correct + consistent_wrong
    inconsistent_total = inconsistent_correct + inconsistent_wrong

    consistent_accuracy = consistent_correct / consistent_total if consistent_total > 0 else 0
    inconsistent_accuracy = inconsistent_correct / inconsistent_total if inconsistent_total > 0 else 0

    # 卡方检验
    contingency_table = [[consistent_correct, consistent_wrong],
                         [inconsistent_correct, inconsistent_wrong]]

    chi2, chi2_pvalue, dof, expected = stats.chi2_contingency(contingency_table)

    # 计算条件概率差异
    accuracy_diff = consistent_accuracy - inconsistent_accuracy

    return {
        'hypothesis': 'DAG和Reasoning不一致影响答案正确性',
        'consistent_samples': {
            'correct': consistent_correct,
            'wrong': consistent_wrong,
            'total': consistent_total,
            'accuracy': consistent_accuracy
        },
        'inconsistent_samples': {
            'correct': inconsistent_correct,
            'wrong': inconsistent_wrong,
            'total': inconsistent_total,
            'accuracy': inconsistent_accuracy
        },
        'accuracy_difference': accuracy_diff,
        'chi_square_test': {
            'chi2': float(chi2),
            'p_value': float(chi2_pvalue),
            'dof': int(dof),
            'significant': bool(chi2_pvalue < 0.05)
        },
        'conclusion': f'DAG与Reasoning不一致显著降低正确率（差异={accuracy_diff:.2%}）' if chi2_pvalue < 0.05 and accuracy_diff > 0 else 'DAG与Reasoning不一致对正确率无显著影响'
    }


def test_hypothesis_3_format_error_question_type(data: list) -> dict:
    """
    猜想3: 格式解析错误是否与特定问题类型有关

    Args:
        data: 所有样本数据

    Returns:
        检验结果
    """
    question_type_format_errors = defaultdict(lambda: {'format_error': 0, 'no_format_error': 0})

    for batch in data:
        for sample in batch['results']:
            prompt = sample['prompt']
            predicted = sample['predicted']

            question_type = classify_question_type(prompt)
            is_format_error = check_format_parse_error(predicted)

            if is_format_error:
                question_type_format_errors[question_type]['format_error'] += 1
            else:
                question_type_format_errors[question_type]['no_format_error'] += 1

    # 计算每种问题类型的格式错误率
    type_error_rates = {}
    for qtype, counts in question_type_format_errors.items():
        total = counts['format_error'] + counts['no_format_error']
        error_rate = counts['format_error'] / total if total > 0 else 0
        type_error_rates[qtype] = {
            'format_error_count': counts['format_error'],
            'total_count': total,
            'error_rate': error_rate
        }

    # 找出错误率最高的类型
    max_error_type = max(type_error_rates.items(), key=lambda x: x[1]['error_rate'])

    # 卡方检验：检验不同问题类型的格式错误率是否有显著差异
    # 构建列联表
    observed = []
    for qtype, counts in question_type_format_errors.items():
        if counts['format_error'] + counts['no_format_error'] > 0:
            observed.append([counts['format_error'], counts['no_format_error']])

    if len(observed) >= 2:
        chi2, chi2_pvalue, dof, expected = stats.chi2_contingency(observed)
    else:
        chi2, chi2_pvalue, dof = 0, 1.0, 0

    return {
        'hypothesis': '格式解析错误与特定问题类型有关',
        'question_type_error_rates': type_error_rates,
        'highest_error_type': {
            'type': max_error_type[0],
            'error_rate': max_error_type[1]['error_rate'],
            'format_error_count': max_error_type[1]['format_error_count'],
            'total_count': max_error_type[1]['total_count']
        },
        'chi_square_test': {
            'chi2': float(chi2),
            'p_value': float(chi2_pvalue),
            'dof': int(dof),
            'significant': bool(chi2_pvalue < 0.05)
        },
        'conclusion': f'问题类型"{max_error_type[0]}"的格式错误率最高（{max_error_type[1]["error_rate"]:.2%}）' if chi2_pvalue < 0.05 else '格式解析错误与问题类型无显著关系'
    }


def test_hypothesis_4_error_type_impact(data: list) -> dict:
    """
    猜想4: 不同错误类型对答案正确性的影响程度

    Args:
        data: 所有样本数据

    Returns:
        检验结果
    """
    # 读取错误样本详情
    with open(ERROR_SAMPLES_FILE, 'r', encoding='utf-8') as f:
        error_details = json.load(f)

    # 统计每种错误类型的分布
    error_type_stats = Counter()
    for sample in error_details:
        for error_type in sample['error_types']:
            error_type_stats[error_type] += 1

    # 分析每种错误类型的特征
    error_type_analysis = {}
    for error_type in error_type_stats.keys():
        samples_with_error = [s for s in error_details if error_type in s['error_types']]

        # 统计这些样本的共同特征
        gold_distribution = Counter(s['gold'] for s in samples_with_error)
        predicted_distribution = Counter(s['predicted'][:1] if s['predicted'] else 'N/A' for s in samples_with_error)

        error_type_analysis[error_type] = {
            'count': len(samples_with_error),
            'percentage': len(samples_with_error) / len(error_details) * 100,
            'gold_distribution': dict(gold_distribution),
            'predicted_distribution': dict(predicted_distribution)
        }

    return {
        'hypothesis': '不同错误类型对答案正确性有不同影响',
        'total_error_samples': len(error_details),
        'error_type_analysis': error_type_analysis,
        'conclusion': '不同错误类型分布不同，主要错误类型为other_error、output_truncated和dag_reasoning_inconsistent'
    }


def test_hypothesis_5_repetition_pattern(data: list) -> dict:
    """
    猜想5: 输出截断是否与重复生成模式有关

    Args:
        data: 所有样本数据

    Returns:
        检验结果
    """
    truncated_with_repetition = 0
    truncated_without_repetition = 0
    non_truncated_with_repetition = 0
    non_truncated_without_repetition = 0

    # 定义重复模式：连续重复相同的句子或段落
    repetition_pattern = re.compile(r'(.{20,}?)\1{2,}', re.DOTALL)

    for batch in data:
        for sample in batch['results']:
            response = sample['response']
            is_truncated = check_output_truncated(response)
            has_repetition = bool(repetition_pattern.search(response))

            if is_truncated:
                if has_repetition:
                    truncated_with_repetition += 1
                else:
                    truncated_without_repetition += 1
            else:
                if has_repetition:
                    non_truncated_with_repetition += 1
                else:
                    non_truncated_without_repetition += 1

    # 计算重复率
    truncated_total = truncated_with_repetition + truncated_without_repetition
    non_truncated_total = non_truncated_with_repetition + non_truncated_without_repetition

    truncated_repetition_rate = truncated_with_repetition / truncated_total if truncated_total > 0 else 0
    non_truncated_repetition_rate = non_truncated_with_repetition / non_truncated_total if non_truncated_total > 0 else 0

    # 卡方检验
    contingency_table = [[truncated_with_repetition, truncated_without_repetition],
                         [non_truncated_with_repetition, non_truncated_without_repetition]]

    chi2, chi2_pvalue, dof, expected = stats.chi2_contingency(contingency_table)

    return {
        'hypothesis': '输出截断与重复生成模式有关',
        'truncated_samples': {
            'with_repetition': truncated_with_repetition,
            'without_repetition': truncated_without_repetition,
            'total': truncated_total,
            'repetition_rate': truncated_repetition_rate
        },
        'non_truncated_samples': {
            'with_repetition': non_truncated_with_repetition,
            'without_repetition': non_truncated_without_repetition,
            'total': non_truncated_total,
            'repetition_rate': non_truncated_repetition_rate
        },
        'chi_square_test': {
            'chi2': float(chi2),
            'p_value': float(chi2_pvalue),
            'dof': int(dof),
            'significant': bool(chi2_pvalue < 0.05)
        },
        'conclusion': f'截断样本的重复率显著更高（{truncated_repetition_rate:.2%} vs {non_truncated_repetition_rate:.2%}）' if chi2_pvalue < 0.05 else '截断与重复生成模式无显著关系'
    }


def main():
    """主函数"""
    print(f"正在验证猜想: {INPUT_FILE}")

    # 读取数据
    with open(INPUT_FILE, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # 执行所有猜想检验
    results = {
        'hypothesis_1_response_length': test_hypothesis_1_response_length(data),
        'hypothesis_2_dag_consistency': test_hypothesis_2_dag_consistency(data),
        'hypothesis_3_format_error_question_type': test_hypothesis_3_format_error_question_type(data),
        'hypothesis_4_error_type_impact': test_hypothesis_4_error_type_impact(data),
        'hypothesis_5_repetition_pattern': test_hypothesis_5_repetition_pattern(data)
    }

    # 保存结果
    with open(HYPOTHESIS_TEST_FILE, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\n猜想检验结果已保存到: {HYPOTHESIS_TEST_FILE}")

    # 打印结果摘要
    print("\n" + "=" * 60)
    print("猜想检验结果摘要")
    print("=" * 60)

    for hypothesis_name, result in results.items():
        print(f"\n【{result['hypothesis']}】")
        print(f"结论: {result['conclusion']}")
        if 'chi_square_test' in result:
            chi2_test = result['chi_square_test']
            print(f"卡方检验: χ²={chi2_test['chi2']:.4f}, p={chi2_test['p_value']:.4f}, 显著性={chi2_test['significant']}")
        if 't_test' in result:
            t_test = result['t_test']
            print(f"t检验: t={t_test['t_statistic']:.4f}, p={t_test['p_value']:.4f}, 显著性={t_test['significant']}")


if __name__ == "__main__":
    main()