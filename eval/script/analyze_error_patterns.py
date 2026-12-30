#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
分析错误样本的原因模式并统计验证猜想

该脚本分析模型输出错误样本的多种错误原因，包括：
1. 格式解析错误（predicted字段非选项字母）
2. 日期计算错误（tomorrow/today关系理解错误）
3. 概念理解错误（Christmas Eve、回文日期等）
4. DAG与Reasoning不一致
5. 输出截断（缺少Final Answer）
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

# 输出目录
OUTPUT_DIR = Path(INPUT_FILE).parent
ERROR_ANALYSIS_FILE = OUTPUT_DIR / "error_analysis_stats.json"
ERROR_SAMPLES_FILE = OUTPUT_DIR / "error_samples_detail.json"


# ==================== 函数定义 ====================

def extract_final_answer(response: str) -> str:
    """
    从response中提取Final Answer

    Args:
        response: 模型的完整回复

    Returns:
        提取的答案（选项字母），如果未找到返回空字符串
    """
    # 匹配 Final Answer: X 格式
    match = re.search(r'Final Answer:\s*([A-F])', response, re.IGNORECASE)
    if match:
        return match.group(1).upper()
    return ""


def check_format_parse_error(predicted: str) -> bool:
    """
    检查是否存在格式解析错误

    Args:
        predicted: 预测的答案字段

    Returns:
        True如果predicted不是单个选项字母
    """
    # 正常情况下predicted应该是单个字母A-F
    if predicted and len(predicted) == 1 and predicted.upper() in ['A', 'B', 'C', 'D', 'E', 'F']:
        return False
    return True


def check_output_truncated(response: str) -> bool:
    """
    检查输出是否被截断（缺少Final Answer）

    Args:
        response: 模型的完整回复

    Returns:
        True如果缺少Final Answer
    """
    final_answer = extract_final_answer(response)
    return not final_answer


def extract_dag_section(response: str) -> str:
    """
    从模型回复中提取DAG部分

    Args:
        response: 模型的完整回复

    Returns:
        DAG部分的文本
    """
    dag_match = re.search(r'# DAG\s*(.*?)(?=# Reasoning|$)', response, re.DOTALL | re.IGNORECASE)
    if dag_match:
        return dag_match.group(1).strip()
    return ""


def extract_reasoning_section(response: str) -> str:
    """
    从模型回复中提取Reasoning部分

    Args:
        response: 模型的完整回复

    Returns:
        Reasoning部分的文本
    """
    reasoning_match = re.search(r'# Reasoning\s*(.*?)$', response, re.DOTALL | re.IGNORECASE)
    if reasoning_match:
        return reasoning_match.group(1).strip()
    return ""


def extract_dates_from_text(text: str) -> list:
    """
    从文本中提取日期

    Args:
        text: 包含日期的文本

    Returns:
        日期列表（格式：MM/DD/YYYY）
    """
    # 匹配 MM/DD/YYYY 格式
    dates = re.findall(r'\d{1,2}/\d{1,2}/\d{4}', text)
    return dates


def check_dag_reasoning_consistency(response: str) -> dict:
    """
    检查DAG和Reasoning部分的一致性

    Args:
        response: 模型的完整回复

    Returns:
        包含一致性检查结果的字典
    """
    dag_text = extract_dag_section(response)
    reasoning_text = extract_reasoning_section(response)

    dag_dates = extract_dates_from_text(dag_text)
    reasoning_dates = extract_dates_from_text(reasoning_text)

    # 检查日期是否一致
    dates_consistent = True
    if dag_dates and reasoning_dates:
        # 检查关键日期是否匹配
        dag_key_dates = set(dag_dates[:3])  # 取前3个日期作为关键日期
        reasoning_key_dates = set(reasoning_dates[:3])
        if dag_key_dates != reasoning_key_dates:
            dates_consistent = False

    return {
        'has_dag': bool(dag_text),
        'has_reasoning': bool(reasoning_text),
        'dag_dates': dag_dates,
        'reasoning_dates': reasoning_dates,
        'dates_consistent': dates_consistent
    }


def check_date_calculation_error(prompt: str, response: str) -> dict:
    """
    检查日期计算错误（特别是tomorrow/today关系）

    Args:
        prompt: 问题文本
        response: 模型的回复

    Returns:
        包含日期计算检查结果的字典
    """
    result = {
        'has_tomorrow_reference': False,
        'tomorrow_today_confusion': False,
        'details': ''
    }

    # 检查是否涉及tomorrow
    if 'tomorrow' in prompt.lower():
        result['has_tomorrow_reference'] = True

        # 提取prompt中的tomorrow日期
        tomorrow_match = re.search(r'tomorrow.*?(\d{1,2}/\d{1,2}/\d{4})', prompt, re.IGNORECASE)
        if tomorrow_match:
            tomorrow_date = tomorrow_match.group(1)

            # 检查response中对today的理解
            # 如果模型认为today就是tomorrow的日期，则存在错误
            today_pattern = re.search(r'today is\s*(\d{1,2}/\d{1,2}/\d{4})', response, re.IGNORECASE)
            if today_pattern:
                today_date = today_pattern.group(1)
                if today_date == tomorrow_date:
                    result['tomorrow_today_confusion'] = True
                    result['details'] = f"Model thinks today is {today_date} when tomorrow is {tomorrow_date}"

    return result


def check_concept_understanding_error(prompt: str, response: str) -> dict:
    """
    检查概念理解错误（Christmas Eve、回文日期等）

    Args:
        prompt: 问题文本
        response: 模型的回复

    Returns:
        包含概念理解检查结果的字典
    """
    result = {
        'has_christmas_eve': False,
        'christmas_eve_error': False,
        'has_palindrome': False,
        'palindrome_error': False,
        'details': ''
    }

    # 检查Christmas Eve理解
    if 'christmas eve' in prompt.lower():
        result['has_christmas_eve'] = True

        # Christmas Eve应该是12月24日
        # 检查模型是否错误理解为12月23日或其他日期
        eve_dates = re.findall(r'christmas eve.*?(\d{1,2}/\d{1,2}/\d{4})', response, re.IGNORECASE)
        eve_text_dates = re.findall(r'(?:eve|december)\s*(?:is|is on)\s*(?:december\s*)?(\d{1,2})', response, re.IGNORECASE)

        # 检查DAG和Reasoning中的Christmas Eve日期是否一致且正确
        dag_text = extract_dag_section(response)
        reasoning_text = extract_reasoning_section(response)

        # 如果DAG说12/24但Reasoning说12/23，则存在错误
        if '12/24' in dag_text and '12/23' in reasoning_text:
            result['christmas_eve_error'] = True
            result['details'] = 'DAG says 12/24 but Reasoning says 12/23'

    # 检查回文日期理解
    if 'palindrome' in prompt.lower():
        result['has_palindrome'] = True

        # 2020年的回文日期应该是02/02/2020
        # 检查模型是否错误理解为其他日期
        palindrome_dates = re.findall(r'(?:palindrome|date is|today is)\s*(\d{1,2}/\d{1,2}/\d{4})', response, re.IGNORECASE)

        # 检查是否错误认为01/01/2020是回文日期
        if '01/01/2020' in response or '01/01' in response and '2020' in response:
            # 验证是否真的认为这是回文日期
            if 'palindrome' in response.lower() and '01/01' in response:
                result['palindrome_error'] = True
                result['details'] = 'Model thinks 01/01/2020 is palindrome date'

    return result


def analyze_error_sample(sample: dict) -> dict:
    """
    分析单个错误样本的所有可能错误原因

    Args:
        sample: 样本数据

    Returns:
        包含所有错误原因分析结果的字典
    """
    prompt = sample['prompt']
    response = sample['response']
    predicted = sample['predicted']
    gold = sample['gold']

    errors = {
        'sample_index': sample['sample_index'],
        'gold': gold,
        'predicted': predicted,
        'error_types': [],
        'details': {}
    }

    # 1. 检查格式解析错误
    format_error = check_format_parse_error(predicted)
    if format_error:
        errors['error_types'].append('format_parse_error')
        errors['details']['format_parse_error'] = {
            'predicted_value': predicted,
            'predicted_length': len(predicted)
        }

    # 2. 检查输出截断
    truncated = check_output_truncated(response)
    if truncated:
        errors['error_types'].append('output_truncated')
        errors['details']['output_truncated'] = {
            'has_final_answer': False
        }

    # 3. 检查DAG与Reasoning不一致
    consistency = check_dag_reasoning_consistency(response)
    if not consistency['dates_consistent'] and consistency['has_dag'] and consistency['has_reasoning']:
        errors['error_types'].append('dag_reasoning_inconsistent')
        errors['details']['dag_reasoning_inconsistent'] = {
            'dag_dates': consistency['dag_dates'],
            'reasoning_dates': consistency['reasoning_dates']
        }

    # 4. 检查日期计算错误
    date_calc = check_date_calculation_error(prompt, response)
    if date_calc['tomorrow_today_confusion']:
        errors['error_types'].append('date_calculation_error')
        errors['details']['date_calculation_error'] = date_calc['details']

    # 5. 检查概念理解错误
    concept = check_concept_understanding_error(prompt, response)
    if concept['christmas_eve_error']:
        errors['error_types'].append('christmas_eve_error')
        errors['details']['christmas_eve_error'] = concept['details']
    if concept['palindrome_error']:
        errors['error_types'].append('palindrome_error')
        errors['details']['palindrome_error'] = concept['details']

    # 6. 如果没有识别到特定错误类型，标记为其他错误
    if not errors['error_types']:
        errors['error_types'].append('other_error')

    return errors


def calculate_error_type_correlation(error_data: list) -> dict:
    """
    计算不同错误类型与答案错误之间的相关性

    Args:
        error_data: 所有错误样本的分析数据

    Returns:
        包含相关性统计的字典
    """
    # 统计每种错误类型的数量
    error_type_counts = Counter()
    for sample in error_data:
        for error_type in sample['error_types']:
            error_type_counts[error_type] += 1

    return {
        'error_type_counts': dict(error_type_counts),
        'total_error_samples': len(error_data),
        'error_type_percentages': {
            k: v / len(error_data) * 100 for k, v in error_type_counts.items()
        }
    }


def main():
    """主函数"""
    print(f"正在分析错误样本: {INPUT_FILE}")

    # 读取数据
    with open(INPUT_FILE, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # 提取所有错误样本
    error_samples = []
    all_samples = []

    for batch in data:
        for sample in batch['results']:
            all_samples.append(sample)
            if not sample['is_correct']:
                error_samples.append(sample)

    print(f"\n总样本数: {len(all_samples)}")
    print(f"错误样本数: {len(error_samples)}")

    # 分析每个错误样本
    error_analysis = []
    for sample in error_samples:
        analysis = analyze_error_sample(sample)
        error_analysis.append(analysis)

    # 统计错误类型
    error_stats = calculate_error_type_correlation(error_analysis)

    # 保存详细错误样本分析
    with open(ERROR_SAMPLES_FILE, 'w', encoding='utf-8') as f:
        json.dump(error_analysis, f, ensure_ascii=False, indent=2)

    # 保存统计结果
    with open(ERROR_ANALYSIS_FILE, 'w', encoding='utf-8') as f:
        json.dump(error_stats, f, ensure_ascii=False, indent=2)

    print(f"\n错误样本详情已保存到: {ERROR_SAMPLES_FILE}")
    print(f"错误统计结果已保存到: {ERROR_ANALYSIS_FILE}")

    # 打印统计结果
    print("\n" + "=" * 60)
    print("错误原因分析统计结果")
    print("=" * 60)
    print(f"\n总错误样本数: {error_stats['total_error_samples']}")
    print("\n错误类型分布:")
    for error_type, count in sorted(error_stats['error_type_counts'].items(), key=lambda x: -x[1]):
        percentage = error_stats['error_type_percentages'][error_type]
        print(f"  {error_type}: {count} ({percentage:.2f}%)")

    # 打印每种错误类型的详细示例
    print("\n" + "=" * 60)
    print("各错误类型示例")
    print("=" * 60)

    error_type_examples = defaultdict(list)
    for analysis in error_analysis:
        for error_type in analysis['error_types']:
            if len(error_type_examples[error_type]) < 3:
                error_type_examples[error_type].append(analysis)

    for error_type, examples in error_type_examples.items():
        print(f"\n【{error_type}】示例:")
        for i, example in enumerate(examples, 1):
            print(f"  示例{i}: sample_index={example['sample_index']}, gold={example['gold']}, predicted={example['predicted']}")
            if example['details']:
                for detail_key, detail_value in example['details'].items():
                    if isinstance(detail_value, dict):
                        print(f"    {detail_key}: {detail_value}")
                    else:
                        print(f"    {detail_key}: {detail_value}")


if __name__ == "__main__":
    main()