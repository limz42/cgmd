#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
分析模型在TabMWP测试集上的错误原因
统计各类错误的分布情况
"""

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

# 配置参数
RESULTS_FILE = "/workspace/eval/code/eval/results/TabMWP_test/google/gemma-7b-it/eval_lora_template/final/results.json"
OUTPUT_DIR = Path(RESULTS_FILE).parent
ERROR_STATS_FILE = OUTPUT_DIR / "error_statistics.json"
ERROR_DETAILS_FILE = OUTPUT_DIR / "error_details.json"
BATCH_SIZE = 100  # 每处理100个样本输出一次进度


def extract_final_answer(response):
    """
    从模型回复中提取最终答案
    """
    # 尝试多种格式提取最终答案
    patterns = [
        r"Final Answer:\s*(.+?)(?:\n|$)",
        r"Final Answer:\s*(.+)",
        r"final answer:\s*(.+?)(?:\n|$)",
        r"答案[是为][:：]?\s*(.+?)(?:\n|$)",
    ]

    for pattern in patterns:
        match = re.search(pattern, response, re.IGNORECASE | re.DOTALL)
        if match:
            answer = match.group(1).strip()
            # 清理答案中的多余内容
            answer = re.sub(r'[`\n].*', '', answer).strip()
            return answer

    return None


def normalize_answer(answer):
    """
    标准化答案格式以便比较
    """
    if answer is None:
        return None

    # 移除多余空格
    answer = answer.strip()

    # 移除引号
    answer = answer.strip('"\'')

    # 移除货币符号和逗号（用于数字比较）
    answer_clean = re.sub(r'[$,]', '', answer)

    # 尝试转换为数字
    try:
        # 尝试整数
        return str(int(float(answer_clean)))
    except:
        try:
            # 尝试浮点数
            num = float(answer_clean)
            # 如果是整数，返回整数格式
            if num == int(num):
                return str(int(num))
            return str(num)
        except:
            pass

    # 标准化选项字母（A, B, C, D等）
    if len(answer) == 1 and answer.isalpha():
        return answer.upper()

    return answer


def classify_error_type(predicted, gold, response, prompt):
    """
    分类错误类型

    返回错误类型和详细说明
    """
    errors = []

    # 1. 格式错误：无法提取答案
    if predicted is None or predicted == "":
        errors.append(("format_error", "无法从回复中提取有效答案"))
        return errors

    # 2. 格式错误：答案包含额外字符
    if len(predicted) > 20:
        errors.append(("format_error", f"答案过长或包含额外内容: {predicted[:50]}..."))

    # 3. 计算错误：答案格式正确但数值错误
    pred_normalized = normalize_answer(predicted)
    gold_normalized = normalize_answer(gold)

    # 检查是否是数字类型的问题
    is_numeric_gold = bool(re.search(r'\d', gold))

    if is_numeric_gold:
        # 检查是否是选项题（A, B, C, D）
        if gold in ['A', 'B', 'C', 'D', 'a', 'b', 'c', 'd']:
            if predicted.upper() not in ['A', 'B', 'C', 'D']:
                errors.append(("answer_type_mismatch", f"应该是选项，但预测为: {predicted}"))
            else:
                errors.append(("wrong_option", f"选项选择错误，正确答案: {gold}，预测: {predicted}"))
        else:
            # 数值问题
            if pred_normalized and gold_normalized:
                try:
                    pred_num = float(pred_normalized)
                    gold_num = float(gold_normalized)

                    # 计算相对误差
                    if gold_num != 0:
                        relative_error = abs(pred_num - gold_num) / abs(gold_num)
                        if relative_error < 0.01:
                            errors.append(("minor_calculation_error", f"轻微计算误差，正确: {gold}，预测: {predicted}"))
                        elif relative_error < 0.1:
                            errors.append(("calculation_error", f"计算错误，正确: {gold}，预测: {predicted}"))
                        else:
                            errors.append(("major_calculation_error", f"严重计算错误，正确: {gold}，预测: {predicted}"))
                    else:
                        errors.append(("calculation_error", f"计算错误，正确: {gold}，预测: {predicted}"))
                except:
                    errors.append(("format_mismatch", f"格式不匹配，正确: {gold}，预测: {predicted}"))
            else:
                errors.append(("format_mismatch", f"格式不匹配，正确: {gold}，预测: {predicted}"))
    else:
        # 非数值问题
        if pred_normalized != gold_normalized:
            errors.append(("semantic_error", f"语义理解错误，正确: {gold}，预测: {predicted}"))

    # 4. 检查回复中的推理过程
    if "DAG" not in response and "Reasoning" not in response:
        errors.append(("missing_reasoning", "缺少推理过程"))

    # 5. 检查是否有自相矛盾的推理
    if "Final Answer:" in response:
        final_answers = re.findall(r"Final Answer:\s*(.+?)(?:\n|$)", response, re.IGNORECASE)
        if len(final_answers) > 1:
            errors.append(("multiple_answers", f"回复中包含多个最终答案"))

    if not errors:
        errors.append(("unknown_error", f"未知错误类型，正确: {gold}，预测: {predicted}"))

    return errors


def analyze_errors(results_file):
    """
    分析错误样本并统计错误类型
    """
    print(f"正在读取结果文件: {results_file}")

    with open(results_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # JSON文件是一个数组，第一个元素包含统计信息
    if isinstance(data, list):
        data = data[0]

    total_samples = data['total_samples']
    correct_count = data['correct']
    accuracy = data['accuracy']
    results = data['results']

    print(f"\n=== 总体统计 ===")
    print(f"总样本数: {total_samples}")
    print(f"正确数: {correct_count}")
    print(f"错误数: {total_samples - correct_count}")
    print(f"准确率: {accuracy:.4f} ({accuracy*100:.2f}%)")

    # 统计错误类型
    error_type_counter = Counter()
    error_details = defaultdict(list)

    # 处理每个样本
    for idx, result in enumerate(results):
        if idx % BATCH_SIZE == 0:
            print(f"处理进度: {idx}/{len(results)} ({idx/len(results)*100:.1f}%)")

        if not result['is_correct']:
            predicted = result.get('predicted', '')
            gold = result.get('gold', '')
            response = result.get('response', '')
            prompt = result.get('prompt', '')

            # 分类错误
            errors = classify_error_type(predicted, gold, response, prompt)

            for error_type, error_desc in errors:
                error_type_counter[error_type] += 1
                error_details[error_type].append({
                    'sample_index': result.get('sample_index', idx),
                    'predicted': predicted,
                    'gold': gold,
                    'error_desc': error_desc
                })

    print(f"\n=== 错误类型统计 ===")
    for error_type, count in error_type_counter.most_common():
        percentage = count / (total_samples - correct_count) * 100
        print(f"{error_type}: {count} ({percentage:.2f}%)")

    # 保存统计结果
    statistics = {
        'total_samples': total_samples,
        'correct_count': correct_count,
        'error_count': total_samples - correct_count,
        'accuracy': accuracy,
        'error_types': dict(error_type_counter),
        'error_percentages': {
            error_type: count / (total_samples - correct_count) * 100
            for error_type, count in error_type_counter.items()
        }
    }

    with open(ERROR_STATS_FILE, 'w', encoding='utf-8') as f:
        json.dump(statistics, f, indent=2, ensure_ascii=False)
    print(f"\n错误统计已保存到: {ERROR_STATS_FILE}")

    # 保存详细错误信息（每个错误类型保存前10个样本）
    detailed_errors = {}
    for error_type, details in error_details.items():
        detailed_errors[error_type] = {
            'count': len(details),
            'examples': details[:10]  # 只保存前10个示例
        }

    with open(ERROR_DETAILS_FILE, 'w', encoding='utf-8') as f:
        json.dump(detailed_errors, f, indent=2, ensure_ascii=False)
    print(f"详细错误信息已保存到: {ERROR_DETAILS_FILE}")

    return statistics, error_details


if __name__ == "__main__":
    statistics, error_details = analyze_errors(RESULTS_FILE)

    print("\n=== 分析完成 ===")