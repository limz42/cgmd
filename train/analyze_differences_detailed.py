#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
深入分析训练样本和测试样本的差异
"""

import json
from pathlib import Path

# 配置文件路径
TRAINING_FILE = "/workspace/legacy/data/output/ARC/preview.json"
TEST_FILE = "/workspace/legacy/logs/debug/gemma-7b-it/ARC/multi_task/downstream_test/test_step_537.json"

def load_json(file_path):
    """加载JSON文件"""
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def extract_dag_and_reasoning(model_output):
    """从模型输出中提取DAG和Reasoning部分"""
    dag = ""
    reasoning = ""
    
    if "# DAG" in model_output:
        dag_start = model_output.find("# DAG")
        if "# Reasoning" in model_output:
            dag_end = model_output.find("# Reasoning")
            dag = model_output[dag_start:dag_end].strip()
        else:
            dag = model_output[dag_start:].strip()
    
    if "# Reasoning" in model_output:
        reasoning_start = model_output.find("# Reasoning")
        reasoning = model_output[reasoning_start:].strip()
    
    return dag, reasoning

def analyze_question_overlap():
    """分析训练样本和测试样本的问题重叠情况"""
    print("=" * 80)
    print("训练样本和测试样本问题重叠分析")
    print("=" * 80)
    
    # 加载数据
    training_data = load_json(TRAINING_FILE)
    test_data = load_json(TEST_FILE)
    
    # 创建训练样本的question集合
    training_questions = set()
    training_index = {}
    for sample in training_data:
        question = sample['question']
        training_questions.add(question)
        training_index[question] = sample
    
    # 创建测试样本的question集合
    test_questions = set()
    test_index = {}
    for sample in test_data['results']:
        question = sample['question']
        test_questions.add(question)
        test_index[question] = sample
    
    # 分析重叠
    overlap_questions = training_questions & test_questions
    only_in_training = training_questions - test_questions
    only_in_test = test_questions - training_questions
    
    print(f"\n问题集合统计:")
    print(f"训练样本问题数: {len(training_questions)}")
    print(f"测试样本问题数: {len(test_questions)}")
    print(f"重叠问题数: {len(overlap_questions)}")
    print(f"仅在训练中的问题数: {len(only_in_training)}")
    print(f"仅在测试中的问题数: {len(only_in_test)}")
    
    # 分析重叠问题的表现
    print(f"\n" + "=" * 80)
    print("重叠问题的表现分析:")
    print("=" * 80)
    
    overlap_correct = 0
    overlap_wrong = 0
    
    for question in overlap_questions:
        test_sample = test_index[question]
        if test_sample['is_correct']:
            overlap_correct += 1
        else:
            overlap_wrong += 1
    
    if len(overlap_questions) > 0:
        print(f"重叠问题正确数: {overlap_correct}/{len(overlap_questions)} ({overlap_correct/len(overlap_questions)*100:.1f}%)")
        print(f"重叠问题错误数: {overlap_wrong}/{len(overlap_questions)} ({overlap_wrong/len(overlap_questions)*100:.1f}%)")
    else:
        print(f"重叠问题正确数: 0/0 (N/A)")
        print(f"重叠问题错误数: 0/0 (N/A)")
    
    # 分析仅在测试中的问题的表现
    print(f"\n" + "=" * 80)
    print("仅在测试中的问题表现分析:")
    print("=" * 80)
    
    only_test_correct = 0
    only_test_wrong = 0
    
    for question in only_in_test:
        test_sample = test_index[question]
        if test_sample['is_correct']:
            only_test_correct += 1
        else:
            only_test_wrong += 1
    
    if len(only_in_test) > 0:
        print(f"仅在测试中的问题正确数: {only_test_correct}/{len(only_in_test)} ({only_test_correct/len(only_in_test)*100:.1f}%)")
        print(f"仅在测试中的问题错误数: {only_test_wrong}/{len(only_in_test)} ({only_test_wrong/len(only_in_test)*100:.1f}%)")
    else:
        print(f"仅在测试中的问题正确数: 0/0 (N/A)")
        print(f"仅在测试中的问题错误数: 0/0 (N/A)")
    
    # 详细分析重叠问题中的错误样本
    print(f"\n" + "=" * 80)
    print("重叠问题中的错误样本详细分析:")
    print("=" * 80)
    
    error_count = 0
    for question in overlap_questions:
        test_sample = test_index[question]
        if not test_sample['is_correct']:
            error_count += 1
            training_sample = training_index[question]
            
            print(f"\n错误样本 {error_count}:")
            print(f"问题: {question[:150]}...")
            print(f"正确答案: {test_sample['gold_answer']}")
            print(f"预测答案: {test_sample['predicted_answer']}")
            
            # 提取DAG和Reasoning
            test_dag, test_reasoning = extract_dag_and_reasoning(test_sample['model_output'])
            train_dag = training_sample['positive']['dag']
            train_reasoning = training_sample['positive']['dag_reasoning']
            
            print(f"\n训练样本DAG (前200字符):")
            print(train_dag[:200] + "...")
            print(f"\n测试样本DAG (前200字符):")
            print(test_dag[:200] + "...")
            
            # 比较DAG是否相同
            if train_dag.strip() == test_dag.strip():
                print(f"\n✓ DAG完全相同")
            else:
                print(f"\n✗ DAG有差异")
                print(f"训练DAG长度: {len(train_dag)}, 测试DAG长度: {len(test_dag)}")
            
            # 比较Reasoning长度
            print(f"\nReasoning长度 - 训练: {len(train_reasoning)}, 测试: {len(test_reasoning)}")
            
            if error_count >= 3:  # 只显示前3个错误样本
                break
    
    # 分析仅在测试中的错误样本
    print(f"\n" + "=" * 80)
    print("仅在测试中的错误样本示例:")
    print("=" * 80)
    
    error_count = 0
    for question in only_in_test:
        test_sample = test_index[question]
        if not test_sample['is_correct']:
            error_count += 1
            
            print(f"\n错误样本 {error_count}:")
            print(f"问题: {question[:150]}...")
            print(f"正确答案: {test_sample['gold_answer']}")
            print(f"预测答案: {test_sample['predicted_answer']}")
            
            # 提取DAG和Reasoning
            test_dag, test_reasoning = extract_dag_and_reasoning(test_sample['model_output'])
            
            print(f"\n测试样本DAG (前200字符):")
            print(test_dag[:200] + "...")
            print(f"\n测试样本Reasoning (前300字符):")
            print(test_reasoning[:300] + "...")
            
            if error_count >= 3:  # 只显示前3个错误样本
                break
    
    # 总结差异原因
    print(f"\n" + "=" * 80)
    print("差异原因总结:")
    print("=" * 80)
    print(f"\n1. 数据集差异:")
    print(f"   - 训练样本只包含 {len(training_questions)} 个问题")
    print(f"   - 测试样本包含 {len(test_questions)} 个问题")
    print(f"   - 只有 {len(overlap_questions)} 个问题重叠 ({len(overlap_questions)/len(test_questions)*100:.1f}%)")
    
    print(f"\n2. 性能差异:")
    if len(overlap_questions) > 0:
        print(f"   - 重叠问题准确率: {overlap_correct/len(overlap_questions)*100:.1f}%")
    else:
        print(f"   - 重叠问题准确率: N/A (无重叠问题)")
    if len(only_in_test) > 0:
        print(f"   - 新问题准确率: {only_test_correct/len(only_in_test)*100:.1f}%")
    else:
        print(f"   - 新问题准确率: N/A (无新问题)")
    
    print(f"\n3. 主要差异原因:")
    if len(overlap_questions) < len(test_questions):
        print(f"   - 测试集包含大量训练时未见过的题目 ({len(only_in_test)}个)")
        print(f"   - 模型在新题目上的泛化能力有限")
    
    if overlap_wrong > 0:
        print(f"   - 即使在训练过的题目上,模型仍有错误 ({overlap_wrong}个)")
        print(f"   - 可能原因: 模型未完全学习训练样本,或推理过程存在问题")

if __name__ == "__main__":
    analyze_question_overlap()
