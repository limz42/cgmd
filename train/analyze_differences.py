#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
分析训练样本和测试结果的差异
"""

import json
from pathlib import Path
from collections import defaultdict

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

def compare_dags(dag1, dag2):
    """比较两个DAG的差异"""
    lines1 = set([line.strip() for line in dag1.split('\n') if line.strip() and not line.startswith('#')])
    lines2 = set([line.strip() for line in dag2.split('\n') if line.strip() and not line.startswith('#')])
    
    common = lines1 & lines2
    only_in_1 = lines1 - lines2
    only_in_2 = lines2 - lines1
    
    return common, only_in_1, only_in_2

def analyze_differences():
    """分析训练样本和测试结果的差异"""
    print("=" * 80)
    print("训练样本 vs 测试结果差异分析")
    print("=" * 80)
    
    # 加载数据
    training_data = load_json(TRAINING_FILE)
    test_data = load_json(TEST_FILE)
    
    print(f"\n基本信息:")
    print(f"训练样本数量: {len(training_data)}")
    print(f"测试样本数量: {len(test_data['results'])}")
    print(f"测试准确率: {test_data['accuracy']:.2%}")
    
    # 创建训练样本的question索引
    training_index = {}
    for sample in training_data:
        question = sample['question']
        training_index[question] = sample
    
    # 统计差异
    stats = {
        'total': 0,
        'correct': 0,
        'wrong': 0,
        'dag_differences': 0,
        'reasoning_differences': 0,
        'answer_mismatches': 0
    }
    
    detailed_differences = []
    
    # 比较每个测试样本
    for test_sample in test_data['results']:
        question = test_sample['question']
        stats['total'] += 1
        
        if test_sample['is_correct']:
            stats['correct'] += 1
        else:
            stats['wrong'] += 1
        
        # 查找对应的训练样本
        if question in training_index:
            training_sample = training_index[question]
            
            # 提取DAG和Reasoning
            test_dag, test_reasoning = extract_dag_and_reasoning(test_sample['model_output'])
            train_dag = training_sample['positive']['dag']
            train_reasoning = training_sample['positive']['dag_reasoning']
            
            # 比较DAG
            common_dag, only_train_dag, only_test_dag = compare_dags(train_dag, test_dag)
            
            # 比较答案
            train_answer = training_sample['positive']['dag_answer']
            test_answer = test_sample['predicted_answer']
            
            if only_train_dag or only_test_dag:
                stats['dag_differences'] += 1
                
                difference_info = {
                    'question': question[:100] + "..." if len(question) > 100 else question,
                    'gold_answer': test_sample['gold_answer'],
                    'train_answer': train_answer,
                    'test_answer': test_answer,
                    'is_correct': test_sample['is_correct'],
                    'dag_in_training_not_in_test': list(only_train_dag)[:3],  # 只取前3个
                    'dag_in_test_not_in_training': list(only_test_dag)[:3],
                    'reasoning_length_train': len(train_reasoning),
                    'reasoning_length_test': len(test_reasoning)
                }
                detailed_differences.append(difference_info)
            
            if train_answer != test_answer:
                stats['answer_mismatches'] += 1
    
    # 输出统计结果
    print(f"\n统计结果:")
    print(f"正确数量: {stats['correct']} ({stats['correct']/stats['total']:.2%})")
    print(f"错误数量: {stats['wrong']} ({stats['wrong']/stats['total']:.2%})")
    print(f"DAG差异样本数: {stats['dag_differences']}")
    print(f"答案不匹配样本数: {stats['answer_mismatches']}")
    
    # 输出详细差异示例
    print(f"\n" + "=" * 80)
    print("详细差异示例 (前5个):")
    print("=" * 80)
    
    for i, diff in enumerate(detailed_differences[:5], 1):
        print(f"\n示例 {i}:")
        print(f"问题: {diff['question']}")
        print(f"正确答案: {diff['gold_answer']}, 训练答案: {diff['train_answer']}, 测试答案: {diff['test_answer']}")
        print(f"是否正确: {diff['is_correct']}")
        print(f"\n训练中有但测试中没有的DAG边 (前3个):")
        for edge in diff['dag_in_training_not_in_test']:
            print(f"  - {edge}")
        print(f"\n测试中有但训练中没有的DAG边 (前3个):")
        for edge in diff['dag_in_test_not_in_training']:
            print(f"  - {edge}")
        print(f"\nReasoning长度 - 训练: {diff['reasoning_length_train']}, 测试: {diff['reasoning_length_test']}")
        print("-" * 80)
    
    # 分析错误样本的特点
    print(f"\n" + "=" * 80)
    print("错误样本分析:")
    print("=" * 80)
    
    wrong_samples = [diff for diff in detailed_differences if not diff['is_correct']]
    print(f"错误样本中DAG有差异的数量: {len(wrong_samples)}")
    
    if wrong_samples:
        print(f"\n错误样本示例 (前3个):")
        for i, diff in enumerate(wrong_samples[:3], 1):
            print(f"\n{i}. {diff['question']}")
            print(f"   正确答案: {diff['gold_answer']}, 预测答案: {diff['test_answer']}")
            print(f"   DAG差异边数: 训练独有{len(diff['dag_in_training_not_in_test'])}个, 测试独有{len(diff['dag_in_test_not_in_training'])}个")

if __name__ == "__main__":
    analyze_differences()
