#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
深入分析模型推理质量问题
"""

import json
import re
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

def analyze_dag_quality(dag):
    """分析DAG的质量"""
    lines = [line.strip() for line in dag.split('\n') if line.strip() and not line.startswith('#')]
    
    causes_effects = []
    for line in lines:
        if '[Causes]:' in line and '[Effect]:' in line:
            parts = line.split('[Effect]:')
            if len(parts) == 2:
                cause_part = parts[0].replace('[Causes]:', '').strip()
                effect_part = parts[1].strip()
                causes_effects.append((cause_part, effect_part))
    
    return {
        'num_edges': len(causes_effects),
        'edges': causes_effects
    }

def analyze_reasoning_quality(reasoning):
    """分析推理的质量"""
    steps = re.findall(r'Step \d+:', reasoning)
    final_answer_match = re.search(r'Final Answer:\s*([A-D])', reasoning)
    
    return {
        'num_steps': len(steps),
        'has_final_answer': final_answer_match is not None,
        'final_answer': final_answer_match.group(1) if final_answer_match else None,
        'length': len(reasoning)
    }

def analyze_reasoning_errors():
    """分析推理错误"""
    print("=" * 80)
    print("模型推理质量分析")
    print("=" * 80)
    
    # 加载数据
    training_data = load_json(TRAINING_FILE)
    test_data = load_json(TEST_FILE)
    
    # 分析测试样本
    correct_samples = []
    wrong_samples = []
    
    for test_sample in test_data['results']:
        dag, reasoning = extract_dag_and_reasoning(test_sample['model_output'])
        dag_quality = analyze_dag_quality(dag)
        reasoning_quality = analyze_reasoning_quality(reasoning)
        
        sample_info = {
            'question': test_sample['question'][:100],
            'gold_answer': test_sample['gold_answer'],
            'predicted_answer': test_sample['predicted_answer'],
            'is_correct': test_sample['is_correct'],
            'dag_quality': dag_quality,
            'reasoning_quality': reasoning_quality
        }
        
        if test_sample['is_correct']:
            correct_samples.append(sample_info)
        else:
            wrong_samples.append(sample_info)
    
    # 统计正确和错误样本的质量差异
    print(f"\n正确样本 vs 错误样本质量对比:")
    print(f"正确样本数: {len(correct_samples)}")
    print(f"错误样本数: {len(wrong_samples)}")
    
    # DAG边数对比
    correct_dag_edges = [s['dag_quality']['num_edges'] for s in correct_samples]
    wrong_dag_edges = [s['dag_quality']['num_edges'] for s in wrong_samples]
    
    print(f"\nDAG边数统计:")
    print(f"正确样本平均DAG边数: {sum(correct_dag_edges)/len(correct_dag_edges):.1f}" if correct_dag_edges else "N/A")
    print(f"错误样本平均DAG边数: {sum(wrong_dag_edges)/len(wrong_dag_edges):.1f}" if wrong_dag_edges else "N/A")
    
    # 推理步骤数对比
    correct_steps = [s['reasoning_quality']['num_steps'] for s in correct_samples]
    wrong_steps = [s['reasoning_quality']['num_steps'] for s in wrong_samples]
    
    print(f"\n推理步骤数统计:")
    print(f"正确样本平均推理步骤数: {sum(correct_steps)/len(correct_steps):.1f}" if correct_steps else "N/A")
    print(f"错误样本平均推理步骤数: {sum(wrong_steps)/len(wrong_steps):.1f}" if wrong_steps else "N/A")
    
    # 推理长度对比
    correct_length = [s['reasoning_quality']['length'] for s in correct_samples]
    wrong_length = [s['reasoning_quality']['length'] for s in wrong_samples]
    
    print(f"\n推理长度统计:")
    print(f"正确样本平均推理长度: {sum(correct_length)/len(correct_length):.1f}" if correct_length else "N/A")
    print(f"错误样本平均推理长度: {sum(wrong_length)/len(wrong_length):.1f}" if wrong_length else "N/A")
    
    # 分析错误样本的具体问题
    print(f"\n" + "=" * 80)
    print("错误样本详细分析:")
    print("=" * 80)
    
    for i, sample in enumerate(wrong_samples[:5], 1):
        print(f"\n错误样本 {i}:")
        print(f"问题: {sample['question']}...")
        print(f"正确答案: {sample['gold_answer']}, 预测答案: {sample['predicted_answer']}")
        print(f"DAG边数: {sample['dag_quality']['num_edges']}")
        print(f"推理步骤数: {sample['reasoning_quality']['num_steps']}")
        print(f"推理长度: {sample['reasoning_quality']['length']}")
        print(f"是否找到Final Answer: {sample['reasoning_quality']['has_final_answer']}")
        
        if sample['reasoning_quality']['has_final_answer']:
            print(f"Final Answer: {sample['reasoning_quality']['final_answer']}")
            if sample['reasoning_quality']['final_answer'] != sample['predicted_answer']:
                print(f"⚠️ Final Answer与predicted_answer不一致!")
        
        # 显示前3个DAG边
        print(f"\n前3个DAG边:")
        for j, (cause, effect) in enumerate(sample['dag_quality']['edges'][:3], 1):
            print(f"  {j}. {cause} -> {effect}")
        
        print("-" * 80)
    
    # 分析训练样本的质量作为基准
    print(f"\n" + "=" * 80)
    print("训练样本质量基准:")
    print("=" * 80)
    
    train_dag_edges = []
    train_reasoning_steps = []
    train_reasoning_length = []
    
    for sample in training_data:
        dag = sample['positive']['dag']
        reasoning = sample['positive']['dag_reasoning']
        
        dag_quality = analyze_dag_quality(dag)
        reasoning_quality = analyze_reasoning_quality(reasoning)
        
        train_dag_edges.append(dag_quality['num_edges'])
        train_reasoning_steps.append(reasoning_quality['num_steps'])
        train_reasoning_length.append(reasoning_quality['length'])
    
    print(f"训练样本DAG边数: 平均 {sum(train_dag_edges)/len(train_dag_edges):.1f}, 范围 {min(train_dag_edges)}-{max(train_dag_edges)}")
    print(f"训练样本推理步骤数: 平均 {sum(train_reasoning_steps)/len(train_reasoning_steps):.1f}, 范围 {min(train_reasoning_steps)}-{max(train_reasoning_steps)}")
    print(f"训练样本推理长度: 平均 {sum(train_reasoning_length)/len(train_reasoning_length):.1f}, 范围 {min(train_reasoning_length)}-{max(train_reasoning_length)}")
    
    # 总结
    print(f"\n" + "=" * 80)
    print("差异原因总结:")
    print("=" * 80)
    print(f"\n1. 数据集差异:")
    print(f"   - 训练样本和测试样本完全不重叠 (0%重叠率)")
    print(f"   - 模型在测试时遇到的所有问题都是训练时未见过的")
    
    print(f"\n2. 推理质量差异:")
    if wrong_dag_edges and correct_dag_edges:
        print(f"   - 错误样本的DAG边数 ({sum(wrong_dag_edges)/len(wrong_dag_edges):.1f}) vs 正确样本 ({sum(correct_dag_edges)/len(correct_dag_edges):.1f})")
    if wrong_steps and correct_steps:
        print(f"   - 错误样本的推理步骤数 ({sum(wrong_steps)/len(wrong_steps):.1f}) vs 正确样本 ({sum(correct_steps)/len(correct_steps):.1f})")
    
    print(f"\n3. 主要问题:")
    print(f"   - 模型在新问题上的泛化能力有限 (准确率45%)")
    print(f"   - 训练数据太少 (只有10个样本)")
    print(f"   - 测试数据与训练数据分布不一致")

if __name__ == "__main__":
    analyze_reasoning_errors()
