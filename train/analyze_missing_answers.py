#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
详细分析缺少Final Answer的样本
"""

import json
import re
from pathlib import Path

# 配置文件路径
TEST_FILE = "/workspace/legacy/logs/debug/gemma-7b-it/ARC/multi_task/downstream_test/test_step_537.json"

def load_json(file_path):
    """加载JSON文件"""
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def analyze_missing_final_answer():
    """分析缺少Final Answer的样本"""
    print("=" * 80)
    print("缺少Final Answer样本详细分析")
    print("=" * 80)
    
    test_data = load_json(TEST_FILE)
    
    # 找出缺少Final Answer的样本
    missing_samples = []
    for i, sample in enumerate(test_data['results'], 1):
        if 'Final Answer:' not in sample['model_output']:
            missing_samples.append((i, sample))
    
    print(f"\n发现 {len(missing_samples)} 个缺少Final Answer的样本")
    
    for idx, (sample_num, sample) in enumerate(missing_samples, 1):
        print(f"\n" + "=" * 80)
        print(f"样本 {sample_num} 详细分析")
        print("=" * 80)
        
        print(f"\n问题: {sample['question'][:150]}...")
        print(f"正确答案: {sample['gold_answer']}")
        print(f"预测答案: {sample['predicted_answer']}")
        print(f"是否正确: {sample['is_correct']}")
        
        # 分析模型输出
        model_output = sample['model_output']
        
        print(f"\n模型输出长度: {len(model_output)} 字符")
        
        # 检查DAG部分
        if '# DAG' in model_output:
            dag_start = model_output.find('# DAG')
            dag_end = model_output.find('# Reasoning') if '# Reasoning' in model_output else len(model_output)
            dag_content = model_output[dag_start:dag_end].strip()
            
            print(f"\nDAG部分 (前300字符):")
            print(dag_content[:300])
            
            # 统计DAG边数
            dag_edges = re.findall(r'\[Causes\]:.*?\[Effect\]:.*?(?=\n|$)', dag_content)
            print(f"\nDAG边数: {len(dag_edges)}")
        else:
            print(f"\n⚠️ 缺少DAG部分")
        
        # 检查Reasoning部分
        if '# Reasoning' in model_output:
            reasoning_start = model_output.find('# Reasoning')
            reasoning_content = model_output[reasoning_start:].strip()
            
            print(f"\nReasoning部分 (前500字符):")
            print(reasoning_content[:500])
            
            # 统计推理步骤
            steps = re.findall(r'Step \d+:', reasoning_content)
            print(f"\n推理步骤数: {len(steps)}")
            
            # 检查是否有Final Answer的替代形式
            possible_answers = re.findall(r'(?:answer|correct|choice|option)\s*(?:is|:)\s*([A-D])', reasoning_content, re.IGNORECASE)
            if possible_answers:
                print(f"\n⚠️ 发现可能的答案提示: {possible_answers}")
            
            # 检查推理是否中断
            if reasoning_content.endswith('...') or reasoning_content.endswith('…'):
                print(f"\n⚠️ 推理可能被截断")
            
            # 检查最后几行
            last_lines = reasoning_content.split('\n')[-5:]
            print(f"\n最后5行内容:")
            for line in last_lines:
                if line.strip():
                    print(f"   {line.strip()}")
        else:
            print(f"\n⚠️ 缺少Reasoning部分")
        
        # 分析问题原因
        print(f"\n问题分析:")
        if sample['predicted_answer'] is None:
            print(f"   - predicted_answer为null,说明答案提取失败")
        else:
            print(f"   - predicted_answer = {sample['predicted_answer']},但模型输出中没有Final Answer")
        
        if not sample['is_correct']:
            print(f"   - 答案错误,可能推理过程有问题")
        
        print(f"\n可能的原因:")
        print(f"   1. 模型生成过程中被截断")
        print(f"   2. 模型没有按照预期格式输出Final Answer")
        print(f"   3. 推理过程过于复杂,模型未能得出最终答案")
        print(f"   4. 答案提取逻辑有问题")

def analyze_incorrect_samples():
    """分析错误样本的推理逻辑"""
    print(f"\n" + "=" * 80)
    print("错误样本推理逻辑分析")
    print("=" * 80)
    
    test_data = load_json(TEST_FILE)
    
    # 找出错误样本
    incorrect_samples = [sample for sample in test_data['results'] if not sample['is_correct']]
    
    print(f"\n错误样本数量: {len(incorrect_samples)}/{len(test_data['results'])}")
    
    # 分析前3个错误样本
    for i, sample in enumerate(incorrect_samples[:3], 1):
        print(f"\n" + "-" * 80)
        print(f"错误样本 {i}")
        print("-" * 80)
        
        print(f"\n问题: {sample['question'][:100]}...")
        print(f"正确答案: {sample['gold_answer']}")
        print(f"预测答案: {sample['predicted_answer']}")
        
        # 提取Final Answer
        final_answer_match = re.search(r'Final Answer:\s*([A-D])', sample['model_output'])
        if final_answer_match:
            final_answer = final_answer_match.group(1)
            print(f"Final Answer: {final_answer}")
            
            if final_answer != sample['predicted_answer']:
                print(f"⚠️ Final Answer与predicted_answer不一致!")
        
        # 分析推理过程
        if '# Reasoning' in sample['model_output']:
            reasoning_start = sample['model_output'].find('# Reasoning')
            reasoning_content = sample['model_output'][reasoning_start:].strip()
            
            # 提取推理步骤
            steps = re.findall(r'Step \d+:\s*(.*?)(?=Step \d+:|Final Answer:|$)', reasoning_content, re.DOTALL)
            
            print(f"\n推理步骤数: {len(steps)}")
            print(f"\n推理过程分析:")
            
            for j, step in enumerate(steps[:3], 1):  # 只显示前3步
                step_text = step.strip()[:100]
                print(f"   步骤{j}: {step_text}...")
        
        # 分析错误原因
        print(f"\n可能的错误原因:")
        if sample['predicted_answer'] is None:
            print(f"   - 答案提取失败")
        elif sample['predicted_answer'] != sample['gold_answer']:
            print(f"   - 推理逻辑错误,导致答案选择错误")
            print(f"   - 可能对问题理解有误")

def check_answer_extraction_logic():
    """检查答案提取逻辑"""
    print(f"\n" + "=" * 80)
    print("答案提取逻辑检查")
    print("=" * 80)
    
    test_data = load_json(TEST_FILE)
    
    extraction_stats = {
        'total': 0,
        'with_final_answer': 0,
        'with_predicted': 0,
        'consistent': 0,
        'inconsistent': 0,
        'both_null': 0
    }
    
    for sample in test_data['results']:
        extraction_stats['total'] += 1
        
        has_final = 'Final Answer:' in sample['model_output']
        has_predicted = sample['predicted_answer'] is not None
        
        if has_final:
            extraction_stats['with_final_answer'] += 1
        if has_predicted:
            extraction_stats['with_predicted'] += 1
        
        if has_final and has_predicted:
            final_answer_match = re.search(r'Final Answer:\s*([A-D])', sample['model_output'])
            if final_answer_match:
                final_answer = final_answer_match.group(1)
                if final_answer == sample['predicted_answer']:
                    extraction_stats['consistent'] += 1
                else:
                    extraction_stats['inconsistent'] += 1
        elif not has_final and not has_predicted:
            extraction_stats['both_null'] += 1
    
    print(f"\n1. 答案提取统计:")
    print(f"   - 总样本数: {extraction_stats['total']}")
    print(f"   - 有Final Answer: {extraction_stats['with_final_answer']} ({extraction_stats['with_final_answer']/extraction_stats['total']*100:.1f}%)")
    print(f"   - 有predicted_answer: {extraction_stats['with_predicted']} ({extraction_stats['with_predicted']/extraction_stats['total']*100:.1f}%)")
    
    print(f"\n2. 一致性统计:")
    print(f"   - Final Answer与predicted_answer一致: {extraction_stats['consistent']}")
    print(f"   - Final Answer与predicted_answer不一致: {extraction_stats['inconsistent']}")
    print(f"   - 两者都缺失: {extraction_stats['both_null']}")
    
    print(f"\n3. 答案提取逻辑评估:")
    if extraction_stats['inconsistent'] == 0 and extraction_stats['both_null'] == 0:
        print(f"   ✓ 答案提取逻辑正确")
    else:
        print(f"   ⚠️ 答案提取逻辑存在问题")
        if extraction_stats['inconsistent'] > 0:
            print(f"      - 有{extraction_stats['inconsistent']}个样本的Final Answer与predicted_answer不一致")
        if extraction_stats['both_null'] > 0:
            print(f"      - 有{extraction_stats['both_null']}个样本既没有Final Answer也没有predicted_answer")

if __name__ == "__main__":
    analyze_missing_final_answer()
    analyze_incorrect_samples()
    check_answer_extraction_logic()
