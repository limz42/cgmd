#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
分析测试结果的格式和推理逻辑正确性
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

def validate_format(test_data):
    """验证测试结果格式"""
    print("=" * 80)
    print("一、格式验证")
    print("=" * 80)
    
    issues = []
    
    # 检查顶层字段
    required_top_fields = ['step', 'accuracy', 'results']
    for field in required_top_fields:
        if field not in test_data:
            issues.append(f"缺少顶层字段: {field}")
    
    print(f"\n1. 顶层字段检查:")
    print(f"   - step: {test_data.get('step', '缺失')}")
    print(f"   - accuracy: {test_data.get('accuracy', '缺失')}")
    print(f"   - results数量: {len(test_data.get('results', []))}")
    
    # 检查results数组中的每个样本
    print(f"\n2. 样本字段检查:")
    required_sample_fields = ['question', 'gold_answer', 'model_output', 'predicted_answer', 'is_correct']
    
    for i, sample in enumerate(test_data.get('results', []), 1):
        missing_fields = [field for field in required_sample_fields if field not in sample]
        if missing_fields:
            issues.append(f"样本{i}缺少字段: {missing_fields}")
        
        # 检查字段类型
        if not isinstance(sample.get('question'), str):
            issues.append(f"样本{i}: question应为字符串")
        if not isinstance(sample.get('gold_answer'), str):
            issues.append(f"样本{i}: gold_answer应为字符串")
        if not isinstance(sample.get('model_output'), str):
            issues.append(f"样本{i}: model_output应为字符串")
        if sample.get('predicted_answer') is not None and not isinstance(sample.get('predicted_answer'), str):
            issues.append(f"样本{i}: predicted_answer应为字符串或null")
        if not isinstance(sample.get('is_correct'), bool):
            issues.append(f"样本{i}: is_correct应为布尔值")
    
    if issues:
        print(f"\n⚠️ 发现格式问题:")
        for issue in issues[:10]:  # 只显示前10个问题
            print(f"   - {issue}")
    else:
        print(f"\n✓ 格式验证通过")
    
    return issues

def analyze_model_output_structure(model_output):
    """分析模型输出的结构"""
    structure = {
        'has_dag': '# DAG' in model_output,
        'has_reasoning': '# Reasoning' in model_output,
        'has_final_answer': 'Final Answer:' in model_output,
        'dag_complete': False,
        'reasoning_complete': False,
        'final_answer_extracted': None
    }
    
    # 检查DAG部分
    if structure['has_dag']:
        dag_start = model_output.find('# DAG')
        dag_end = model_output.find('# Reasoning') if '# Reasoning' in model_output else len(model_output)
        dag_content = model_output[dag_start:dag_end].strip()
        
        # 检查DAG是否有完整的边
        dag_edges = re.findall(r'\[Causes\]:.*?\[Effect\]:.*?(?=\n|$)', dag_content)
        structure['dag_complete'] = len(dag_edges) > 0
        structure['dag_edges_count'] = len(dag_edges)
    
    # 检查Reasoning部分
    if structure['has_reasoning']:
        reasoning_start = model_output.find('# Reasoning')
        reasoning_content = model_output[reasoning_start:].strip()
        
        # 检查推理步骤
        steps = re.findall(r'Step \d+:', reasoning_content)
        structure['reasoning_complete'] = len(steps) > 0
        structure['reasoning_steps_count'] = len(steps)
    
    # 提取Final Answer
    final_answer_match = re.search(r'Final Answer:\s*([A-D])', model_output)
    if final_answer_match:
        structure['final_answer_extracted'] = final_answer_match.group(1)
    
    return structure

def validate_reasoning_logic(test_data):
    """验证推理逻辑"""
    print(f"\n" + "=" * 80)
    print("二、推理逻辑验证")
    print("=" * 80)
    
    issues = []
    statistics = {
        'total': 0,
        'has_dag': 0,
        'has_reasoning': 0,
        'has_final_answer': 0,
        'dag_complete': 0,
        'reasoning_complete': 0,
        'answer_consistent': 0,
        'answer_inconsistent': 0
    }
    
    for i, sample in enumerate(test_data['results'], 1):
        statistics['total'] += 1
        model_output = sample['model_output']
        
        # 分析模型输出结构
        structure = analyze_model_output_structure(model_output)
        
        if structure['has_dag']:
            statistics['has_dag'] += 1
        if structure['has_reasoning']:
            statistics['has_reasoning'] += 1
        if structure['has_final_answer']:
            statistics['has_final_answer'] += 1
        if structure['dag_complete']:
            statistics['dag_complete'] += 1
        if structure['reasoning_complete']:
            statistics['reasoning_complete'] += 1
        
        # 检查答案一致性
        if structure['final_answer_extracted']:
            if structure['final_answer_extracted'] == sample['predicted_answer']:
                statistics['answer_consistent'] += 1
            else:
                statistics['answer_inconsistent'] += 1
                issues.append(f"样本{i}: Final Answer ({structure['final_answer_extracted']}) 与 predicted_answer ({sample['predicted_answer']}) 不一致")
        
        # 检查格式问题
        if not structure['has_dag']:
            issues.append(f"样本{i}: 缺少DAG部分")
        if not structure['has_reasoning']:
            issues.append(f"样本{i}: 缺少Reasoning部分")
        if not structure['has_final_answer']:
            issues.append(f"样本{i}: 缺少Final Answer")
    
    # 输出统计结果
    print(f"\n1. 结构完整性统计:")
    print(f"   - 包含DAG: {statistics['has_dag']}/{statistics['total']} ({statistics['has_dag']/statistics['total']*100:.1f}%)")
    print(f"   - 包含Reasoning: {statistics['has_reasoning']}/{statistics['total']} ({statistics['has_reasoning']/statistics['total']*100:.1f}%)")
    print(f"   - 包含Final Answer: {statistics['has_final_answer']}/{statistics['total']} ({statistics['has_final_answer']/statistics['total']*100:.1f}%)")
    
    print(f"\n2. 内容完整性统计:")
    print(f"   - DAG完整(有边): {statistics['dag_complete']}/{statistics['total']} ({statistics['dag_complete']/statistics['total']*100:.1f}%)")
    print(f"   - Reasoning完整(有步骤): {statistics['reasoning_complete']}/{statistics['total']} ({statistics['reasoning_complete']/statistics['total']*100:.1f}%)")
    
    print(f"\n3. 答案一致性统计:")
    print(f"   - Final Answer与predicted_answer一致: {statistics['answer_consistent']}/{statistics['has_final_answer']}")
    print(f"   - Final Answer与predicted_answer不一致: {statistics['answer_inconsistent']}/{statistics['has_final_answer']}")
    
    if issues:
        print(f"\n⚠️ 发现逻辑问题 (前10个):")
        for issue in issues[:10]:
            print(f"   - {issue}")
    else:
        print(f"\n✓ 推理逻辑验证通过")
    
    return issues, statistics

def analyze_dag_quality(test_data):
    """分析DAG质量"""
    print(f"\n" + "=" * 80)
    print("三、DAG质量分析")
    print("=" * 80)
    
    dag_issues = []
    
    for i, sample in enumerate(test_data['results'], 1):
        model_output = sample['model_output']
        
        if '# DAG' not in model_output:
            continue
        
        # 提取DAG内容
        dag_start = model_output.find('# DAG')
        dag_end = model_output.find('# Reasoning') if '# Reasoning' in model_output else len(model_output)
        dag_content = model_output[dag_start:dag_end].strip()
        
        # 提取DAG边
        dag_edges = re.findall(r'\[Causes\]:\s*(.*?)\s*\[Effect\]:\s*(.*?)(?=\n|$)', dag_content)
        
        # 检查DAG边的格式
        for j, (cause, effect) in enumerate(dag_edges, 1):
            if not cause or not effect:
                dag_issues.append(f"样本{i}, 边{j}: 因果关系不完整")
            if len(cause) < 3:
                dag_issues.append(f"样本{i}, 边{j}: 原因描述过短: '{cause}'")
            if len(effect) < 3:
                dag_issues.append(f"样本{i}, 边{j}: 结果描述过短: '{effect}'")
        
        # 检查DAG的逻辑一致性
        if len(dag_edges) < 2:
            dag_issues.append(f"样本{i}: DAG边数过少 ({len(dag_edges)}个)")
    
    print(f"\n1. DAG边数统计:")
    dag_edge_counts = []
    for sample in test_data['results']:
        if '# DAG' in sample['model_output']:
            dag_start = sample['model_output'].find('# DAG')
            dag_end = sample['model_output'].find('# Reasoning') if '# Reasoning' in sample['model_output'] else len(sample['model_output'])
            dag_content = sample['model_output'][dag_start:dag_end].strip()
            dag_edges = re.findall(r'\[Causes\]:.*?\[Effect\]:.*?(?=\n|$)', dag_content)
            dag_edge_counts.append(len(dag_edges))
    
    if dag_edge_counts:
        print(f"   - 平均边数: {sum(dag_edge_counts)/len(dag_edge_counts):.1f}")
        print(f"   - 最少边数: {min(dag_edge_counts)}")
        print(f"   - 最多边数: {max(dag_edge_counts)}")
    
    if dag_issues:
        print(f"\n⚠️ DAG质量问题 (前10个):")
        for issue in dag_issues[:10]:
            print(f"   - {issue}")
    else:
        print(f"\n✓ DAG质量验证通过")
    
    return dag_issues

def analyze_reasoning_quality(test_data):
    """分析推理质量"""
    print(f"\n" + "=" * 80)
    print("四、推理质量分析")
    print("=" * 80)
    
    reasoning_issues = []
    
    for i, sample in enumerate(test_data['results'], 1):
        model_output = sample['model_output']
        
        if '# Reasoning' not in model_output:
            continue
        
        # 提取Reasoning内容
        reasoning_start = model_output.find('# Reasoning')
        reasoning_content = model_output[reasoning_start:].strip()
        
        # 提取推理步骤
        steps = re.findall(r'Step \d+:\s*(.*?)(?=Step \d+:|Final Answer:|$)', reasoning_content, re.DOTALL)
        
        # 检查推理步骤的编号连续性
        step_numbers = re.findall(r'Step (\d+):', reasoning_content)
        if step_numbers:
            step_numbers = [int(n) for n in step_numbers]
            expected_numbers = list(range(1, len(step_numbers) + 1))
            if step_numbers != expected_numbers:
                reasoning_issues.append(f"样本{i}: 推理步骤编号不连续: {step_numbers}")
        
        # 检查每个步骤的内容
        for j, step in enumerate(steps, 1):
            if len(step.strip()) < 10:
                reasoning_issues.append(f"样本{i}, 步骤{j}: 推理内容过短")
            
            # 检查是否包含因果关系的引用
            if '[Causes]' not in step and '[Effect]' not in step and 'Reasoning:' not in step:
                # 这个检查可能过于严格,暂时注释掉
                pass
        
        # 检查Final Answer
        final_answer_match = re.search(r'Final Answer:\s*([A-D])', reasoning_content)
        if not final_answer_match:
            reasoning_issues.append(f"样本{i}: 缺少有效的Final Answer")
    
    print(f"\n1. 推理步骤统计:")
    step_counts = []
    for sample in test_data['results']:
        if '# Reasoning' in sample['model_output']:
            reasoning_start = sample['model_output'].find('# Reasoning')
            reasoning_content = sample['model_output'][reasoning_start:].strip()
            steps = re.findall(r'Step \d+:', reasoning_content)
            step_counts.append(len(steps))
    
    if step_counts:
        print(f"   - 平均步骤数: {sum(step_counts)/len(step_counts):.1f}")
        print(f"   - 最少步骤数: {min(step_counts)}")
        print(f"   - 最多步骤数: {max(step_counts)}")
    
    if reasoning_issues:
        print(f"\n⚠️ 推理质量问题 (前10个):")
        for issue in reasoning_issues[:10]:
            print(f"   - {issue}")
    else:
        print(f"\n✓ 推理质量验证通过")
    
    return reasoning_issues

def check_answer_extraction(test_data):
    """检查答案提取的正确性"""
    print(f"\n" + "=" * 80)
    print("五、答案提取验证")
    print("=" * 80)
    
    extraction_issues = []
    
    for i, sample in enumerate(test_data['results'], 1):
        model_output = sample['model_output']
        predicted_answer = sample['predicted_answer']
        
        # 从模型输出中提取Final Answer
        final_answer_match = re.search(r'Final Answer:\s*([A-D])', model_output)
        
        if final_answer_match:
            extracted_answer = final_answer_match.group(1)
            
            # 检查提取的答案与predicted_answer是否一致
            if extracted_answer != predicted_answer:
                extraction_issues.append(f"样本{i}: 提取答案 ({extracted_answer}) != predicted_answer ({predicted_answer})")
        else:
            # 如果没有找到Final Answer,检查predicted_answer是否为null
            if predicted_answer is not None:
                extraction_issues.append(f"样本{i}: 未找到Final Answer,但predicted_answer = {predicted_answer}")
    
    print(f"\n1. 答案提取统计:")
    total = len(test_data['results'])
    with_final_answer = sum(1 for sample in test_data['results'] if 'Final Answer:' in sample['model_output'])
    with_predicted = sum(1 for sample in test_data['results'] if sample['predicted_answer'] is not None)
    
    print(f"   - 包含Final Answer: {with_final_answer}/{total} ({with_final_answer/total*100:.1f}%)")
    print(f"   - 有predicted_answer: {with_predicted}/{total} ({with_predicted/total*100:.1f}%)")
    
    if extraction_issues:
        print(f"\n⚠️ 答案提取问题:")
        for issue in extraction_issues[:10]:
            print(f"   - {issue}")
    else:
        print(f"\n✓ 答案提取验证通过")
    
    return extraction_issues

def generate_summary():
    """生成总结"""
    print(f"\n" + "=" * 80)
    print("六、总结")
    print("=" * 80)
    
    test_data = load_json(TEST_FILE)
    
    # 运行所有验证
    format_issues = validate_format(test_data)
    logic_issues, statistics = validate_reasoning_logic(test_data)
    dag_issues = analyze_dag_quality(test_data)
    reasoning_issues = analyze_reasoning_quality(test_data)
    extraction_issues = check_answer_extraction(test_data)
    
    # 统计问题总数
    total_issues = len(format_issues) + len(logic_issues) + len(dag_issues) + len(reasoning_issues) + len(extraction_issues)
    
    print(f"\n1. 验证结果汇总:")
    print(f"   - 格式问题: {len(format_issues)}个")
    print(f"   - 逻辑问题: {len(logic_issues)}个")
    print(f"   - DAG质量问题: {len(dag_issues)}个")
    print(f"   - 推理质量问题: {len(reasoning_issues)}个")
    print(f"   - 答案提取问题: {len(extraction_issues)}个")
    print(f"   - 总问题数: {total_issues}个")
    
    print(f"\n2. 主要发现:")
    if total_issues == 0:
        print(f"   ✓ 测试结果的格式和推理逻辑完全正确")
    else:
        print(f"   ⚠️ 发现{total_issues}个问题,需要修复")
        
        if len(logic_issues) > 0:
            print(f"   - 推理逻辑问题: {len(logic_issues)}个")
            print(f"     主要问题: Final Answer与predicted_answer不一致")
        
        if len(dag_issues) > 0:
            print(f"   - DAG质量问题: {len(dag_issues)}个")
        
        if len(reasoning_issues) > 0:
            print(f"   - 推理质量问题: {len(reasoning_issues)}个")
    
    print(f"\n3. 建议:")
    if total_issues > 0:
        print(f"   - 修复答案提取逻辑,确保Final Answer与predicted_answer一致")
        print(f"   - 改进DAG生成质量,确保因果关系完整")
        print(f"   - 优化推理步骤,确保逻辑连贯")
    else:
        print(f"   - 继续保持当前的格式和推理逻辑")

if __name__ == "__main__":
    generate_summary()
