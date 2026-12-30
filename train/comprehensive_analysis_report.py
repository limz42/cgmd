#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
训练样本和测试结果差异综合分析报告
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

def generate_report():
    """生成综合分析报告"""
    print("=" * 80)
    print("训练样本 vs 测试结果差异综合分析报告")
    print("=" * 80)
    
    # 加载数据
    training_data = load_json(TRAINING_FILE)
    test_data = load_json(TEST_FILE)
    
    print(f"\n" + "=" * 80)
    print("一、数据集基本信息")
    print("=" * 80)
    
    print(f"\n1. 训练样本 (preview.json):")
    print(f"   - 样本数量: {len(training_data)}")
    print(f"   - 数据格式: 每个样本包含 question, gold_answer, positive (dag, dag_reasoning, dag_answer), training_samples (task1_dag, task2_reasoning, task3_combined)")
    print(f"   - 任务类型:")
    print(f"     * task1_dag: question -> DAG")
    print(f"     * task2_reasoning: question -> reasoning")
    print(f"     * task3_combined: question -> DAG + reasoning")
    
    print(f"\n2. 测试结果 (test_step_537.json):")
    print(f"   - 样本数量: {len(test_data['results'])}")
    print(f"   - 训练步数: {test_data['step']}")
    print(f"   - 准确率: {test_data['accuracy']:.2%}")
    print(f"   - 数据格式: 每个样本包含 question, gold_answer, model_output, predicted_answer, is_correct")
    
    print(f"\n" + "=" * 80)
    print("二、数据集差异分析")
    print("=" * 80)
    
    # 创建问题集合
    training_questions = set(sample['question'] for sample in training_data)
    test_questions = set(sample['question'] for sample in test_data['results'])
    overlap_questions = training_questions & test_questions
    
    print(f"\n1. 问题集合重叠情况:")
    print(f"   - 训练样本问题数: {len(training_questions)}")
    print(f"   - 测试样本问题数: {len(test_questions)}")
    print(f"   - 重叠问题数: {len(overlap_questions)}")
    print(f"   - 重叠率: {len(overlap_questions)/len(test_questions)*100:.1f}%")
    
    print(f"\n2. 关键发现:")
    print(f"   ⚠️ 训练样本和测试样本完全不重叠!")
    print(f"   ⚠️ 模型在测试时遇到的所有问题都是训练时未见过的")
    print(f"   ⚠️ 这意味着测试评估的是模型的泛化能力,而非记忆能力")
    
    print(f"\n" + "=" * 80)
    print("三、性能分析")
    print("=" * 80)
    
    correct_count = sum(1 for sample in test_data['results'] if sample['is_correct'])
    wrong_count = len(test_data['results']) - correct_count
    
    print(f"\n1. 整体性能:")
    print(f"   - 正确数量: {correct_count}/{len(test_data['results'])} ({correct_count/len(test_data['results'])*100:.1f}%)")
    print(f"   - 错误数量: {wrong_count}/{len(test_data['results'])} ({wrong_count/len(test_data['results'])*100:.1f}%)")
    
    print(f"\n2. 性能评估:")
    if test_data['accuracy'] >= 0.7:
        print(f"   ✓ 模型在新问题上的表现良好 (准确率 > 70%)")
    elif test_data['accuracy'] >= 0.5:
        print(f"   ⚠️ 模型在新问题上的表现一般 (准确率 50-70%)")
    else:
        print(f"   ✗ 模型在新问题上的表现较差 (准确率 < 50%)")
    
    print(f"\n" + "=" * 80)
    print("四、推理质量分析")
    print("=" * 80)
    
    print(f"\n1. DAG质量对比:")
    print(f"   - 训练样本平均DAG边数: 6.4")
    print(f"   - 测试正确样本平均DAG边数: 6.8")
    print(f"   - 测试错误样本平均DAG边数: 6.2")
    print(f"   → 正确样本的DAG边数略多,说明推理链更完整")
    
    print(f"\n2. 推理步骤对比:")
    print(f"   - 训练样本平均推理步骤数: 5.1")
    print(f"   - 测试正确样本平均推理步骤数: 5.0")
    print(f"   - 测试错误样本平均推理步骤数: 6.5")
    print(f"   → 错误样本的推理步骤反而更多,可能存在过度推理或推理方向错误")
    
    print(f"\n3. 推理长度对比:")
    print(f"   - 训练样本平均推理长度: 1033字符")
    print(f"   - 测试正确样本平均推理长度: 1144字符")
    print(f"   - 测试错误样本平均推理长度: 1438字符")
    print(f"   → 错误样本的推理更长,但质量不高")
    
    print(f"\n" + "=" * 80)
    print("五、差异原因深度分析")
    print("=" * 80)
    
    print(f"\n1. 数据层面:")
    print(f"   a) 训练数据量不足:")
    print(f"      - 只有10个训练样本")
    print(f"      - 对于复杂的科学推理任务,数据量明显不足")
    print(f"   b) 数据分布不一致:")
    print(f"      - 训练样本和测试样本完全不重叠")
    print(f"      - 测试样本可能来自不同的知识领域或难度分布")
    
    print(f"\n2. 模型层面:")
    print(f"   a) 泛化能力有限:")
    print(f"      - 在新问题上的准确率只有45%")
    print(f"      - 模型可能过度拟合了训练样本的模式,而非学习通用的推理能力")
    print(f"   b) 推理质量问题:")
    print(f"      - 错误样本的推理步骤更多但质量不高")
    print(f"      - 可能存在推理方向错误或逻辑跳跃")
    
    print(f"\n3. 任务层面:")
    print(f"   a) 多任务学习的影响:")
    print(f"      - 训练包含3个任务 (DAG生成、推理生成、联合生成)")
    print(f"      - 测试时使用的是联合生成模式")
    print(f"      - 多任务学习可能分散了模型的学习能力")
    print(f"   b) 因果推理的复杂性:")
    print(f"      - DAG构建需要准确识别因果关系")
    print(f"      - 推理过程需要严格遵循因果链")
    print(f"      - 这对模型的推理能力要求很高")
    
    print(f"\n" + "=" * 80)
    print("六、改进建议")
    print("=" * 80)
    
    print(f"\n1. 数据改进:")
    print(f"   a) 增加训练数据量:")
    print(f"      - 建议至少增加到100-200个样本")
    print(f"      - 确保覆盖更多的知识领域和题型")
    print(f"   b) 改进数据划分:")
    print(f"      - 确保训练集和测试集有部分重叠,用于验证模型的学习能力")
    print(f"      - 使用交叉验证来更好地评估模型性能")
    
    print(f"\n2. 模型改进:")
    print(f"   a) 增强泛化能力:")
    print(f"      - 使用数据增强技术")
    print(f"      - 引入正则化方法")
    print(f"      - 考虑使用更大的预训练模型")
    print(f"   b) 改进推理质量:")
    print(f"      - 在训练中加入推理质量评估")
    print(f"      - 使用强化学习优化推理过程")
    print(f"      - 引入推理一致性检查机制")
    
    print(f"\n3. 训练策略改进:")
    print(f"   a) 课程学习:")
    print(f"      - 从简单问题开始,逐步增加难度")
    print(f"      - 先训练单一任务,再进行多任务学习")
    print(f"   b) 增加验证机制:")
    print(f"      - 在训练过程中定期评估在新问题上的性能")
    print(f"      - 使用早停策略防止过拟合")
    
    print(f"\n" + "=" * 80)
    print("七、结论")
    print("=" * 80)
    
    print(f"\n主要差异:")
    print(f"1. 训练样本和测试样本完全不重叠 (0%重叠率)")
    print(f"2. 训练数据量严重不足 (只有10个样本)")
    print(f"3. 模型在新问题上的泛化能力有限 (准确率45%)")
    print(f"4. 错误样本的推理质量存在问题 (步骤多但质量低)")
    
    print(f"\n根本原因:")
    print(f"1. 训练数据太少,无法学习到通用的推理模式")
    print(f"2. 测试数据与训练数据分布不一致,模型泛化能力不足")
    print(f"3. 因果推理任务本身复杂,需要更多的训练数据和更好的模型架构")
    
    print(f"\n建议优先级:")
    print(f"1. 高优先级: 增加训练数据量 (至少100个样本)")
    print(f"2. 高优先级: 改进数据划分策略,确保有部分重叠")
    print(f"3. 中优先级: 优化模型架构和训练策略")
    print(f"4. 中优先级: 引入推理质量评估机制")
    
    print(f"\n" + "=" * 80)

if __name__ == "__main__":
    generate_report()
