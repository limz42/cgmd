#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
验证掩码修复是否正确
检查assistant起始标记是否没有被掩码
"""

import sys
import os

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data_utils import (
    format_task3_sample,
    build_hf_dataset,
    verify_labels,
)
from transformers import AutoTokenizer
import json

def test_mask_fix():
    """测试掩码修复"""
    print("=" * 80)
    print("掩码修复验证测试")
    print("=" * 80)

    # 加载tokenizer（使用本地模型路径或已缓存的模型）
    try:
        # 尝试从本地加载
        model_path = "/workspace/models/Qwen2.5-7B-Instruct"
        if os.path.exists(model_path):
            tokenizer = AutoTokenizer.from_pretrained(model_path)
            print(f"✓ 从本地加载tokenizer: {model_path}")
        else:
            # 尝试从HuggingFace缓存加载
            tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct")
            print(f"✓ 从HuggingFace缓存加载tokenizer")
    except Exception as e:
        print(f"✗ 无法加载tokenizer: {e}")
        print("请确保模型路径正确或网络连接正常")
        return False

    # 构造测试样本
    sample = {
        "question": "What is the median of the numbers?",
        "positive": {
            "dag": "[Causes]: the table lists the numbers [Effect]: we can find the median",
            "dag_reasoning": "Step 1: Extract the numbers.\nStep 2: Sort them.\nFinal Answer: 69",
        }
    }

    # 加载提示词模板
    combined_prompt = "# Instruct\nYour task is to analyze a given question and construct a causal graph.\n\n# Question\n{question}"
    combined_response = "# DAG\n{dag}\n\n# Reasoning\n{dag_reasoning}"

    # 格式化样本
    formatted_sample = format_task3_sample(sample, combined_prompt, combined_response)

    print(f"\n格式化后的样本:")
    print(f"  User: {formatted_sample['conversations'][0]['content'][:100]}...")
    print(f"  Assistant: {formatted_sample['conversations'][1]['content'][:100]}...")

    # 构建数据集
    print(f"\n构建数据集...")
    dataset = build_hf_dataset(
        [formatted_sample],
        tokenizer,
        batch_size=1,
        max_length=2048,
        padding="longest",
    )

    print(f"✓ 数据集构建完成，大小: {len(dataset)}")

    # 验证掩码
    print(f"\n验证掩码...")
    result = verify_labels(dataset, tokenizer, sample_idx=0)

    print(f"\n验证结果:")
    print(f"  总token数: {result['total_tokens']}")
    print(f"  Prompt长度（被掩码）: {result['prompt_length']}")
    print(f"  Assistant长度（有效）: {result['assistant_length']}")
    print(f"  被掩码的token数: {result['masked_labels_count']}")
    print(f"  有效token数: {result['valid_labels_count']}")

    # 检查assistant起始标记是否没有被掩码
    sample_data = dataset[0]
    labels = sample_data['labels']
    prompt_length = result['prompt_length']

    # 检查prompt部分是否被正确掩码（除了最后一个token）
    print(f"\n详细检查:")
    print(f"  Prompt部分（前{prompt_length}个token）:")
    print(f"    前{prompt_length-1}个token应该被掩码: {(labels[:prompt_length-1] == -100).all()}")
    print(f"    第{prompt_length-1}个token（assistant起始标记）不应该被掩码: {labels[prompt_length-1] != -100}")

    # 解码验证
    print(f"\n解码验证:")
    print(f"  Prompt文本（前{prompt_length-1}个token）:")
    print(f"    {result['prompt_text'][:200]}...")
    print(f"  Assistant文本（从第{prompt_length-1}个token开始）:")
    print(f"    {result['assistant_text'][:200]}...")

    # 最终判断
    print(f"\n" + "=" * 80)
    if (labels[:prompt_length-1] == -100).all() and labels[prompt_length-1] != -100:
        print("✓ 掩码修复成功！")
        print("  - Prompt部分（除了最后一个token）被正确掩码")
        print("  - Assistant起始标记没有被掩码，可以参与训练")
        print("=" * 80)
        return True
    else:
        print("✗ 掩码修复失败！")
        print("  - 请检查掩码逻辑是否正确")
        print("=" * 80)
        return False

if __name__ == "__main__":
    success = test_mask_fix()
    sys.exit(0 if success else 1)