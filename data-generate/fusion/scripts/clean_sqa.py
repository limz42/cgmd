#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
清理SQA.json文件：
1. 删除positive为空的样本
2. 清除positive中重复的model样本（只保留第一个出现的）
"""

import json
from pathlib import Path


INPUT_FILE = Path("./data-generate/data/format/SQA.json")
OUTPUT_FILE = Path("./data-generate/data/format/SQA_cleaned.json")
STATS_FILE = Path("./data-generate/data/format/SQA_cleaned_stats.json")


def remove_duplicate_models(positive_list):
    """
    移除positive列表中重复的model样本，只保留第一个出现的
    
    Args:
        positive_list: positive样本列表
        
    Returns:
        去重后的positive列表
    """
    seen_models = set()
    unique_positive = []
    
    for item in positive_list:
        model = item.get("model")
        if model not in seen_models:
            seen_models.add(model)
            unique_positive.append(item)
    
    return unique_positive


def clean_sqa_data(data):
    """
    清理SQA数据
    
    Args:
        data: 原始数据列表
        
    Returns:
        清理后的数据列表，统计数据字典
    """
    original_count = len(data)
    removed_empty_positive = 0
    removed_duplicate_models = 0
    cleaned_data = []
    
    for sample in data:
        positive = sample.get("positive", [])
        
        # 跳过positive为空的样本
        if not positive:
            removed_empty_positive += 1
            continue
        
        # 统计去重前的model数量
        original_model_count = len(positive)
        
        # 去除重复的model
        cleaned_positive = remove_duplicate_models(positive)
        
        # 统计去除的重复model数量
        removed_duplicate_models += original_model_count - len(cleaned_positive)
        
        # 更新样本的positive字段
        cleaned_sample = sample.copy()
        cleaned_sample["positive"] = cleaned_positive
        cleaned_data.append(cleaned_sample)
    
    stats = {
        "original_sample_count": original_count,
        "cleaned_sample_count": len(cleaned_data),
        "removed_empty_positive_samples": removed_empty_positive,
        "removed_duplicate_model_entries": removed_duplicate_models
    }
    
    return cleaned_data, stats


def main():
    print(f"正在读取文件: {INPUT_FILE}")
    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    print(f"原始样本数量: {len(data)}")
    
    # 清理数据
    cleaned_data, stats = clean_sqa_data(data)
    
    print(f"\n清理统计:")
    print(f"  - 原始样本数量: {stats['original_sample_count']}")
    print(f"  - 清理后样本数量: {stats['cleaned_sample_count']}")
    print(f"  - 删除的空positive样本数: {stats['removed_empty_positive_samples']}")
    print(f"  - 删除的重复model条目数: {stats['removed_duplicate_model_entries']}")
    
    # 保存清理后的数据
    print(f"\n正在保存清理后的数据到: {OUTPUT_FILE}")
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(cleaned_data, f, ensure_ascii=False, indent=2)
    
    # 保存统计数据
    print(f"正在保存统计数据到: {STATS_FILE}")
    with open(STATS_FILE, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    
    print("\n清理完成!")


if __name__ == "__main__":
    main()