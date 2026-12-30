#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
统计 data/input 目录中所有数据集的样本数量
遍历所有 JSON 文件，统计每个数据集的样本数量，并输出统计结果
"""

import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

# ==================== 配置区 ====================
# 数据目录路径
DATA_DIR = "/workspace/legacy/data/input"

# 输出文件路径
OUTPUT_FILE = "/workspace/legacy/data/dataset_statistics.json"

# 支持的数据文件扩展名
SUPPORTED_EXTENSIONS = [".json"]


# ==================== 函数定义 ====================
def count_json_samples(file_path: str) -> int:
    """
    统计 JSON 文件中的样本数量

    Args:
        file_path: JSON 文件路径

    Returns:
        样本数量，如果文件读取失败则返回 -1
    """
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        # 如果数据是列表，返回列表长度
        if isinstance(data, list):
            return len(data)
        # 如果数据是字典，检查是否有常见的样本键
        elif isinstance(data, dict):
            # 常见的数据集键名
            for key in ['data', 'samples', 'examples', 'instances', 'items']:
                if key in data and isinstance(data[key], list):
                    return len(data[key])
            # 如果没有找到样本键，假设整个字典是一个样本
            return 1
        else:
            return 1
    except Exception as e:
        print(f"读取文件 {file_path} 时出错: {e}")
        return -1


def scan_datasets(data_dir: str) -> Dict[str, Dict[str, int]]:
    """
    扫描目录中的所有数据集文件并统计样本数量

    Args:
        data_dir: 数据目录路径

    Returns:
        字典，键为子目录名（或 'root'），值为该目录下各数据集的样本数量
    """
    statistics = {}
    data_path = Path(data_dir)

    if not data_path.exists():
        print(f"错误：目录 {data_dir} 不存在")
        return statistics

    # 遍历所有子目录
    for root, dirs, files in os.walk(data_path):
        # 获取相对路径作为分组名
        rel_path = os.path.relpath(root, data_path)
        group_name = rel_path if rel_path != '.' else 'root'

        # 统计当前目录下的 JSON 文件
        dataset_counts = {}
        for file in files:
            file_ext = os.path.splitext(file)[1].lower()
            if file_ext in SUPPORTED_EXTENSIONS:
                file_path = os.path.join(root, file)
                count = count_json_samples(file_path)
                if count >= 0:
                    dataset_name = os.path.splitext(file)[0]
                    dataset_counts[dataset_name] = count

        # 如果当前目录有数据集文件，添加到统计结果中
        if dataset_counts:
            statistics[group_name] = dataset_counts

    return statistics


def print_statistics(statistics: Dict[str, Dict[str, int]]) -> None:
    """
    打印统计结果到控制台

    Args:
        statistics: 统计结果字典
    """
    print("\n" + "="*60)
    print("数据集样本数量统计")
    print("="*60)

    total_samples = 0
    total_datasets = 0

    for group_name, datasets in sorted(statistics.items()):
        print(f"\n【{group_name}】")
        print("-" * 60)

        group_total = 0
        for dataset_name, count in sorted(datasets.items()):
            print(f"  {dataset_name:30s} : {count:6d} 个样本")
            group_total += count
            total_datasets += 1

        print(f"  {'小计':30s} : {group_total:6d} 个样本")
        total_samples += group_total

    print("\n" + "="*60)
    print(f"总计: {total_datasets} 个数据集, {total_samples} 个样本")
    print("="*60 + "\n")


def save_statistics(statistics: Dict[str, Dict[str, int]], output_file: str) -> None:
    """
    保存统计结果到 JSON 文件

    Args:
        statistics: 统计结果字典
        output_file: 输出文件路径
    """
    # 计算汇总信息
    total_samples = sum(sum(datasets.values()) for datasets in statistics.values())
    total_datasets = sum(len(datasets) for datasets in statistics.values())

    output_data = {
        "summary": {
            "total_datasets": total_datasets,
            "total_samples": total_samples,
            "data_directory": DATA_DIR
        },
        "statistics": statistics
    }

    # 确保输出目录存在
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)

    print(f"统计结果已保存到: {output_file}")


# ==================== 主程序 ====================
if __name__ == "__main__":
    # 扫描数据集
    statistics = scan_datasets(DATA_DIR)

    # 打印统计结果
    print_statistics(statistics)

    # 保存统计结果
    save_statistics(statistics, OUTPUT_FILE)