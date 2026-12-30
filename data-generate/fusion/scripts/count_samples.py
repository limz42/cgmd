#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
统计多个JSON文件中的样本数量
用于快速查看不同阶段数据集的样本规模
"""

import json
from pathlib import Path
from typing import Dict, List

# ==================== 配置区域 ====================
# 要统计的JSON文件路径列表
FILE_PATHS = [
    "./data-generate/fusion/data/output/MATH_fused.json",
    "./data-generate/fusion/data/input/MATH.json",
    "./data-generate/fusion/data/format/MATH.json",
]

# 统计结果输出文件路径
OUTPUT_FILE = "./data-generate/fusion/data/sample_count_stats.json"
# =================================================


def load_json_file(file_path: str) -> List:
    """
    加载JSON文件并返回数据列表

    Args:
        file_path: JSON文件路径

    Returns:
        JSON数据列表，如果加载失败返回空列表
    """
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            return data if isinstance(data, list) else [data]
    except FileNotFoundError:
        print(f"警告: 文件不存在 - {file_path}")
        return []
    except json.JSONDecodeError as e:
        print(f"警告: JSON解析错误 - {file_path}: {e}")
        return []


def count_samples(file_path: str) -> int:
    """
    统计单个JSON文件中的样本数量

    Args:
        file_path: JSON文件路径

    Returns:
        样本数量
    """
    data = load_json_file(file_path)
    return len(data)


def save_statistics(stats: Dict, output_path: str) -> None:
    """
    保存统计结果到JSON文件

    Args:
        stats: 统计结果字典
        output_path: 输出文件路径
    """
    # 确保输出目录存在
    output_dir = Path(output_path).parent
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(f"\n统计结果已保存到: {output_path}")


def main():
    """主函数：统计所有文件的样本数量并输出结果"""
    print("=" * 60)
    print("样本数量统计")
    print("=" * 60)

    stats = {
        "files": {},
        "total_samples": 0,
        "file_count": len(FILE_PATHS)
    }

    for file_path in FILE_PATHS:
        count = count_samples(file_path)
        file_name = Path(file_path).name
        dir_name = Path(file_path).parent.name

        # 存储统计信息
        stats["files"][file_path] = {
            "file_name": file_name,
            "directory": dir_name,
            "sample_count": count
        }
        stats["total_samples"] += count

        # 打印统计信息
        print(f"\n文件: {file_name}")
        print(f"  目录: {dir_name}")
        print(f"  样本数量: {count}")

    print("\n" + "=" * 60)
    print(f"总计: {stats['total_samples']} 个样本")
    print("=" * 60)

    # 保存统计结果
    save_statistics(stats, OUTPUT_FILE)


if __name__ == "__main__":
    main()