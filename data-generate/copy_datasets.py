#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
将 output 目录中各数据集的 pos_generate/final_dataset.json 复制到 format 目录
并以数据集名称命名文件
"""

import os
import shutil
import json
from pathlib import Path

# 配置
OUTPUT_DIR = Path("./data-generate/data/output")
FORMAT_DIR = Path("./data-generate/data/format")

# 需要排除的目录（备份、预览等）
EXCLUDE_DIRS = {"bak", "preview", "test"}

def copy_final_datasets():
    """
    复制所有数据集的 final_dataset.json 到 format 目录
    """
    # 确保 format 目录存在
    FORMAT_DIR.mkdir(parents=True, exist_ok=True)
    
    # 统计信息
    copied_count = 0
    skipped_count = 0
    
    print(f"源目录: {OUTPUT_DIR}")
    print(f"目标目录: {FORMAT_DIR}")
    print("-" * 60)
    
    # 遍历 output 目录下的所有子目录
    for dataset_dir in OUTPUT_DIR.iterdir():
        if not dataset_dir.is_dir():
            continue
        
        dataset_name = dataset_dir.name
        
        # 跳过排除的目录
        if any(exclude in dataset_name.lower() for exclude in EXCLUDE_DIRS):
            print(f"跳过: {dataset_name} (在排除列表中)")
            skipped_count += 1
            continue
        
        # 检查 pos_generate/final_dataset.json 是否存在
        final_dataset_path = dataset_dir / "pos_generate" / "final_dataset.json"
        
        if not final_dataset_path.exists():
            print(f"跳过: {dataset_name} (未找到 final_dataset.json)")
            skipped_count += 1
            continue
        
        # 目标文件路径
        target_path = FORMAT_DIR / f"{dataset_name}.json"
        
        # 复制文件
        try:
            shutil.copy2(final_dataset_path, target_path)
            print(f"复制成功: {dataset_name}")
            print(f"  源文件: {final_dataset_path}")
            print(f"  目标文件: {target_path}")
            copied_count += 1
        except Exception as e:
            print(f"复制失败: {dataset_name}, 错误: {e}")
            skipped_count += 1
    
    print("-" * 60)
    print(f"完成! 成功复制: {copied_count}, 跳过: {skipped_count}")

if __name__ == "__main__":
    copy_final_datasets()
