"""
脚本用途：合并两个JSON文件并打乱顺序
将指定目录下的两个JSON文件合并成一个，并随机打乱数据顺序
"""

import json
import random
import os
from pathlib import Path

# ==================== 配置区域 ====================
# 输入目录
INPUT_DIR = "./data-generate/data/output/GSM8K/sft_build"

# 输入文件名列表
INPUT_FILES = ["sft_reasoning.json", "sft_dag.json"]

# 输出文件名
OUTPUT_FILE = "sft_merged.json"

# 随机种子（设置为None则不固定随机性）
RANDOM_SEED = 42

# 是否保存统计信息
SAVE_STATS = True
STATS_FILE = "merge_stats.json"
# ================================================


def load_json_file(file_path):
    """
    加载JSON文件
    
    Args:
        file_path: JSON文件路径
        
    Returns:
        list: JSON数据列表
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data


def save_json_file(data, file_path):
    """
    保存数据到JSON文件
    
    Args:
        data: 要保存的数据
        file_path: 输出文件路径
    """
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def merge_and_shuffle_files(input_dir, input_files, output_file, random_seed=None, save_stats=True):
    """
    合并多个JSON文件并打乱顺序
    
    Args:
        input_dir: 输入目录路径
        input_files: 输入文件名列表
        output_file: 输出文件名
        random_seed: 随机种子
        save_stats: 是否保存统计信息
        
    Returns:
        tuple: (合并后的数据, 统计信息字典)
    """
    all_data = []
    stats = {
        "input_files": {},
        "total_count": 0,
        "random_seed": random_seed
    }
    
    # 读取并合并所有文件
    for filename in input_files:
        file_path = os.path.join(input_dir, filename)
        if not os.path.exists(file_path):
            print(f"警告: 文件 {filename} 不存在，跳过")
            continue
            
        data = load_json_file(file_path)
        count = len(data)
        all_data.extend(data)
        
        stats["input_files"][filename] = {
            "count": count,
            "fields": list(data[0].keys()) if data else []
        }
        
        print(f"已加载 {filename}: {count} 条数据")
    
    # 设置随机种子
    if random_seed is not None:
        random.seed(random_seed)
    
    # 打乱顺序
    random.shuffle(all_data)
    
    stats["total_count"] = len(all_data)
    
    # 保存合并后的文件
    output_path = os.path.join(input_dir, output_file)
    save_json_file(all_data, output_path)
    print(f"\n合并完成，共 {len(all_data)} 条数据")
    print(f"已保存到: {output_path}")
    
    # 保存统计信息
    if save_stats:
        stats_path = os.path.join(input_dir, STATS_FILE)
        save_json_file(stats, stats_path)
        print(f"统计信息已保存到: {stats_path}")
    
    return all_data, stats


def main():
    """主函数"""
    print("=" * 50)
    print("开始合并JSON文件")
    print("=" * 50)
    
    # 执行合并和打乱
    merged_data, stats = merge_and_shuffle_files(
        input_dir=INPUT_DIR,
        input_files=INPUT_FILES,
        output_file=OUTPUT_FILE,
        random_seed=RANDOM_SEED,
        save_stats=SAVE_STATS
    )
    
    # 打印统计信息
    print("\n" + "=" * 50)
    print("统计信息:")
    print("=" * 50)
    for filename, info in stats["input_files"].items():
        print(f"{filename}: {info['count']} 条数据")
    print(f"总计: {stats['total_count']} 条数据")
    print(f"随机种子: {stats['random_seed']}")


if __name__ == "__main__":
    main()
