#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
统计 context_test 结果并生成准确率表格
输出格式参考 accuracy_table_20260526_112940.txt
"""

import json
import os
from datetime import datetime
from collections import defaultdict
from pathlib import Path

# ==================== 配置 ====================
RESULTS_DIR = Path("/workspace/eval/code/eval/context_test/results")
OUTPUT_DIR = Path("/workspace/eval/code/eval/context_test/format")

# 数据集列表（按顺序显示）
DATASETS = ["SQA", "CSQA", "ARC", "MATH", "GSM8K", "TabMWP", "ANLI", "Date"]

# 方法映射：目录名中的方法 -> 显示名称
METHOD_MAPPING = {
    "zero_shot": "zero_shot",
    "reasoning_few_shot": "few_shot",
    "zero_shot_with_causal_graph": "zero_dag",
    "few_shot_with_causal_graph": "few_dag",
}

# 方法显示顺序
METHOD_ORDER = ["zero_shot", "few_shot", "zero_dag", "few_dag"]


def parse_directory_name(dir_name):
    """
    解析目录名获取模型、数据集、方法
    
    Args:
        dir_name: 目录名，如 "gemma-7b-it_ANLI_zero_shot"
    
    Returns:
        tuple: (model, dataset, method) 或 None
    """
    parts = dir_name.split("_")
    if len(parts) < 3:
        return None
    
    # 查找数据集名称
    dataset_idx = None
    for i, part in enumerate(parts):
        if part in DATASETS:
            dataset_idx = i
            break
    
    if dataset_idx is None:
        return None
    
    model = "_".join(parts[:dataset_idx])
    dataset = parts[dataset_idx]
    method = "_".join(parts[dataset_idx + 1:])
    
    return model, dataset, method


def load_summary(summary_path):
    """
    加载 summary.json 文件
    
    Args:
        summary_path: summary.json 文件路径
    
    Returns:
        dict: 包含准确率等信息的字典
    """
    try:
        with open(summary_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            return {
                "accuracy": data.get("accuracy", 0) * 100,  # 转换为百分比
                "total_samples": data.get("total_samples", 0),
                "correct": data.get("correct", 0),
                "elapsed_seconds": data.get("elapsed_seconds", 0)
            }
    except Exception as e:
        print(f"Error loading {summary_path}: {e}")
        return None


def collect_results():
    """
    收集所有结果数据
    
    Returns:
        dict: {model: {method: {dataset: accuracy}}}
    """
    results = defaultdict(lambda: defaultdict(dict))
    
    # 遍历所有目录
    for item in RESULTS_DIR.iterdir():
        if not item.is_dir():
            continue
        
        parsed = parse_directory_name(item.name)
        if not parsed:
            continue
        
        model, dataset, method = parsed
        
        # 检查方法是否在映射中
        if method not in METHOD_MAPPING:
            continue
        
        display_method = METHOD_MAPPING[method]
        
        # 读取 summary.json
        summary_path = item / "summary.json"
        if not summary_path.exists():
            print(f"Warning: {summary_path} not found")
            continue
        
        summary_data = load_summary(summary_path)
        if summary_data:
            results[model][display_method][dataset] = summary_data["accuracy"]
    
    return results


def format_table_value(value, width=6):
    """
    格式化表格值
    
    Args:
        value: 数值或 None
        width: 字段宽度
    
    Returns:
        str: 格式化后的字符串
    """
    if value is None:
        return "-" + " " * (width - 1)
    else:
        return f"{value:.2f}".ljust(width)


def generate_accuracy_table(results):
    """
    生成准确率表格
    
    Args:
        results: 收集的结果数据
    
    Returns:
        str: 格式化的表格字符串
    """
    lines = []
    
    # 按模型排序
    for model in sorted(results.keys()):
        model_results = results[model]
        
        # 表头
        header = f"{model}".ljust(15)
        for dataset in DATASETS:
            header += f"\t{dataset}"
        lines.append(header)
        
        # 按方法顺序输出
        for method in METHOD_ORDER:
            if method not in model_results:
                continue
            
            method_data = model_results[method]
            row = f"{method}".ljust(15)
            
            for dataset in DATASETS:
                accuracy = method_data.get(dataset)
                if accuracy is not None:
                    row += f"\t{accuracy:.2f}"
                else:
                    row += f"\t-"
            
            lines.append(row)
        
        lines.append("")  # 空行分隔不同模型
    
    return "\n".join(lines)


def save_results(results, output_dir):
    """
    保存结果到文件
    
    Args:
        results: 收集的结果数据
        output_dir: 输出目录
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # 保存表格格式
    table_path = output_dir / f"accuracy_table_{timestamp}.txt"
    table_content = generate_accuracy_table(results)
    with open(table_path, 'w', encoding='utf-8') as f:
        f.write(table_content)
    print(f"表格已保存到: {table_path}")
    
    # 保存 JSON 格式（详细数据）
    json_path = output_dir / f"accuracy_data_{timestamp}.json"
    json_data = {
        "timestamp": datetime.now().isoformat(),
        "results": {model: dict(methods) for model, methods in results.items()}
    }
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(json_data, f, indent=2, ensure_ascii=False)
    print(f"JSON 数据已保存到: {json_path}")


def main():
    """主函数"""
    print("开始统计结果...")
    print(f"结果目录: {RESULTS_DIR}")
    print(f"输出目录: {OUTPUT_DIR}")
    print()
    
    # 收集结果
    results = collect_results()
    
    if not results:
        print("未找到任何结果数据")
        return
    
    # 打印表格
    print("=" * 80)
    print("准确率表格")
    print("=" * 80)
    print(generate_accuracy_table(results))
    print("=" * 80)
    print()
    
    # 保存结果
    save_results(results, OUTPUT_DIR)
    
    print("\n统计完成！")


if __name__ == "__main__":
    main()