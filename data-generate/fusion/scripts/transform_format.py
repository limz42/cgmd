"""
数据格式转换脚本
将fusion/data/output中的数据集转换为目标格式
- positive字段从数组转换为对象，包含dag、dag_reasoning、dag_answer
- 使用fused_dag、fused_dag_reasoning、fused_dag_answer填充positive对象
- 丢弃原有的positive列表
- 去掉文件名中的后缀（如_fused）
"""

import json
import os
from pathlib import Path

INPUT_DIR = "./data-generate/fusion/data/output"
OUTPUT_DIR = "./data-generate/fusion/data/format"

def transform_item(item):
    """转换单个数据项的格式"""
    new_item = {}
    
    for key, value in item.items():
        if key == "positive":
            continue
        elif key in ["fused_dag", "fused_dag_reasoning", "fused_dag_answer"]:
            continue
        else:
            new_item[key] = value
    
    new_item["positive"] = {
        "dag": item.get("fused_dag", ""),
        "dag_reasoning": item.get("fused_dag_reasoning", ""),
        "dag_answer": item.get("fused_dag_answer", "")
    }
    
    if "negative" not in new_item:
        new_item["negative"] = []
    
    return new_item

def transform_file(input_file, output_file):
    """转换单个文件"""
    print(f"处理文件: {input_file}")
    
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    transformed_data = []
    for item in data:
        transformed_item = transform_item(item)
        transformed_data.append(transformed_item)
    
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(transformed_data, f, ensure_ascii=False, indent=2)
    
    print(f"已保存: {output_file}")
    print(f"共转换 {len(transformed_data)} 条数据")

def remove_suffix(filename):
    """去掉文件名中的常见后缀"""
    suffixes = ["_fused", "_merged", "_combined"]
    name = Path(filename).stem
    for suffix in suffixes:
        if name.endswith(suffix):
            name = name[:-len(suffix)]
            break
    return name + ".json"

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    json_files = list(Path(INPUT_DIR).glob("*.json"))
    
    if not json_files:
        print(f"在 {INPUT_DIR} 中未找到JSON文件")
        return
    
    print(f"找到 {len(json_files)} 个JSON文件")
    
    for input_file in json_files:
        output_filename = remove_suffix(input_file.name)
        output_file = os.path.join(OUTPUT_DIR, output_filename)
        transform_file(input_file, output_file)
    
    print("\n所有文件转换完成!")

if __name__ == "__main__":
    main()