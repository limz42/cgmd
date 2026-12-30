"""
将DPO数据中的chosen和rejected拆分成两个独立的DAG文件
"""
import json
import os

# 配置参数
INPUT_FILE = "./data-generate/data/output/GSM8K/dpo_build/dpo_sample_10.json"
OUTPUT_DIR = "./data-generate/data/output/GSM8K/dpo_build"
CHOSEN_FILE = os.path.join(OUTPUT_DIR, "dag_chosen.json")
REJECTED_FILE = os.path.join(OUTPUT_DIR, "dag_rejected.json")

def load_json_file(file_path):
    """加载JSON文件"""
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def save_json_file(data, file_path):
    """保存数据到JSON文件"""
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

def split_chosen_rejected(data):
    """将chosen和rejected拆分成两个独立的数据集"""
    chosen_data = []
    rejected_data = []
    
    for item in data:
        chosen_item = {
            "prompt": item.get("prompt", ""),
            "dag": item.get("chosen", ""),
            "question": item.get("question", ""),
            "gold_answer": item.get("gold_answer", "")
        }
        chosen_data.append(chosen_item)
        
        rejected_item = {
            "prompt": item.get("prompt", ""),
            "dag": item.get("rejected", ""),
            "question": item.get("question", ""),
            "gold_answer": item.get("gold_answer", "")
        }
        rejected_data.append(rejected_item)
    
    return chosen_data, rejected_data

def main():
    print(f"正在读取文件: {INPUT_FILE}")
    data = load_json_file(INPUT_FILE)
    print(f"总样本数: {len(data)}")
    
    print("拆分chosen和rejected数据...")
    chosen_data, rejected_data = split_chosen_rejected(data)
    
    print(f"保存chosen数据到: {CHOSEN_FILE}")
    save_json_file(chosen_data, CHOSEN_FILE)
    print(f"已保存 {len(chosen_data)} 个chosen样本")
    
    print(f"保存rejected数据到: {REJECTED_FILE}")
    save_json_file(rejected_data, REJECTED_FILE)
    print(f"已保存 {len(rejected_data)} 个rejected样本")
    
    print("\n示例 - chosen数据第一个样本:")
    print(f"Question: {chosen_data[0]['question'][:80]}...")
    print(f"DAG: {chosen_data[0]['dag'][:100]}...")
    
    print("\n示例 - rejected数据第一个样本:")
    print(f"Question: {rejected_data[0]['question'][:80]}...")
    print(f"DAG: {rejected_data[0]['dag'][:100]}...")

if __name__ == "__main__":
    main()
