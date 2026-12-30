"""
从JSON文件中随机抽取指定数量的样本
"""
import json
import random
import os

# 配置参数
INPUT_FILE = "./data-generate/data/output/GSM8K/dpo_build/dpo_final.json"
OUTPUT_FILE = "./data-generate/data/output/GSM8K/dpo_build/dpo_sample_10.json"
SAMPLE_SIZE = 10
RANDOM_SEED = 42

def load_json_file(file_path):
    """加载JSON文件"""
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def save_json_file(data, file_path):
    """保存数据到JSON文件"""
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

def random_sample(data, sample_size, seed=None):
    """随机抽取样本"""
    if seed is not None:
        random.seed(seed)
    
    if len(data) <= sample_size:
        return data
    
    return random.sample(data, sample_size)

def main():
    print(f"正在读取文件: {INPUT_FILE}")
    data = load_json_file(INPUT_FILE)
    print(f"总样本数: {len(data)}")
    
    print(f"随机抽取 {SAMPLE_SIZE} 个样本...")
    sampled_data = random_sample(data, SAMPLE_SIZE, RANDOM_SEED)
    
    print(f"保存到文件: {OUTPUT_FILE}")
    save_json_file(sampled_data, OUTPUT_FILE)
    print(f"完成! 已保存 {len(sampled_data)} 个样本")
    
    print("\n抽取的样本索引:")
    for i, item in enumerate(sampled_data, 1):
        print(f"{i}. Question: {item['question'][:80]}...")
        print(f"   Gold Answer: {item['gold_answer']}")

if __name__ == "__main__":
    main()
