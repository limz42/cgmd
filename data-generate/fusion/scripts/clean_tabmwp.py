#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
清理TabMWP.json中的dag和dag_reasoning字段
- dag字段格式统一为多行 [Causes] <causes> [Effect] <effect> \n\n
- dag_reasoning字段最后一行以 Final Answer: <gold_answer> 结尾
- 去除多余的*字符
- 选择题仅给出选项字母，不加括号，不重复选项内容
"""

import json
import re
import os
from typing import Optional, Dict, Any, List

# 配置
INPUT_FILE = "./data-generate/fusion/data/format/TabMWP.json"
OUTPUT_FILE = "./data-generate/fusion/data/format/TabMWP_cleaned.json"
BATCH_SIZE = 16  # 每处理一定数量保存一次


def clean_dag_field(dag: Optional[str]) -> Optional[str]:
    """
    清理dag字段，统一格式为多行 [Causes] <causes> [Effect] <effect> \n\n
    
    Args:
        dag: 原始dag字段内容
        
    Returns:
        清理后的dag字段内容
    """
    if dag is None or not dag.strip():
        return dag
    
    dag = dag.strip()
    
    # 去除markdown标题（如 ### Integrated Causal Graph）
    dag = re.sub(r'^###.*?\n+', '', dag)
    dag = re.sub(r'^##.*?\n+', '', dag)
    dag = re.sub(r'^###[^\n]*\n+', '', dag)
    
    # 去除其他说明性文字（如 "Based on the analysis..."）
    dag = re.sub(r'^Based on[^\n]*\n+', '', dag, flags=re.IGNORECASE)
    dag = re.sub(r'^Here is[^\n]*\n+', '', dag, flags=re.IGNORECASE)
    dag = re.sub(r'^\*+Problem Context:\*+\n.*?---\n+', '', dag, flags=re.DOTALL)
    dag = re.sub(r'^\*+Causal Chain:\*+\n+', '', dag)
    dag = re.sub(r'^\*+Corrected Logic Note:\*+\n.*?---\n+', '', dag, flags=re.DOTALL)
    dag = re.sub(r'^\*+Integrated Causal Graph:\*+\n+', '', dag)
    dag = re.sub(r'^Integrated Causal Graph:\n+', '', dag)
    
    # 去除加粗标记
    dag = dag.replace('**', '')
    
    # 去除 [Causes]: 和 [Effect]: 中的冒号，统一为 [Causes] 和 [Effect]
    dag = re.sub(r'\[Causes\]:', '[Causes]', dag)
    dag = re.sub(r'\[Effect\]:', '[Effect]', dag)
    
    # 处理多行格式的dag
    # 查找所有的 [Causes]...[Effect]... 对
    lines = []
    
    # 使用更精确的正则表达式
    # 匹配 [Causes] 后面的内容，直到遇到 [Effect]
    # 然后匹配 [Effect] 后面的内容，直到遇到下一个 [Causes] 或字符串结尾
    pattern = r'\[Causes\]\s*(.*?)\s*\[Effect\]\s*(.*?)(?=\[Causes\]|$)'
    matches = re.findall(pattern, dag, re.DOTALL)
    
    if matches:
        for causes, effect in matches:
            causes = causes.strip()
            effect = effect.strip()
            if causes and effect:
                # 处理effect中包含多个[Effect]的情况
                # 将多个[Effect]合并为一个，用空格分隔
                effect_parts = re.split(r'\[Effect\]', effect)
                effect_parts = [p.strip() for p in effect_parts if p.strip()]
                effect = ' '.join(effect_parts)
                lines.append(f"[Causes] {causes} [Effect] {effect}")
    
    if lines:
        # 每对之间用 \n\n 分隔
        return '\n\n'.join(lines) + '\n\n'
    
    # 如果没有匹配到标准格式，返回清理后的内容
    # 清理多余的空行
    dag = re.sub(r'\n{3,}', '\n\n', dag)
    return dag


def clean_dag_reasoning_field(dag_reasoning: Optional[str], gold_answer: Optional[str]) -> Optional[str]:
    """
    清理dag_reasoning字段
    - 去除markdown标题和加粗标记
    - 最后一行以 Final Answer: <gold_answer> 结尾
    - 选择题仅给出选项字母
    
    Args:
        dag_reasoning: 原始dag_reasoning字段内容
        gold_answer: 正确答案
        
    Returns:
        清理后的dag_reasoning字段内容
    """
    if dag_reasoning is None or not dag_reasoning.strip():
        return dag_reasoning
    
    # 去除markdown标题（如 ### Integrated Reasoning）
    dag_reasoning = re.sub(r'^###.*?\n+', '', dag_reasoning.strip())
    dag_reasoning = re.sub(r'^##.*?\n+', '', dag_reasoning)
    
    # 去除加粗标记
    dag_reasoning = dag_reasoning.replace('**', '')
    
    # 去除多余的 * 字符（但保留数学表达式中的 *）
    # 只去除行首或单独出现的 * 
    dag_reasoning = re.sub(r'^\*+\s*', '', dag_reasoning)
    dag_reasoning = re.sub(r'\n\*+\s*', '\n', dag_reasoning)
    
    # 去除原有的Final Answer行
    dag_reasoning = re.sub(r'\n*\*+Final Answer[\s:]*.*$', '', dag_reasoning, flags=re.IGNORECASE)
    dag_reasoning = re.sub(r'\n*Final Answer[\s:]*.*$', '', dag_reasoning, flags=re.IGNORECASE)
    dag_reasoning = re.sub(r'\n*\*+Conclusion[\s:]*.*$', '', dag_reasoning, flags=re.IGNORECASE)
    dag_reasoning = re.sub(r'\n*Step \d+:\s*Reasoning:', '\n', dag_reasoning)
    
    # 清理多余的空行
    dag_reasoning = re.sub(r'\n{3,}', '\n\n', dag_reasoning)
    dag_reasoning = dag_reasoning.strip()
    
    # 处理gold_answer
    if gold_answer:
        # 去除gold_answer中的括号和多余内容
        # 选择题答案：仅保留选项字母（如 A, B, C, D）
        gold_answer_clean = gold_answer.strip()
        
        # 如果gold_answer是选项字母（A, B, C, D等），去除括号
        if re.match(r'^\([A-D]\)$', gold_answer_clean):
            gold_answer_clean = gold_answer_clean[1]  # 提取字母
        elif re.match(r'^[A-D]$', gold_answer_clean):
            pass  # 已经是正确的格式
        elif re.match(r'^\([A-D]\)\s+', gold_answer_clean):
            # 如 "(A) shortage" -> "A"
            gold_answer_clean = gold_answer_clean[1]
        
        # 添加Final Answer行
        dag_reasoning = dag_reasoning + '\n\nFinal Answer: ' + gold_answer_clean
    
    return dag_reasoning


def process_item(item: Dict[str, Any]) -> Dict[str, Any]:
    """
    处理单个数据项，清理positive和negative中的dag和dag_reasoning字段
    
    Args:
        item: 单个数据项
        
    Returns:
        处理后的数据项
    """
    gold_answer = item.get('gold_answer')
    
    # 处理positive字段
    if 'positive' in item and item['positive']:
        positive = item['positive']
        if 'dag' in positive:
            positive['dag'] = clean_dag_field(positive['dag'])
        if 'dag_reasoning' in positive:
            positive['dag_reasoning'] = clean_dag_reasoning_field(positive['dag_reasoning'], gold_answer)
    
    # 处理negative字段
    if 'negative' in item and item['negative']:
        for neg_item in item['negative']:
            if 'dag' in neg_item:
                neg_item['dag'] = clean_dag_field(neg_item['dag'])
            if 'dag_reasoning' in neg_item:
                neg_item['dag_reasoning'] = clean_dag_reasoning_field(neg_item['dag_reasoning'], gold_answer)
    
    return item


def main():
    """
    主函数：读取JSON文件，清理dag和dag_reasoning字段，保存结果
    """
    print(f"开始处理文件: {INPUT_FILE}")
    
    # 读取输入文件
    with open(INPUT_FILE, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    total_count = len(data)
    print(f"总数据量: {total_count}")
    
    # 处理数据
    processed_data = []
    for i, item in enumerate(data):
        processed_item = process_item(item)
        processed_data.append(processed_item)
        
        # 输出进度
        if (i + 1) % BATCH_SIZE == 0 or (i + 1) == total_count:
            print(f"已处理: {i + 1}/{total_count}")
            # 批量保存
            with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
                json.dump(processed_data, f, ensure_ascii=False, indent=2)
    
    # 最终保存
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(processed_data, f, ensure_ascii=False, indent=2)
    
    print(f"处理完成，结果保存至: {OUTPUT_FILE}")
    
    # 统计信息
    stats = {
        "total_items": total_count,
        "input_file": INPUT_FILE,
        "output_file": OUTPUT_FILE
    }
    
    stats_file = OUTPUT_FILE.replace('.json', '_stats.json')
    with open(stats_file, 'w', encoding='utf-8') as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    
    print(f"统计信息保存至: {stats_file}")


if __name__ == "__main__":
    main()