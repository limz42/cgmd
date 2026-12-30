#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试脚本：使用训练好的LoRA适配器进行推理测试
测试训练后模型在因果图推理任务上的表现
"""

import os
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

# ==================== 配置区域 ====================
# 模型配置
BASE_MODEL_PATH = "/workspace/models/google/gemma-7b-it"
ADAPTER_PATH = "/workspace/legacy/unsloth_train/adapters/final"
DTYPE = "bfloat16"
DEVICE_MAP = "auto"

# 推理配置
MAX_NEW_TOKENS = 512
TEMPERATURE = 0.7
TOP_P = 0.9
DO_SAMPLE = True

# Prompt配置
PROMPT_FILE = "prompts/combined_prompt.md"

# 输出配置
DEBUG_LOG_DIR = "logs/test_debug"
OUTPUT_DIR = "outputs/test_results"

# 测试样本
TEST_QUESTION = "Hannah is making banana bread. She needs to use 3 cups of flour for every cup of banana mush. It takes 4 bananas to make one cup of mush. If Hannah uses 20 bananas, how many cups of flour should she use?"

# ==================================================


def setup_logging(debug_log_dir: str) -> logging.Logger:
    """
    设置日志记录器
    
    Args:
        debug_log_dir: 调试日志目录
        
    Returns:
        配置好的日志记录器
    """
    os.makedirs(debug_log_dir, exist_ok=True)
    
    logger = logging.getLogger(__name__)
    logger.setLevel(logging.INFO)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(debug_log_dir, f"test_{timestamp}.log")
    
    file_handler = logging.FileHandler(log_file, encoding='utf-8')
    file_handler.setLevel(logging.INFO)
    
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)
    
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return logger


def load_prompt_template(prompt_file: str) -> str:
    """
    加载prompt模板
    
    Args:
        prompt_file: prompt模板文件路径
        
    Returns:
        prompt模板字符串
    """
    script_dir = Path(__file__).parent
    prompt_path = script_dir / prompt_file
    
    if not prompt_path.exists():
        raise FileNotFoundError(f"Prompt文件不存在: {prompt_path}")
    
    with open(prompt_path, 'r', encoding='utf-8') as f:
        return f.read()


def format_prompt(template: str, question: str) -> str:
    """
    格式化prompt
    
    Args:
        template: prompt模板
        question: 问题文本
        
    Returns:
        格式化后的prompt
    """
    return template.format(question=question)


def load_model_and_tokenizer(
    base_model_path: str,
    adapter_path: str,
    dtype: str = "bfloat16",
    device_map: str = "auto"
) -> tuple:
    """
    加载模型和分词器
    
    Args:
        base_model_path: 基础模型路径
        adapter_path: LoRA适配器路径
        dtype: 数据类型
        device_map: 设备映射策略
        
    Returns:
        (模型, 分词器) 元组
    """
    torch_dtype = torch.bfloat16 if dtype == "bfloat16" else torch.float16
    
    print(f"正在加载基础模型: {base_model_path}")
    model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        torch_dtype=torch_dtype,
        device_map=device_map,
    )
    
    print(f"正在加载LoRA适配器: {adapter_path}")
    model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    
    print("正在加载分词器...")
    tokenizer = AutoTokenizer.from_pretrained(base_model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    return model, tokenizer


def generate_response(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 512,
    temperature: float = 0.7,
    top_p: float = 0.9,
    do_sample: bool = True
) -> str:
    """
    生成模型响应
    
    Args:
        model: 模型
        tokenizer: 分词器
        prompt: 输入prompt
        max_new_tokens: 最大生成token数
        temperature: 温度参数
        top_p: top_p参数
        do_sample: 是否采样
        
    Returns:
        生成的响应文本
    """
    messages = [{"role": "user", "content": prompt}]
    
    input_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    
    inputs = tokenizer(input_text, return_tensors="pt").to(model.device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature,
            top_p=top_p,
        )
    
    response = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True
    )
    
    return response


def save_test_result(
    output_dir: str,
    question: str,
    prompt: str,
    response: str,
    metadata: Optional[Dict[str, Any]] = None
) -> str:
    """
    保存测试结果
    
    Args:
        output_dir: 输出目录
        question: 问题文本
        prompt: 完整prompt
        response: 模型响应
        metadata: 额外元数据
        
    Returns:
        保存的文件路径
    """
    os.makedirs(output_dir, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = os.path.join(output_dir, f"test_result_{timestamp}.json")
    
    result = {
        "timestamp": timestamp,
        "question": question,
        "prompt": prompt,
        "response": response,
        "metadata": metadata or {}
    }
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    
    return output_file


def main():
    """主函数：执行测试流程"""
    logger = setup_logging(DEBUG_LOG_DIR)
    logger.info("="*80)
    logger.info("开始测试训练后的模型")
    logger.info("="*80)
    
    try:
        logger.info(f"基础模型路径: {BASE_MODEL_PATH}")
        logger.info(f"适配器路径: {ADAPTER_PATH}")
        
        prompt_template = load_prompt_template(PROMPT_FILE)
        logger.info(f"成功加载prompt模板: {PROMPT_FILE}")
        
        prompt = format_prompt(prompt_template, TEST_QUESTION)
        logger.info(f"测试问题: {TEST_QUESTION}")
        logger.info(f"完整prompt:\n{prompt}")
        
        model, tokenizer = load_model_and_tokenizer(
            BASE_MODEL_PATH,
            ADAPTER_PATH,
            DTYPE,
            DEVICE_MAP
        )
        logger.info("模型和分词器加载成功")
        
        logger.info("开始生成响应...")
        response = generate_response(
            model,
            tokenizer,
            prompt,
            MAX_NEW_TOKENS,
            TEMPERATURE,
            TOP_P,
            DO_SAMPLE
        )
        
        logger.info("="*80)
        logger.info("模型响应:")
        logger.info("="*80)
        print(response)
        logger.info("="*80)
        
        metadata = {
            "base_model": BASE_MODEL_PATH,
            "adapter_path": ADAPTER_PATH,
            "max_new_tokens": MAX_NEW_TOKENS,
            "temperature": TEMPERATURE,
            "top_p": TOP_P,
            "do_sample": DO_SAMPLE
        }
        
        output_file = save_test_result(
            OUTPUT_DIR,
            TEST_QUESTION,
            prompt,
            response,
            metadata
        )
        logger.info(f"测试结果已保存到: {output_file}")
        
        logger.info("="*80)
        logger.info("测试完成")
        logger.info("="*80)
        
    except Exception as e:
        logger.error(f"测试过程中发生错误: {str(e)}", exc_info=True)
        raise


if __name__ == "__main__":
    main()
