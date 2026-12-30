#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模型推理模块：加载训练好的模型和适配器，执行推理
支持批量处理和进度输出
"""

import json
import logging
import os
import torch
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


def load_model_for_inference(
    base_model_path: str,
    adapter_path: str,
    load_in_4bit: bool = True,
    device_map: str = "auto",
) -> Tuple[Any, Any]:
    """
    加载基础模型和LoRA适配器用于推理

    Args:
        base_model_path: 基础模型路径
        adapter_path: 适配器路径
        load_in_4bit: 是否使用4bit量化
        device_map: 设备映射策略

    Returns:
        (model, tokenizer) 元组
    """
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    from peft import PeftModel

    logger.info(f"加载基础模型: {base_model_path}")
    logger.info(f"加载适配器: {adapter_path}")

    quantization_config = None
    if load_in_4bit:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )

    model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        quantization_config=quantization_config,
        device_map=device_map,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )

    model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(base_model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    logger.info("模型和适配器加载完成")
    return model, tokenizer


def load_prompt_template(prompt_path: str) -> str:
    """
    从文件加载提示词模板

    Args:
        prompt_path: 提示词模板文件路径

    Returns:
        提示词模板文本
    """
    with open(prompt_path, "r", encoding="utf-8") as f:
        return f.read().strip()


def format_test_prompt(
    question: str,
    prompt_template: str,
    dag: Optional[str] = None,
) -> str:
    """
    格式化测试提示词

    Args:
        question: 问题文本
        prompt_template: 提示词模板
        dag: DAG文本（可选，用于推理任务）

    Returns:
        格式化后的提示词
    """
    if dag:
        return prompt_template.format(question=question, dag=dag)
    return prompt_template.format(question=question)


def run_single_inference(
    model: Any,
    tokenizer: Any,
    prompt: str,
    max_new_tokens: int = 512,
    temperature: float = 0.7,
    top_p: float = 0.9,
    do_sample: bool = True,
) -> Dict[str, Any]:
    """
    执行单次推理

    Args:
        model: 模型实例
        tokenizer: 分词器实例
        prompt: 输入提示词
        max_new_tokens: 最大生成token数
        temperature: 温度参数
        top_p: top_p参数
        do_sample: 是否采样

    Returns:
        推理结果字典，包含生成的文本和元数据
    """
    messages = [{"role": "user", "content": prompt}]

    input_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = tokenizer(input_text, return_tensors="pt").to(model.device)

    if temperature <= 0:
        do_sample = False
        logger.debug(f"temperature={temperature} <= 0，自动设置do_sample=False使用贪婪解码")

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature if do_sample else None,
            top_p=top_p if do_sample else None,
            do_sample=do_sample,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    generated_text = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True,
    )

    return {
        "input_text": input_text,
        "generated_text": generated_text,
        "prompt_tokens": inputs["input_ids"].shape[1],
        "generated_tokens": outputs.shape[1] - inputs["input_ids"].shape[1],
    }


def run_inference(
    model: Any,
    tokenizer: Any,
    test_samples: List[Dict[str, Any]],
    prompt_template: str,
    task_type: str = "dag",
    max_new_tokens: int = 512,
    temperature: float = 0.7,
    top_p: float = 0.9,
    batch_size: int = 16,
    output_dir: Optional[str] = None,
    debug_log_dir: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    批量执行推理

    Args:
        model: 模型实例
        tokenizer: 分词器实例
        test_samples: 测试样本列表
        prompt_template: 提示词模板
        task_type: 任务类型，可选 "dag", "reasoning", "combined"
        max_new_tokens: 最大生成token数
        temperature: 温度参数
        top_p: top_p参数
        batch_size: 进度输出批次大小
        output_dir: 输出目录
        debug_log_dir: 调试日志目录

    Returns:
        推理结果列表
    """
    results = []
    total = len(test_samples)

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    if debug_log_dir:
        os.makedirs(debug_log_dir, exist_ok=True)
        debug_log_file = os.path.join(
            debug_log_dir,
            f"inference_debug_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jsonl"
        )
    else:
        debug_log_file = None

    for idx, sample in enumerate(test_samples, 1):
        question = sample.get("question", "")

        if task_type == "reasoning":
            dag = sample.get("positive", {}).get("dag", "")
            prompt = format_test_prompt(question, prompt_template, dag=dag)
        elif task_type == "combined":
            prompt = format_test_prompt(question, prompt_template)
        else:
            prompt = format_test_prompt(question, prompt_template)

        inference_result = run_single_inference(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
        )

        result = {
            "sample_id": idx,
            "question": question,
            "gold_answer": sample.get("gold_answer"),
            "gold_dag": sample.get("positive", {}).get("dag", ""),
            "gold_reasoning": sample.get("positive", {}).get("dag_reasoning", ""),
            "prompt": prompt,
            "model_output": inference_result["generated_text"],
            "prompt_tokens": inference_result["prompt_tokens"],
            "generated_tokens": inference_result["generated_tokens"],
        }

        results.append(result)

        if debug_log_file:
            debug_entry = {
                "sample_id": idx,
                "input_text": inference_result["input_text"],
                "output_text": inference_result["generated_text"],
                "timestamp": datetime.now().isoformat(),
            }
            with open(debug_log_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(debug_entry, ensure_ascii=False) + "\n")

        if idx % batch_size == 0:
            logger.info(f"推理进度: {idx}/{total} ({idx/total*100:.1f}%)")

            if output_dir:
                temp_output = os.path.join(output_dir, f"inference_progress_{idx}.json")
                with open(temp_output, "w", encoding="utf-8") as f:
                    json.dump(results, f, ensure_ascii=False, indent=2)

    logger.info(f"推理完成，共处理 {total} 个样本")
    return results


def run_multi_task_inference(
    model: Any,
    tokenizer: Any,
    test_samples: List[Dict[str, Any]],
    prompt_templates: Dict[str, str],
    max_new_tokens: int = 512,
    temperature: float = 0.7,
    top_p: float = 0.9,
    batch_size: int = 16,
    output_dir: Optional[str] = None,
    debug_log_dir: Optional[str] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    """
    执行多任务推理

    Args:
        model: 模型实例
        tokenizer: 分词器实例
        test_samples: 测试样本列表
        prompt_templates: 各任务的提示词模板字典
        max_new_tokens: 最大生成token数
        temperature: 温度参数
        top_p: top_p参数
        batch_size: 进度输出批次大小
        output_dir: 输出目录
        debug_log_dir: 调试日志目录

    Returns:
        各任务的推理结果字典
    """
    all_results = {}

    if "dag" in prompt_templates:
        logger.info("执行DAG任务推理...")
        dag_results = run_inference(
            model=model,
            tokenizer=tokenizer,
            test_samples=test_samples,
            prompt_template=prompt_templates["dag"],
            task_type="dag",
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            batch_size=batch_size,
            output_dir=output_dir,
            debug_log_dir=debug_log_dir,
        )
        all_results["dag"] = dag_results

    if "reasoning" in prompt_templates:
        logger.info("执行推理任务...")
        reasoning_results = run_inference(
            model=model,
            tokenizer=tokenizer,
            test_samples=test_samples,
            prompt_template=prompt_templates["reasoning"],
            task_type="reasoning",
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            batch_size=batch_size,
            output_dir=output_dir,
            debug_log_dir=debug_log_dir,
        )
        all_results["reasoning"] = reasoning_results

    if "combined" in prompt_templates:
        logger.info("执行组合任务推理...")
        combined_results = run_inference(
            model=model,
            tokenizer=tokenizer,
            test_samples=test_samples,
            prompt_template=prompt_templates["combined"],
            task_type="combined",
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            batch_size=batch_size,
            output_dir=output_dir,
            debug_log_dir=debug_log_dir,
        )
        all_results["combined"] = combined_results

    return all_results
