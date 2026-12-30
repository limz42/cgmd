#!/usr/bin/env python3
"""
使用标准方式加载 Qwen3.5-9B 模型的测试脚本。
支持 transformers 和 vLLM 两种加载方式。
"""

import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

# ==================== 配置区域 ====================
MODEL_PATH = "/workspace/models/Qwen/Qwen3.5-9B/"
DEVICE = "cuda"
DTYPE = "auto"
TRUST_REMOTE_CODE = True
MAX_NEW_TOKENS = 100
TEMPERATURE = 0.0
CUDA_VISIBLE_DEVICES = "1"
TENSOR_PARALLEL_SIZE = 1
GPU_MEMORY_UTILIZATION = 0.3
QUANTIZATION = "none"
# ================================================


def load_with_transformers():
    """
    使用 transformers 标准方式加载模型（单卡）
    
    Returns:
        tuple: (model, tokenizer)
    """
    print("=" * 60)
    print("使用 transformers 标准方式加载模型（单卡）")
    print("=" * 60)
    
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import torch
    import os
    
    os.environ["CUDA_VISIBLE_DEVICES"] = CUDA_VISIBLE_DEVICES
    
    print(f"\n模型路径: {MODEL_PATH}")
    print(f"设备: {DEVICE}")
    print(f"数据类型: {DTYPE}")
    print(f"信任远程代码: {TRUST_REMOTE_CODE}")
    print(f"CUDA设备: {CUDA_VISIBLE_DEVICES}")
    print(f"量化方式: {QUANTIZATION}")
    
    print("\n正在加载 tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH,
        trust_remote_code=TRUST_REMOTE_CODE,
    )
    print("✓ Tokenizer 加载完成")
    
    print("\n正在加载模型...")
    
    model_kwargs = {
        "trust_remote_code": TRUST_REMOTE_CODE,
        "device_map": DEVICE,
        "torch_dtype": DTYPE,
    }
    
    print("不使用量化...")
    
    model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, **model_kwargs)
    print("✓ 模型加载完成")
    
    model.eval()
    
    return model, tokenizer


def test_generation_transformers(model, tokenizer):
    """
    测试 transformers 模型的生成能力
    
    Args:
        model: 加载的模型
        tokenizer: 加载的 tokenizer
    """
    print("\n" + "=" * 60)
    print("测试 transformers 模型生成")
    print("=" * 60)
    
    import torch
    
    test_prompt = "Hello, how are you?"
    print(f"\n输入提示词: {test_prompt}")
    
    inputs = tokenizer(test_prompt, return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            temperature=TEMPERATURE,
            do_sample=TEMPERATURE > 0,
        )
    
    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print(f"生成结果: {generated_text}")
    print("✓ 生成测试完成")


def load_with_vllm():
    """
    使用 vLLM 方式加载模型（单卡），支持量化
    
    Returns:
        LLM: vLLM 模型实例
    """
    print("\n" + "=" * 60)
    print("使用 vLLM 方式加载模型（单卡）")
    print("=" * 60)
    
    from vllm import LLM
    import os
    
    os.environ["CUDA_VISIBLE_DEVICES"] = CUDA_VISIBLE_DEVICES
    
    print(f"\n模型路径: {MODEL_PATH}")
    print(f"数据类型: {DTYPE}")
    print(f"信任远程代码: {TRUST_REMOTE_CODE}")
    print(f"CUDA设备: {CUDA_VISIBLE_DEVICES}")
    print(f"张量并行大小: {TENSOR_PARALLEL_SIZE}")
    print(f"GPU内存利用率: {GPU_MEMORY_UTILIZATION}")
    print(f"量化方式: {QUANTIZATION}")
    
    print("\n正在加载模型...")
    
    llm_kwargs = {
        "model": MODEL_PATH,
        "trust_remote_code": TRUST_REMOTE_CODE,
        "tensor_parallel_size": TENSOR_PARALLEL_SIZE,
        "gpu_memory_utilization": GPU_MEMORY_UTILIZATION,
    }
    
    if QUANTIZATION == "fp8":
        print("使用 FP8 量化...")
        llm_kwargs["quantization"] = "fp8"
        llm_kwargs["dtype"] = "bfloat16"
    elif QUANTIZATION == "awq":
        print("使用 AWQ 量化...")
        llm_kwargs["quantization"] = "awq"
        llm_kwargs["dtype"] = "half"
    elif QUANTIZATION == "gptq":
        print("使用 GPTQ 量化...")
        llm_kwargs["quantization"] = "gptq"
        llm_kwargs["dtype"] = "half"
    elif QUANTIZATION == "none":
        print("不使用量化...")
        llm_kwargs["dtype"] = DTYPE
    else:
        print(f"警告: 未知的量化方式 '{QUANTIZATION}'，使用默认配置...")
        llm_kwargs["dtype"] = DTYPE
    
    llm = LLM(**llm_kwargs)
    print("✓ 模型加载完成")
    
    return llm


def test_generation_vllm(llm):
    """
    测试 vLLM 模型的生成能力
    
    Args:
        llm: vLLM 模型实例
    """
    print("\n" + "=" * 60)
    print("测试 vLLM 模型生成")
    print("=" * 60)
    
    from vllm import SamplingParams
    
    test_prompt = "Hello, how are you?"
    print(f"\n输入提示词: {test_prompt}")
    
    sampling_params = SamplingParams(
        temperature=TEMPERATURE,
        max_tokens=MAX_NEW_TOKENS,
    )
    
    outputs = llm.generate([test_prompt], sampling_params)
    generated_text = outputs[0].outputs[0].text
    print(f"生成结果: {generated_text}")
    print("✓ 生成测试完成")


def get_model_info():
    """
    获取模型基本信息
    """
    print("\n" + "=" * 60)
    print("模型信息")
    print("=" * 60)
    
    from transformers import AutoConfig
    
    config = AutoConfig.from_pretrained(
        MODEL_PATH,
        trust_remote_code=TRUST_REMOTE_CODE,
    )
    
    print(f"\n模型类型: {config.model_type}")
    print(f"隐藏层大小: {getattr(config, 'hidden_size', 'N/A')}")
    print(f"层数: {getattr(config, 'num_hidden_layers', 'N/A')}")
    print(f"注意力头数: {getattr(config, 'num_attention_heads', 'N/A')}")
    print(f"词表大小: {getattr(config, 'vocab_size', 'N/A')}")
    
    if hasattr(config, 'max_position_embeddings'):
        print(f"最大位置编码: {config.max_position_embeddings}")


def main():
    """主函数"""
    print("\n" + "=" * 60)
    print("Qwen3.5-9B 模型加载测试")
    print("=" * 60)
    
    get_model_info()
    
    import argparse
    parser = argparse.ArgumentParser(description="加载 Qwen3.5-9B 模型")
    parser.add_argument(
        "--method",
        type=str,
        default="vllm",
        choices=["transformers", "vllm", "both"],
        help="加载方式: transformers, vllm, 或 both",
    )
    args = parser.parse_args()
    
    if args.method in ["transformers", "both"]:
        model, tokenizer = load_with_transformers()
        test_generation_transformers(model, tokenizer)
    
    if args.method in ["vllm", "both"]:
        llm = load_with_vllm()
        test_generation_vllm(llm)
    
    print("\n" + "=" * 60)
    print("测试完成")
    print("=" * 60)


if __name__ == "__main__":
    main()