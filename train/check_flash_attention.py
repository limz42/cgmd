#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
检查 Flash Attention 配置和依赖
"""

import sys

def check_flash_attention():
    """检查 Flash Attention 的完整状态"""
    
    print("=" * 70)
    print("Flash Attention 完整检查报告")
    print("=" * 70)
    
    print("\n【1. 配置文件检查】")
    print("-" * 70)
    import yaml
    with open("config/config.yaml", 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    attn_impl = config.get('model', {}).get('attn_implementation')
    print(f"配置文件中的 attn_implementation: {attn_impl}")
    
    if attn_impl == "flash_attention_2":
        print("✓ 配置正确设置为 flash_attention_2")
    else:
        print(f"⚠ 配置为 {attn_impl}，不是 flash_attention_2")
    
    print("\n【2. flash-attn 包检查】")
    print("-" * 70)
    try:
        import flash_attn
        print(f"✓ flash-attn 已安装")
        print(f"  版本: {flash_attn.__version__}")
        flash_installed = True
    except ImportError as e:
        print(f"✗ flash-attn 未安装")
        print(f"  错误: {e}")
        flash_installed = False
    
    print("\n【3. CUDA 环境检查】")
    print("-" * 70)
    import torch
    print(f"CUDA 可用: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA 版本: {torch.version.cuda}")
        print(f"GPU 数量: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
            cap = torch.cuda.get_device_capability(i)
            print(f"    计算能力: {cap[0]}.{cap[1]}")
    
    print("\n【4. transformers 版本检查】")
    print("-" * 70)
    import transformers
    print(f"transformers 版本: {transformers.__version__}")
    
    print("\n【5. 模型兼容性检查】")
    print("-" * 70)
    from transformers import AutoConfig
    model_name = config.get('model', {}).get('model_name')
    print(f"模型路径: {model_name}")
    
    try:
        model_config = AutoConfig.from_pretrained(model_name)
        print(f"模型类型: {model_config.model_type}")
        print(f"默认注意力实现: {model_config._attn_implementation}")
    except Exception as e:
        print(f"✗ 无法加载模型配置: {e}")
    
    print("\n【6. Flash Attention 2 要求检查】")
    print("-" * 70)
    requirements = {
        "flash-attn 包": flash_installed,
        "CUDA 可用": torch.cuda.is_available(),
        "GPU 计算能力 >= 8.0": False
    }
    
    if torch.cuda.is_available():
        cap = torch.cuda.get_device_capability(0)
        requirements["GPU 计算能力 >= 8.0"] = cap[0] >= 8
    
    for req, status in requirements.items():
        symbol = "✓" if status else "✗"
        print(f"{symbol} {req}: {status}")
    
    all_met = all(requirements.values())
    
    print("\n【7. 结论】")
    print("-" * 70)
    if all_met:
        print("✓ 所有条件满足，Flash Attention 2 可以正常使用")
    else:
        print("✗ 存在不满足的条件，Flash Attention 2 无法使用")
        
        if not flash_installed:
            print("\n【解决方案】")
            print("1. 安装 flash-attn:")
            print("   pip install flash-attn --no-build-isolation")
            print("   或使用预编译版本:")
            print("   pip install flash-attn")
        
        if torch.cuda.is_available():
            cap = torch.cuda.get_device_capability(0)
            if cap[0] < 8:
                print(f"\n⚠ GPU 计算能力 {cap[0]}.{cap[1]} < 8.0")
                print("  Flash Attention 2 需要 Ampere 或更新架构 (计算能力 >= 8.0)")
                print("  建议: 使用 sdpa 或 eager 作为替代")
    
    print("\n【8. 推荐配置】")
    print("-" * 70)
    if all_met:
        print("保持当前配置: attn_implementation: 'flash_attention_2'")
    else:
        print("修改配置文件为以下之一:")
        print("  - attn_implementation: 'sdpa'  # 推荐，性能较好")
        print("  - attn_implementation: 'eager'  # 兼容性最好")
    
    print("\n" + "=" * 70)
    
    return all_met

if __name__ == "__main__":
    success = check_flash_attention()
    sys.exit(0 if success else 1)
