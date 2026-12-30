#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
验证 Flash Attention 是否正确安装并可用
"""

import sys

def verify_flash_attention():
    """验证 Flash Attention 安装"""
    
    print("=" * 70)
    print("Flash Attention 安装验证")
    print("=" * 70)
    
    print("\n【1. 检查 flash-attn 包】")
    try:
        import flash_attn
        print(f"✓ flash-attn 已安装")
        print(f"  版本: {flash_attn.__version__}")
        
        print("\n【2. 检查关键函数】")
        from flash_attn import flash_attn_func, flash_attn_qkvpacked_func
        print(f"✓ flash_attn_func 可用")
        print(f"✓ flash_attn_qkvpacked_func 可用")
        
        print("\n【3. 测试基本功能】")
        import torch
        batch_size = 2
        seqlen = 128
        nheads = 8
        headdim = 64
        
        q = torch.randn(batch_size, seqlen, nheads, headdim, dtype=torch.float16, device='cuda')
        k = torch.randn(batch_size, seqlen, nheads, headdim, dtype=torch.float16, device='cuda')
        v = torch.randn(batch_size, seqlen, nheads, headdim, dtype=torch.float16, device='cuda')
        
        output = flash_attn_func(q, k, v)
        print(f"✓ Flash Attention 功能测试通过")
        print(f"  输入形状: {q.shape}")
        print(f"  输出形状: {output.shape}")
        
        print("\n【4. 测试与 transformers 集成】")
        from transformers import AutoConfig
        import yaml
        
        with open("config/config.yaml", 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        
        model_name = config.get('model', {}).get('model_name')
        model_config = AutoConfig.from_pretrained(model_name)
        model_config._attn_implementation = "flash_attention_2"
        
        print(f"✓ 可以设置 _attn_implementation = flash_attention_2")
        
        print("\n" + "=" * 70)
        print("✓✓✓ Flash Attention 2 安装成功并可用！")
        print("=" * 70)
        
        return True
        
    except ImportError as e:
        print(f"✗ flash-attn 未安装: {e}")
        print("\n请运行以下命令安装:")
        print("  pip install flash-attn")
        return False
    except Exception as e:
        print(f"✗ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = verify_flash_attention()
    sys.exit(0 if success else 1)
