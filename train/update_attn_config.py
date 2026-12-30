#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
修改配置文件中的注意力实现方式
"""

import yaml
import sys
from pathlib import Path

def update_attn_implementation(implementation: str):
    """
    更新配置文件中的 attn_implementation
    
    Args:
        implementation: 注意力实现方式 ("flash_attention_2", "sdpa", "eager")
    """
    config_path = Path("config/config.yaml")
    
    if not config_path.exists():
        print(f"✗ 配置文件不存在: {config_path}")
        return False
    
    valid_implementations = ["flash_attention_2", "sdpa", "eager"]
    if implementation not in valid_implementations:
        print(f"✗ 无效的注意力实现: {implementation}")
        print(f"  有效选项: {', '.join(valid_implementations)}")
        return False
    
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    old_value = config.get('model', {}).get('attn_implementation')
    config['model']['attn_implementation'] = implementation
    
    with open(config_path, 'w', encoding='utf-8') as f:
        yaml.dump(config, f, default_flow_style=False, allow_unicode=True, sort_keys=False)
    
    print(f"✓ 已更新配置文件")
    print(f"  旧值: {old_value}")
    print(f"  新值: {implementation}")
    
    return True

def show_recommendations():
    """显示推荐配置"""
    print("\n" + "=" * 70)
    print("注意力实现方式推荐")
    print("=" * 70)
    
    print("\n【flash_attention_2】")
    print("  性能: ⭐⭐⭐⭐⭐ (最快)")
    print("  内存: ⭐⭐⭐⭐⭐ (最省)")
    print("  要求: 需要 flash-attn 包 + GPU 计算能力 ≥ 8.0")
    print("  适用: 大规模训练，追求极致性能")
    
    print("\n【sdpa】(Scaled Dot Product Attention)")
    print("  性能: ⭐⭐⭐⭐")
    print("  内存: ⭐⭐⭐⭐")
    print("  要求: PyTorch 2.0+ (已内置)")
    print("  适用: 推荐！无需额外安装，性能优秀")
    
    print("\n【eager】")
    print("  性能: ⭐⭐⭐")
    print("  内存: ⭐⭐⭐")
    print("  要求: 无特殊要求")
    print("  适用: 调试、兼容性要求高的场景")
    
    print("\n" + "=" * 70)

if __name__ == "__main__":
    if len(sys.argv) > 1:
        implementation = sys.argv[1]
        update_attn_implementation(implementation)
    else:
        show_recommendations()
        print("\n使用方法:")
        print("  python update_attn_config.py <implementation>")
        print("\n示例:")
        print("  python update_attn_config.py sdpa")
        print("  python update_attn_config.py flash_attention_2")
        print("  python update_attn_config.py eager")
