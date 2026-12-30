#!/usr/bin/env python3
"""测试BNF语法约束功能的脚本。"""

import os
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.grammar_utils import get_grammar_path_for_template, list_available_grammars


def test_grammar_utils():
    """测试语法工具函数"""
    print("=" * 60)
    print("测试语法工具模块")
    print("=" * 60)
    
    print("\n1. 列出所有可用的语法文件:")
    grammars = list_available_grammars()
    for name, path in grammars.items():
        print(f"  - {name}: {path}")
    
    print("\n2. 测试模板到语法的映射:")
    test_templates = [
        "eval_zero_shot_template.txt",
        "eval_lora_template.txt",
        "eval_one_shot_template.txt",
        "generation_template.txt",
        "unknown_template.txt",
    ]
    
    for template in test_templates:
        grammar_path = get_grammar_path_for_template(template)
        print(f"  {template} -> {grammar_path if grammar_path else '无匹配'}")


def test_grammar_files():
    """测试语法文件是否存在且格式正确"""
    print("\n" + "=" * 60)
    print("测试语法文件")
    print("=" * 60)
    
    grammar_dir = project_root / "grammars"
    if not grammar_dir.exists():
        print(f"错误: 语法目录不存在: {grammar_dir}")
        return
    
    expected_files = [
        "zero_shot.bnf",
        "lora.bnf",
        "one_shot.bnf",
        "generation.bnf",
    ]
    
    print("\n检查语法文件:")
    for filename in expected_files:
        filepath = grammar_dir / filename
        if filepath.exists():
            with open(filepath, 'r', encoding='utf-8') as f:
                content = f.read()
            lines = content.strip().split('\n')
            print(f"  ✓ {filename} ({len(lines)} 行)")
            print(f"    预览: {lines[0] if lines else '空文件'}")
        else:
            print(f"  ✗ {filename} (不存在)")


def test_vllm_client_grammar():
    """测试VLLMClient的grammar参数"""
    print("\n" + "=" * 60)
    print("测试VLLMClient的grammar支持")
    print("=" * 60)
    
    try:
        from src.vllm_client import VLLMClient
        
        print("\n1. 测试创建带grammar参数的客户端:")
        grammar_path = str(project_root / "grammars" / "lora.bnf")
        
        if os.path.exists(grammar_path):
            client = VLLMClient(
                model_path="/dummy/path",
                grammar_path=grammar_path
            )
            print(f"  ✓ 客户端创建成功")
            print(f"  Grammar路径: {client.grammar_path}")
            
            info = client.get_model_info()
            print(f"  模型信息中的grammar_path: {info.get('grammar_path')}")
        else:
            print(f"  ✗ 语法文件不存在: {grammar_path}")
        
        print("\n2. 测试创建不带grammar参数的客户端:")
        client_no_grammar = VLLMClient(
            model_path="/dummy/path"
        )
        print(f"  ✓ 客户端创建成功")
        print(f"  Grammar路径: {client_no_grammar.grammar_path}")
        
    except Exception as e:
        print(f"  ✗ 测试失败: {e}")


def main():
    """主测试函数"""
    print("\n" + "=" * 60)
    print("BNF语法约束功能测试")
    print("=" * 60)
    
    test_grammar_utils()
    test_grammar_files()
    test_vllm_client_grammar()
    
    print("\n" + "=" * 60)
    print("测试完成")
    print("=" * 60)


if __name__ == "__main__":
    main()
