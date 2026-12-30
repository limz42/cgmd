#!/usr/bin/env python3
"""测试run_multi.sh中语法约束功能的脚本。"""

import os
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.grammar_utils import get_grammar_path_for_template, list_available_grammars


def test_grammar_matching():
    """测试模板到语法的映射"""
    print("=" * 60)
    print("测试语法约束功能")
    print("=" * 60)
    
    print("\n1. 列出所有可用的语法文件:")
    grammars = list_available_grammars()
    for name, path in grammars.items():
        print(f"  - {name}: {path}")
    
    print("\n2. 测试multi_test_config.yaml中的模板映射:")
    test_templates = [
        "eval_lora_template.txt",
        "generation_template.txt",
        "eval_zero_shot_template.txt",
        "eval_one_shot_template.txt",
    ]
    
    for template in test_templates:
        grammar_path = get_grammar_path_for_template(template)
        if grammar_path:
            print(f"  ✓ {template} -> {grammar_path}")
        else:
            print(f"  ✗ {template} -> 无匹配")
    
    print("\n3. 模拟run_multi.sh中的语法约束逻辑:")
    scenarios = [
        {"name": "lora_eval_lora", "template": "eval_lora_template.txt"},
        {"name": "no_lora_generation", "template": "generation_template.txt"},
        {"name": "no_lora_zero_shot", "template": "eval_zero_shot_template.txt"},
        {"name": "no_lora_one_shot", "template": "eval_one_shot_template.txt"},
    ]
    
    for scenario in scenarios:
        print(f"\n场景: {scenario['name']}")
        print(f"  模板: {scenario['template']}")
        grammar_path = get_grammar_path_for_template(scenario['template'])
        if grammar_path:
            print(f"  语法文件: {grammar_path}")
            print(f"  命令参数: --grammar {grammar_path}")
        else:
            print(f"  语法文件: 无匹配")
            print(f"  命令参数: (不使用语法约束)")


def test_bnf_file_content():
    """测试BNF文件内容"""
    print("\n" + "=" * 60)
    print("测试BNF文件内容")
    print("=" * 60)
    
    grammar_dir = project_root / "grammars"
    bnf_files = [
        "zero_shot.bnf",
        "lora.bnf",
        "one_shot.bnf",
        "generation.bnf",
    ]
    
    for bnf_file in bnf_files:
        filepath = grammar_dir / bnf_file
        if filepath.exists():
            print(f"\n{bnf_file}:")
            with open(filepath, 'r', encoding='utf-8') as f:
                content = f.read()
            lines = content.strip().split('\n')
            for line in lines[:3]:  # 只显示前3行
                print(f"  {line}")
            if len(lines) > 3:
                print(f"  ... ({len(lines) - 3} more lines)")


def main():
    """主函数"""
    print("\n" + "=" * 60)
    print("run_multi.sh语法约束功能测试")
    print("=" * 60)
    
    test_grammar_matching()
    test_bnf_file_content()
    
    print("\n" + "=" * 60)
    print("测试完成")
    print("=" * 60)
    print("\n在实际运行run_multi.sh时，将会：")
    print("1. 自动为每个模板匹配对应的BNF语法文件")
    print("2. 在日志中显示使用的语法文件")
    print("3. 在评估脚本中应用语法约束")
    print("4. 在测试报告中记录语法文件信息")


if __name__ == "__main__":
    main()
