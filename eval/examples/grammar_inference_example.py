#!/usr/bin/env python3
"""BNF语法约束推理示例脚本。"""

import os
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.vllm_client import VLLMClient
from src.grammar_utils import get_grammar_path_for_template


def example_with_manual_grammar():
    """示例1：手动指定语法文件"""
    print("=" * 60)
    print("示例1：手动指定语法文件")
    print("=" * 60)
    
    grammar_path = str(project_root / "grammars" / "lora.bnf")
    
    client = VLLMClient(
        model_path="/path/to/your/model",
        grammar_path=grammar_path,
        temperature=0.0,
        max_tokens=512,
    )
    
    prompt = """# Instruct
Your task is to analyze a given question, construct a causal graph (DAG) that captures the causal relationships between key variables and events, and then perform step-by-step reasoning following the causal structure to arrive at the correct answer.

# Question
Janet's ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins for her friends every day with four eggs. She sells the remainder at the farmers' market daily for $2 per fresh duck egg. How much in dollars does she make every day at the farmers' market?
"""
    
    print(f"语法文件: {grammar_path}")
    print(f"提示词: {prompt[:100]}...")
    print("\n注意：此示例需要实际的模型路径才能运行")
    print("输出将严格遵循lora.bnf定义的格式")


def example_with_auto_grammar():
    """示例2：自动匹配语法文件"""
    print("\n" + "=" * 60)
    print("示例2：自动匹配语法文件")
    print("=" * 60)
    
    template_path = "prompts/eval_lora_template.txt"
    grammar_path = get_grammar_path_for_template(template_path)
    
    print(f"模板文件: {template_path}")
    print(f"自动匹配的语法文件: {grammar_path}")
    
    if grammar_path:
        client = VLLMClient(
            model_path="/path/to/your/model",
            grammar_path=grammar_path,
            temperature=0.0,
            max_tokens=512,
        )
        print("客户端创建成功，grammar已加载")


def example_batch_inference():
    """示例3：批量推理"""
    print("\n" + "=" * 60)
    print("示例3：批量推理")
    print("=" * 60)
    
    grammar_path = str(project_root / "grammars" / "zero_shot.bnf")
    
    client = VLLMClient(
        model_path="/path/to/your/model",
        grammar_path=grammar_path,
        temperature=0.0,
        max_tokens=256,
    )
    
    prompts = [
        "Question 1: What is 2 + 2?",
        "Question 2: What is 5 * 3?",
        "Question 3: What is 10 - 7?",
    ]
    
    print(f"语法文件: {grammar_path}")
    print(f"批量提示词数量: {len(prompts)}")
    print("\n注意：此示例需要实际的模型路径才能运行")
    print("所有输出将严格遵循zero_shot.bnf定义的格式")


def example_with_config():
    """示例4：使用配置文件"""
    print("\n" + "=" * 60)
    print("示例4：使用配置文件")
    print("=" * 60)
    
    print("在config.yaml中添加以下配置:")
    print("""
prompt:
  default_template: "prompts/eval_lora_template.txt"
  grammar_path: "grammars/lora.bnf"
""")
    
    print("\n然后运行:")
    print("python src/evaluate.py --config configs/config.yaml")


def main():
    """主函数"""
    print("\n" + "=" * 60)
    print("BNF语法约束推理示例")
    print("=" * 60)
    
    example_with_manual_grammar()
    example_with_auto_grammar()
    example_batch_inference()
    example_with_config()
    
    print("\n" + "=" * 60)
    print("示例展示完成")
    print("=" * 60)
    print("\n要实际运行推理，请：")
    print("1. 安装依赖: pip install -r requirements.txt")
    print("2. 准备模型路径")
    print("3. 修改示例中的model_path参数")
    print("4. 运行推理脚本")


if __name__ == "__main__":
    main()
