#!/usr/bin/env python3
"""测试vLLM structured_outputs修复的脚本。"""

import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))


def test_structured_outputs():
    """测试structured_outputs参数"""
    print("=" * 60)
    print("测试structured_outputs参数")
    print("=" * 60)
    
    try:
        from vllm import SamplingParams
        
        grammar_str = """
root ::= "Answer: " [0-9]+
"""
        
        sampling_params = SamplingParams(
            temperature=0.0,
            max_tokens=100,
            structured_outputs={"grammar": grammar_str}
        )
        
        print("✓ SamplingParams创建成功")
        print(f"  Temperature: {sampling_params.temperature}")
        print(f"  Max tokens: {sampling_params.max_tokens}")
        print(f"  Structured outputs: {sampling_params.structured_outputs}")
        
        return True
    except Exception as e:
        print(f"✗ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_vllm_client_grammar_loading():
    """测试VLLMClient语法文件加载"""
    print("\n" + "=" * 60)
    print("测试VLLMClient语法文件加载")
    print("=" * 60)
    
    from src.vllm_client import VLLMClient
    
    grammar_path = str(project_root / "grammars" / "lora.bnf")
    
    print(f"语法文件: {grammar_path}")
    
    client = VLLMClient(
        model_path="/dummy/path",
        grammar_path=grammar_path
    )
    
    # 手动调用_load_grammar测试加载
    client._load_grammar(grammar_path)
    
    print(f"✓ VLLMClient创建成功")
    print(f"  Grammar路径: {client.grammar_path}")
    print(f"  Grammar已加载: {client._grammar is not None}")
    
    if client._grammar:
        print(f"  Grammar内容预览: {client._grammar[:100]}...")
        return True
    else:
        print(f"  ✗ Grammar未加载")
        return False


def test_grammar_file_exists():
    """测试语法文件是否存在"""
    print("\n" + "=" * 60)
    print("测试语法文件存在性")
    print("=" * 60)
    
    grammar_dir = project_root / "grammars"
    bnf_files = [
        "zero_shot.bnf",
        "lora.bnf",
        "one_shot.bnf",
        "generation.bnf",
    ]
    
    all_exist = True
    for bnf_file in bnf_files:
        filepath = grammar_dir / bnf_file
        if filepath.exists():
            print(f"  ✓ {bnf_file} 存在")
            with open(filepath, 'r', encoding='utf-8') as f:
                content = f.read()
            print(f"    内容预览: {content[:50]}...")
        else:
            print(f"  ✗ {bnf_file} 不存在")
            all_exist = False
    
    return all_exist


def main():
    """主测试函数"""
    print("\n" + "=" * 60)
    print("vLLM structured_outputs修复验证")
    print("=" * 60)
    
    results = []
    
    results.append(("structured_outputs参数", test_structured_outputs()))
    results.append(("语法文件存在性", test_grammar_file_exists()))
    results.append(("VLLMClient语法加载", test_vllm_client_grammar_loading()))
    
    print("\n" + "=" * 60)
    print("测试结果汇总")
    print("=" * 60)
    
    for name, result in results:
        status = "✓ 通过" if result else "✗ 失败"
        print(f"{status} - {name}")
    
    all_passed = all(result for _, result in results)
    
    if all_passed:
        print("\n✓ 所有测试通过！修复成功！")
        print("\n现在可以使用以下方式应用语法约束：")
        print("1. 单次评估: python src/evaluate.py --grammar grammars/lora.bnf")
        print("2. 批量测试: ./run_multi.sh")
        print("\n语法约束将通过 structured_outputs 参数应用到 vLLM 推理中")
    else:
        print("\n✗ 部分测试失败")
    
    return all_passed


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
