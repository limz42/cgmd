#!/usr/bin/env python3
"""测试vLLM StructuredOutputsParams修复的脚本。"""

import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))


def test_structured_outputs_params():
    """测试StructuredOutputsParams类"""
    print("=" * 60)
    print("测试StructuredOutputsParams类")
    print("=" * 60)
    
    try:
        from vllm.sampling_params import StructuredOutputsParams
        from vllm import SamplingParams
        
        grammar_str = """
root ::= "Answer: " [0-9]+
"""
        
        structured_outputs_params = StructuredOutputsParams(grammar=grammar_str)
        sampling_params = SamplingParams(
            temperature=0.0,
            max_tokens=100,
            structured_outputs=structured_outputs_params
        )
        
        print("✓ StructuredOutputsParams创建成功")
        print(f"  Type: {type(structured_outputs_params)}")
        print(f"  Grammar: {structured_outputs_params.grammar[:50]}...")
        
        print("\n✓ SamplingParams创建成功")
        print(f"  Temperature: {sampling_params.temperature}")
        print(f"  Max tokens: {sampling_params.max_tokens}")
        print(f"  Structured outputs: {type(sampling_params.structured_outputs)}")
        
        return True
    except Exception as e:
        print(f"✗ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_vllm_client_with_grammar():
    """测试VLLMClient与语法约束"""
    print("\n" + "=" * 60)
    print("测试VLLMClient与语法约束")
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
        
        # 测试创建StructuredOutputsParams
        try:
            from vllm.sampling_params import StructuredOutputsParams
            structured_outputs_params = StructuredOutputsParams(grammar=client._grammar)
            print(f"\n✓ StructuredOutputsParams创建成功")
            print(f"  Type: {type(structured_outputs_params)}")
            return True
        except Exception as e:
            print(f"\n✗ StructuredOutputsParams创建失败: {e}")
            return False
    else:
        print(f"  ✗ Grammar未加载")
        return False


def test_grammar_file_content():
    """测试语法文件内容"""
    print("\n" + "=" * 60)
    print("测试语法文件内容")
    print("=" * 60)
    
    grammar_path = project_root / "grammars" / "lora.bnf"
    
    if grammar_path.exists():
        with open(grammar_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        print(f"✓ 语法文件存在: {grammar_path}")
        print(f"  文件大小: {len(content)} 字节")
        print(f"  内容预览:")
        print("  " + "\n  ".join(content.split('\n')[:5]))
        
        return True
    else:
        print(f"✗ 语法文件不存在: {grammar_path}")
        return False


def main():
    """主测试函数"""
    print("\n" + "=" * 60)
    print("vLLM StructuredOutputsParams修复验证")
    print("=" * 60)
    
    results = []
    
    results.append(("StructuredOutputsParams类", test_structured_outputs_params()))
    results.append(("语法文件内容", test_grammar_file_content()))
    results.append(("VLLMClient语法约束", test_vllm_client_with_grammar()))
    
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
        print("\n语法约束将通过 StructuredOutputsParams 类应用到 vLLM 推理中")
    else:
        print("\n✗ 部分测试失败")
    
    return all_passed


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
