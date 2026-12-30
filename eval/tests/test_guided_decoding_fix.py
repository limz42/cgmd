#!/usr/bin/env python3
"""测试vLLM GuidedDecodingParams修复的脚本。"""

import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))


def test_guided_decoding_import():
    """测试GuidedDecodingParams导入"""
    print("=" * 60)
    print("测试GuidedDecodingParams导入")
    print("=" * 60)
    
    try:
        from vllm.sampling_params import GuidedDecodingParams
        print("✓ GuidedDecodingParams导入成功")
        
        # 测试创建实例
        grammar_str = """
root ::= "Hello " name
name ::= [a-zA-Z]+
"""
        guided_params = GuidedDecodingParams(grammar=grammar_str)
        print(f"✓ GuidedDecodingParams实例创建成功")
        print(f"  Grammar: {guided_params.grammar[:50]}...")
        
        return True
    except ImportError as e:
        print(f"✗ GuidedDecodingParams导入失败: {e}")
        print("\n可能的原因:")
        print("1. vLLM版本过低，不支持GuidedDecodingParams")
        print("2. 需要升级vLLM到支持guided decoding的版本")
        print("\n解决方案:")
        print("pip install --upgrade vllm>=0.4.0")
        return False
    except Exception as e:
        print(f"✗ 创建GuidedDecodingParams实例失败: {e}")
        return False


def test_vllm_client_grammar():
    """测试VLLMClient的语法约束功能"""
    print("\n" + "=" * 60)
    print("测试VLLMClient语法约束功能")
    print("=" * 60)
    
    from src.vllm_client import VLLMClient
    
    grammar_path = str(project_root / "grammars" / "lora.bnf")
    
    print(f"语法文件: {grammar_path}")
    
    # 测试创建客户端
    client = VLLMClient(
        model_path="/dummy/path",
        grammar_path=grammar_path
    )
    
    print(f"✓ VLLMClient创建成功")
    print(f"  Grammar路径: {client.grammar_path}")
    print(f"  Grammar已加载: {client._grammar is not None}")
    
    if client._grammar:
        print(f"  Grammar内容预览: {client._grammar[:100]}...")
    
    return True


def test_sampling_params():
    """测试SamplingParams与GuidedDecodingParams的集成"""
    print("\n" + "=" * 60)
    print("测试SamplingParams集成")
    print("=" * 60)
    
    try:
        from vllm import SamplingParams
        from vllm.sampling_params import GuidedDecodingParams
        
        grammar_str = """
root ::= "Answer: " [0-9]+
"""
        
        guided_params = GuidedDecodingParams(grammar=grammar_str)
        
        sampling_params = SamplingParams(
            temperature=0.0,
            max_tokens=100,
            guided_decoding=guided_params
        )
        
        print("✓ SamplingParams创建成功")
        print(f"  Temperature: {sampling_params.temperature}")
        print(f"  Max tokens: {sampling_params.max_tokens}")
        print(f"  Guided decoding: {sampling_params.guided_decoding is not None}")
        
        return True
    except Exception as e:
        print(f"✗ SamplingParams集成测试失败: {e}")
        return False


def main():
    """主测试函数"""
    print("\n" + "=" * 60)
    print("vLLM GuidedDecodingParams修复验证")
    print("=" * 60)
    
    results = []
    
    results.append(("GuidedDecodingParams导入", test_guided_decoding_import()))
    results.append(("VLLMClient语法约束", test_vllm_client_grammar()))
    results.append(("SamplingParams集成", test_sampling_params()))
    
    print("\n" + "=" * 60)
    print("测试结果汇总")
    print("=" * 60)
    
    for name, result in results:
        status = "✓ 通过" if result else "✗ 失败"
        print(f"{status} - {name}")
    
    all_passed = all(result for _, result in results)
    
    if all_passed:
        print("\n✓ 所有测试通过！修复成功！")
    else:
        print("\n✗ 部分测试失败，请检查vLLM版本和配置")
        print("\n推荐操作:")
        print("1. 升级vLLM: pip install --upgrade vllm>=0.4.0")
        print("2. 安装xgrammar: pip install xgrammar>=0.1.0")
        print("3. 检查vLLM是否支持guided decoding功能")
    
    return all_passed


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
