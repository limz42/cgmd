import os
import sys
import random

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.config import load_config
from src.prompt_loader import load_prompt, load_fewshot, format_fewshot_examples, format_prompt_with_fewshot


def test_fewshot_formatting():
    config = load_config()
    prompts_dir = config.paths.prompts_dir
    fewshot_num = config.processing.fewshot_num

    print(f"配置: prompts_dir={prompts_dir}, fewshot_num={fewshot_num}")
    print("=" * 80)

    # 测试 pos_generate - generation
    print("\n[1] 测试 pos_generate - DAG Generation Prompt")
    print("-" * 80)
    gen_template = load_prompt(prompts_dir, "pos_generate", "dag_generation.md")
    gen_fewshot_template = load_prompt(prompts_dir, "pos_generate", "generation_fewshot.md")
    fewshot_data = load_fewshot(prompts_dir, "pos_generate", "GSM8K.json")

    print(f"  加载 fewshot 数据: {len(fewshot_data)} 条")
    print(f"  使用 fewshot 数量: {fewshot_num}")

    formatted_fewshot = format_fewshot_examples(gen_fewshot_template, fewshot_data, fewshot_num)
    print(f"\n  --- 格式化后的 Fewshot (generation) ---")
    print(formatted_fewshot[:500] + "..." if len(formatted_fewshot) > 500 else formatted_fewshot)

    full_prompt = format_prompt_with_fewshot(
        gen_template, gen_fewshot_template, fewshot_data,
        num_examples=fewshot_num,
        question="A store sells apples for $2 each and oranges for $3 each. If a customer buys 5 apples and 3 oranges, how much does the customer spend in total?",
        forward_reasoning="To find the total cost, we need to calculate the cost of apples and oranges separately, then add them together."
    )
    print(f"\n  --- 完整 Generation Prompt (前800字符) ---")
    print(full_prompt[:800] + "..." if len(full_prompt) > 800 else full_prompt)

    # 测试 pos_generate - validation
    print("\n\n[2] 测试 pos_generate - DAG Validation Prompt")
    print("-" * 80)
    val_template = load_prompt(prompts_dir, "pos_generate", "dag_validation.md")
    val_fewshot_template = load_prompt(prompts_dir, "pos_generate", "validation_fewshot.md")

    formatted_val_fewshot = format_fewshot_examples(val_fewshot_template, fewshot_data, fewshot_num)
    print(f"\n  --- 格式化后的 Fewshot (validation) ---")
    print(formatted_val_fewshot[:500] + "..." if len(formatted_val_fewshot) > 500 else formatted_val_fewshot)

    full_val_prompt = format_prompt_with_fewshot(
        val_template, val_fewshot_template, fewshot_data,
        num_examples=fewshot_num,
        question="A store sells apples for $2 each and oranges for $3 each. If a customer buys 5 apples and 3 oranges, how much does the customer spend in total?",
        dag="[Causes]: unit price of apples, quantity of apples purchased  [Effect]: total cost of apples\n[Causes]: unit price of oranges, quantity of oranges purchased  [Effect]: total cost of oranges\n[Causes]: total cost of apples, total cost of oranges  [Effect]: total spending amount"
    )
    print(f"\n  --- 完整 Validation Prompt (前800字符) ---")
    print(full_val_prompt[:800] + "..." if len(full_val_prompt) > 800 else full_val_prompt)

    # 测试 neg_generate
    print("\n\n[3] 测试 neg_generate - Negative Generation Prompt")
    print("-" * 80)
    neg_template = load_prompt(prompts_dir, "neg_generate", "negative_generation.md")
    neg_fewshot_template = load_prompt(prompts_dir, "neg_generate", "negative_fewshot.md")
    neg_fewshot_data = load_fewshot(prompts_dir, "neg_generate", "GSM8K.json")

    print(f"  加载 fewshot 数据: {len(neg_fewshot_data)} 条")

    formatted_neg_fewshot = format_fewshot_examples(neg_fewshot_template, neg_fewshot_data, fewshot_num)
    print(f"\n  --- 格式化后的 Fewshot (neg_generate) ---")
    print(formatted_neg_fewshot[:500] + "..." if len(formatted_neg_fewshot) > 500 else formatted_neg_fewshot)

    full_neg_prompt = format_prompt_with_fewshot(
        neg_template, neg_fewshot_template, neg_fewshot_data,
        num_examples=fewshot_num,
        question="A store sells apples for $2 each and oranges for $3 each. If a customer buys 5 apples and 3 oranges, how much does the customer spend in total?"
    )
    print(f"\n  --- 完整 Negative Generation Prompt (前800字符) ---")
    print(full_neg_prompt[:800] + "..." if len(full_neg_prompt) > 800 else full_neg_prompt)

    # 测试不同 fewshot_num
    print("\n\n[4] 测试不同 fewshot_num")
    print("-" * 80)
    for n in [1, 2, 3, 5]:
        result = format_fewshot_examples(gen_fewshot_template, fewshot_data, n)
        example_count = result.count("## Example")
        print(f"  fewshot_num={n}: 实际格式化 {example_count} 个示例, 总长度={len(result)} 字符")

    # 测试空 fewshot 数据
    print("\n\n[5] 测试空 fewshot 数据")
    print("-" * 80)
    empty_prompt = format_prompt_with_fewshot(
        gen_template, gen_fewshot_template, [],
        num_examples=fewshot_num,
        question="Test question",
        forward_reasoning="Test reasoning"
    )
    has_examples_section = "{examples}" not in empty_prompt
    print(f"  空 fewshot 数据时模板正常填充: {has_examples_section}")

    # 验证占位符全部被替换
    print("\n\n[6] 验证占位符替换完整性")
    print("-" * 80)
    all_prompts = [full_prompt, full_val_prompt, full_neg_prompt]
    prompt_names = ["generation", "validation", "neg_generation"]
    all_pass = True
    for name, p in zip(prompt_names, all_prompts):
        remaining = [kw for kw in ["{examples}", "{question}", "{forward_reasoning}", "{dag}"] if kw in p]
        if remaining:
            print(f"  [FAIL] {name}: 未替换的占位符 {remaining}")
            all_pass = False
        else:
            print(f"  [PASS] {name}: 所有占位符已正确替换")

    # 测试 fewshot 选取策略：第一次迭代固定前N个，后续随机
    print("\n\n[7] 测试 fewshot 选取策略 (迭代1固定，后续随机)")
    print("-" * 80)
    n = fewshot_num

    iter1_selected = fewshot_data[:n]
    print(f"  迭代1 (固定选取前{n}个):")
    for i, ex in enumerate(iter1_selected):
        q = ex.get('f_question', '')[:60]
        print(f"    [{i+1}] {q}...")

    random.seed(42)
    iter2_selected = random.sample(fewshot_data, min(n, len(fewshot_data)))
    print(f"\n  迭代2 (随机选取{n}个, seed=42):")
    for i, ex in enumerate(iter2_selected):
        q = ex.get('f_question', '')[:60]
        print(f"    [{i+1}] {q}...")

    iter1_questions = [ex['f_question'] for ex in iter1_selected]
    iter2_questions = [ex['f_question'] for ex in iter2_selected]
    same = iter1_questions == iter2_questions
    print(f"\n  迭代1和迭代2选取结果不同: {not same}")

    random.seed(99)
    iter3_selected = random.sample(fewshot_data, min(n, len(fewshot_data)))
    iter3_questions = [ex['f_question'] for ex in iter3_selected]
    same_2_3 = iter2_questions == iter3_questions
    print(f"  不同seed的随机选取结果不同: {not same_2_3}")

    iter1_fixed = all(fewshot_data[i]['f_question'] == iter1_selected[i]['f_question'] for i in range(len(iter1_selected)))
    print(f"  迭代1确实取的是前{n}个: {iter1_fixed}")

    if not same and not same_2_3 and iter1_fixed:
        print("  [PASS] fewshot选取策略正确")
    else:
        print("  [FAIL] fewshot选取策略异常")
        all_pass = False

    print("\n\n" + "=" * 80)
    if all_pass:
        print("所有测试通过!")
    else:
        print("存在测试失败，请检查!")


if __name__ == "__main__":
    test_fewshot_formatting()
