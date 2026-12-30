#!/usr/bin/env python3
"""
汇总评估结果脚本
从结果目录中提取每个测试场景的准确率，汇总到指定文件中
"""

import argparse
import json
import os
from datetime import datetime
from pathlib import Path

import yaml


DEFAULT_RESULT_DIR = "results"
DEFAULT_OUTPUT_DIR = "logs/summary"
DEFAULT_MULTI_CONFIG = "configs/multi_test_config.yaml"
DEFAULT_GLOBAL_SETTINGS = "configs/global_settings.yaml"


def load_yaml(path):
    """加载YAML配置文件"""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_json(path):
    """加载JSON文件"""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_template_name(template_path):
    """从模板路径中提取模板名称"""
    if not template_path:
        return "default"
    template_name = os.path.basename(template_path)
    if "." in template_name:
        template_name = os.path.splitext(template_name)[0]
    return template_name


def find_result_file(result_dir, dataset, model_name, template):
    """
    查找结果文件
    
    Args:
        result_dir: 结果根目录
        dataset: 数据集名称（如 GSM8K_test.json）
        model_name: 模型名称（如 google/gemma-7b-it）
        template: 模板名称（如 eval_lora_template）
    
    Returns:
        结果文件路径，如果不存在则返回None
    """
    dataset_base = dataset.replace(".json", "")
    template_name = get_template_name(template)
    
    result_path = os.path.join(
        result_dir,
        dataset_base,
        model_name,
        template_name,
        "final",
        "results.json"
    )
    
    if os.path.exists(result_path):
        return result_path
    
    return None


def extract_accuracy(result_path):
    """
    从结果文件中提取准确率信息
    
    Args:
        result_path: 结果文件路径
    
    Returns:
        包含准确率信息的字典
    """
    try:
        data = load_json(result_path)
        if isinstance(data, list) and len(data) > 0:
            summary = data[0]
            return {
                "total_samples": summary.get("total_samples", 0),
                "correct": summary.get("correct", 0),
                "accuracy": summary.get("accuracy", 0.0),
                "elapsed_seconds": summary.get("elapsed_seconds", 0.0),
            }
    except Exception as e:
        print(f"  警告: 读取结果文件失败 {result_path}: {e}")
    return None


def resolve_model_config(scenario, models_config, global_settings, multi_config):
    """
    解析场景中的模型配置
    
    Args:
        scenario: 测试场景配置
        models_config: 模型资源池配置
        global_settings: 全局设置
        multi_config: 批量测试配置
    
    Returns:
        dict: 包含 model_name 的配置
    """
    model_key = scenario.get("model")
    if not model_key:
        raise ValueError(f"场景 '{scenario.get('name')}' 未指定模型")
    
    if model_key not in models_config:
        raise ValueError(f"场景 '{scenario.get('name')}' 引用的模型 '{model_key}' 不存在")
    
    model_config = models_config[model_key]
    return {
        "model_name": model_config.get("model_name"),
    }


def summarize_scenarios(multi_config_path, global_settings_path, result_dir, output_dir):
    """
    汇总所有测试场景的结果
    
    Args:
        multi_config_path: 批量测试配置文件路径
        global_settings_path: 全局设置配置文件路径
        result_dir: 结果目录
        output_dir: 输出目录
    
    Returns:
        汇总结果列表
    """
    multi_config = load_yaml(multi_config_path)
    global_settings = load_yaml(global_settings_path) if os.path.exists(global_settings_path) else {}
    
    test_scenarios = multi_config.get("test_scenarios", [])
    models_config = multi_config.get("models", {})
    
    if not test_scenarios:
        print("警告: 未找到测试场景配置")
        return []
    
    if not models_config:
        print("警告: 未找到模型配置")
        return []
    
    summary_results = []
    found_count = 0
    missing_count = 0
    
    print(f"\n开始汇总 {len(test_scenarios)} 个测试场景的结果...")
    print("=" * 80)
    
    for idx, scenario in enumerate(test_scenarios, 1):
        scenario_name = scenario.get("name", f"scenario_{idx}")
        print(f"[{idx}/{len(test_scenarios)}] 处理场景: {scenario_name}")
        
        try:
            model_config = resolve_model_config(
                scenario, models_config, global_settings, multi_config
            )
        except ValueError as e:
            print(f"  错误: {e}")
            missing_count += 1
            continue
        
        model_name = model_config["model_name"]
        template = scenario.get("template", "")
        datasets = scenario.get("datasets", [])
        
        if not datasets:
            datasets = global_settings.get("default_datasets", [])
        
        for dataset in datasets:
            result_path = find_result_file(result_dir, dataset, model_name, template)
            
            if result_path:
                accuracy_info = extract_accuracy(result_path)
                if accuracy_info:
                    found_count += 1
                    result_entry = {
                        "scenario_name": scenario_name,
                        "model": scenario.get("model"),
                        "model_name": model_name,
                        "template": template,
                        "use_lora": scenario.get("use_lora", False),
                        "dataset": dataset,
                        "description": scenario.get("description", ""),
                        **accuracy_info,
                        "result_path": result_path,
                    }
                    summary_results.append(result_entry)
                    print(f"  ✓ 找到结果: {dataset} | 准确率: {accuracy_info['accuracy']:.4f} ({accuracy_info['correct']}/{accuracy_info['total_samples']})")
                else:
                    missing_count += 1
                    print(f"  ✗ 无法提取准确率: {result_path}")
            else:
                missing_count += 1
                print(f"  ✗ 未找到结果文件: {dataset}")
    
    print("=" * 80)
    print(f"汇总完成: 找到 {found_count} 个结果, 缺失 {missing_count} 个结果")
    
    return summary_results


DATASET_SHORT_NAMES = {
    "SQA_test.json": "SQA",
    "CSQA_test.json": "CSQA",
    "ARC_test.json": "ARC",
    "MATH_test.json": "MATH",
    "GSM8K_test.json": "GSM8K",
    "TabMWP_test.json": "TabMWP",
    "ANLI_test.json": "ANLI",
    "Date_test.json": "Date",
}

MODEL_ORDER = ["gemma-7b-it", "gemma", "mistral-7b", "mistral", "llama-3-8b", "llama"]
DATASET_ORDER = ["SQA_test.json", "CSQA_test.json", "ARC_test.json", "MATH_test.json", "GSM8K_test.json", "TabMWP_test.json", "ANLI_test.json", "Date_test.json"]
TEMPLATE_ORDER = ["eval_lora_template.txt", "reasoning_template.txt", "generation_template.txt", "eval_zero_shot_template.txt"]


def get_sort_key(item, order_list):
    """
    获取排序键，按指定顺序排列，不在列表中的排在最后
    
    Args:
        item: 要排序的项目
        order_list: 指定顺序的列表
    
    Returns:
        排序键（元组）
    """
    for i, pattern in enumerate(order_list):
        if pattern in item:
            return (0, i)
    return (1, item)


def sort_dict_by_order(d, order_list):
    """
    按指定顺序对字典键进行排序
    
    Args:
        d: 要排序的字典
        order_list: 指定顺序的列表
    
    Returns:
        排序后的键列表
    """
    return sorted(d.keys(), key=lambda x: get_sort_key(x, order_list))


def build_template_stats(template_dict):
    """
    构建模板统计数据，按指定顺序排列
    """
    sorted_keys = sort_dict_by_order(template_dict, TEMPLATE_ORDER)
    return {
        k: {
            "count": template_dict[k]["count"],
            "accuracy": template_dict[k]["correct"] / template_dict[k]["total"] if template_dict[k]["total"] > 0 else 0,
            "correct": template_dict[k]["correct"],
            "total": template_dict[k]["total"],
        }
        for k in sorted_keys
    }


def build_dataset_stats(dataset_dict):
    """
    构建数据集统计数据，按指定顺序排列
    """
    sorted_keys = sort_dict_by_order(dataset_dict, DATASET_ORDER)
    return {
        k: {
            "count": dataset_dict[k]["count"],
            "accuracy": dataset_dict[k]["correct"] / dataset_dict[k]["total"] if dataset_dict[k]["total"] > 0 else 0,
            "correct": dataset_dict[k]["correct"],
            "total": dataset_dict[k]["total"],
            "by_template": build_template_stats(dataset_dict[k]["by_template"]),
        }
        for k in sorted_keys
    }


def build_model_stats(model_dict):
    """
    构建模型统计数据，按指定顺序排列
    """
    sorted_keys = sort_dict_by_order(model_dict, MODEL_ORDER)
    return {
        k: {
            "count": model_dict[k]["count"],
            "accuracy": model_dict[k]["correct"] / model_dict[k]["total"] if model_dict[k]["total"] > 0 else 0,
            "avg_accuracy": sum(model_dict[k]["accuracies"]) / len(model_dict[k]["accuracies"]) if model_dict[k]["accuracies"] else 0,
            "correct": model_dict[k]["correct"],
            "total": model_dict[k]["total"],
            "by_dataset": build_dataset_stats(model_dict[k]["by_dataset"]),
        }
        for k in sorted_keys
    }


def save_summary(results, output_dir):
    """
    保存汇总结果到文件
    
    Args:
        results: 汇总结果列表
        output_dir: 输出目录
    """
    os.makedirs(output_dir, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    summary_file = os.path.join(output_dir, f"accuracy_summary_{timestamp}.json")
    stats_file = os.path.join(output_dir, f"accuracy_stats_{timestamp}.json")
    
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n汇总结果已保存至: {summary_file}")
    
    total_scenarios = len(results)
    if total_scenarios > 0:
        avg_accuracy = sum(r["accuracy"] for r in results) / total_scenarios
        total_samples = sum(r["total_samples"] for r in results)
        total_correct = sum(r["correct"] for r in results)
        
        by_model_dataset_template = {}
        
        for r in results:
            model = r["model"]
            dataset = r["dataset"]
            template = r["template"]
            
            if model not in by_model_dataset_template:
                by_model_dataset_template[model] = {
                    "count": 0,
                    "correct": 0,
                    "total": 0,
                    "accuracies": [],
                    "by_dataset": {},
                }
            
            by_model_dataset_template[model]["count"] += 1
            by_model_dataset_template[model]["correct"] += r["correct"]
            by_model_dataset_template[model]["total"] += r["total_samples"]
            by_model_dataset_template[model]["accuracies"].append(r["accuracy"])
            
            if dataset not in by_model_dataset_template[model]["by_dataset"]:
                by_model_dataset_template[model]["by_dataset"][dataset] = {
                    "count": 0,
                    "correct": 0,
                    "total": 0,
                    "accuracies": [],
                    "by_template": {},
                }
            
            by_model_dataset_template[model]["by_dataset"][dataset]["count"] += 1
            by_model_dataset_template[model]["by_dataset"][dataset]["correct"] += r["correct"]
            by_model_dataset_template[model]["by_dataset"][dataset]["total"] += r["total_samples"]
            by_model_dataset_template[model]["by_dataset"][dataset]["accuracies"].append(r["accuracy"])
            
            if template not in by_model_dataset_template[model]["by_dataset"][dataset]["by_template"]:
                by_model_dataset_template[model]["by_dataset"][dataset]["by_template"][template] = {
                    "count": 0,
                    "correct": 0,
                    "total": 0,
                    "accuracies": [],
                }
            
            by_model_dataset_template[model]["by_dataset"][dataset]["by_template"][template]["count"] += 1
            by_model_dataset_template[model]["by_dataset"][dataset]["by_template"][template]["correct"] += r["correct"]
            by_model_dataset_template[model]["by_dataset"][dataset]["by_template"][template]["total"] += r["total_samples"]
            by_model_dataset_template[model]["by_dataset"][dataset]["by_template"][template]["accuracies"].append(r["accuracy"])
        
        stats = {
            "timestamp": datetime.now().isoformat(),
            "total_scenarios": total_scenarios,
            "overall_accuracy": total_correct / total_samples if total_samples > 0 else 0,
            "average_accuracy": avg_accuracy,
            "total_samples": total_samples,
            "total_correct": total_correct,
            "by_model": build_model_stats(by_model_dataset_template),
        }
        
        with open(stats_file, "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=2, ensure_ascii=False)
        print(f"统计数据已保存至: {stats_file}")
        
        print("\n" + "=" * 80)
        print("统计摘要")
        print("=" * 80)
        print(f"总场景数: {total_scenarios}")
        print(f"总体准确率: {stats['overall_accuracy']:.4f} ({total_correct}/{total_samples})")
        print(f"平均准确率: {avg_accuracy:.4f}")
        
        print("\n按模型-数据集-模板统计:")
        for model in stats["by_model"].keys():
            model_info = stats["by_model"][model]
            print(f"\n  模型: {model}")
            print(f"    总体: {model_info['accuracy']:.4f} ({model_info['correct']}/{model_info['total']})")
            for dataset in model_info["by_dataset"].keys():
                dataset_info = model_info["by_dataset"][dataset]
                print(f"    数据集: {dataset}")
                print(f"      总体: {dataset_info['accuracy']:.4f} ({dataset_info['correct']}/{dataset_info['total']})")
                for template in dataset_info["by_template"].keys():
                    template_info = dataset_info["by_template"][template]
                    print(f"      模板: {template}")
                    print(f"        准确率: {template_info['accuracy']:.4f} ({template_info['correct']}/{template_info['total']})")
        
        table_file = os.path.join(output_dir, f"accuracy_table_{timestamp}.txt")
        generate_table(stats, table_file)


def generate_table(stats, table_file):
    """
    生成标准化的表格文件，使用制表符对齐
    
    Args:
        stats: 统计数据
        table_file: 输出文件路径
    """
    dataset_headers = [DATASET_SHORT_NAMES.get(d, d.replace("_test.json", "")) for d in DATASET_ORDER]
    
    lines = []
    
    for model in stats["by_model"].keys():
        model_info = stats["by_model"][model]
        
        all_templates = set()
        for dataset in model_info["by_dataset"].keys():
            all_templates.update(model_info["by_dataset"][dataset]["by_template"].keys())
        
        sorted_templates = sort_dict_by_order({t: None for t in all_templates}, TEMPLATE_ORDER)
        
        rows = []
        header_values = [model] + dataset_headers
        rows.append(header_values)
        
        for template in sorted_templates:
            template_short = template.replace("_template.txt", "").replace(".txt", "")
            row_values = [template_short]
            
            for dataset in DATASET_ORDER:
                if dataset in model_info["by_dataset"]:
                    dataset_info = model_info["by_dataset"][dataset]
                    if template in dataset_info["by_template"]:
                        accuracy = dataset_info["by_template"][template]["accuracy"]
                        row_values.append(f"{accuracy * 100:.2f}")
                    else:
                        row_values.append("-")
                else:
                    row_values.append("-")
            
            rows.append(row_values)
        
        num_cols = len(header_values)
        col_widths = []
        for col_idx in range(num_cols):
            max_width = max(len(str(row[col_idx])) for row in rows)
            col_widths.append(max_width)
        
        for row in rows:
            padded_row = []
            for col_idx, value in enumerate(row):
                padded_value = str(value).ljust(col_widths[col_idx])
                padded_row.append(padded_value)
            lines.append("\t".join(padded_row))
        
        lines.append("")
    
    with open(table_file, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"表格文件已保存至: {table_file}")


def main():
    parser = argparse.ArgumentParser(description="汇总评估结果")
    parser.add_argument(
        "--multi-config",
        default=DEFAULT_MULTI_CONFIG,
        help="批量测试配置文件路径",
    )
    parser.add_argument(
        "--global-settings",
        default=DEFAULT_GLOBAL_SETTINGS,
        help="全局设置配置文件路径",
    )
    parser.add_argument(
        "--result-dir",
        default=DEFAULT_RESULT_DIR,
        help="结果目录",
    )
    parser.add_argument(
        "--output-dir",
        default=DEFAULT_OUTPUT_DIR,
        help="输出目录",
    )
    args = parser.parse_args()
    
    script_dir = Path(__file__).resolve().parent
    multi_config_path = script_dir / args.multi_config if not os.path.isabs(args.multi_config) else args.multi_config
    global_settings_path = script_dir / args.global_settings if not os.path.isabs(args.global_settings) else args.global_settings
    result_dir = script_dir / args.result_dir if not os.path.isabs(args.result_dir) else args.result_dir
    output_dir = script_dir / args.output_dir if not os.path.isabs(args.output_dir) else args.output_dir
    
    if not os.path.exists(multi_config_path):
        print(f"错误: 配置文件不存在: {multi_config_path}")
        return
    
    results = summarize_scenarios(
        str(multi_config_path),
        str(global_settings_path),
        str(result_dir),
        str(output_dir),
    )
    
    if results:
        save_summary(results, str(output_dir))


if __name__ == "__main__":
    main()
