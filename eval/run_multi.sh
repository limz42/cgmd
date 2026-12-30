#!/bin/bash
# 批量测试脚本 - 支持多个模型、模板、数据集和LoRA配置的自由组合测试
# Usage: ./run_multi.sh [options]
#
# Examples:
#   ./run_multi.sh                                              # 使用默认配置文件运行所有测试场景
#   ./run_multi.sh --multi-config configs/multi_test_config.yaml # 指定测试场景配置文件
#   ./run_multi.sh --global-settings configs/global_settings.yaml # 指定全局设置配置文件
#   ./run_multi.sh --scenarios gemma_lora_eval_gsm8k mistral_lora_eval_gsm8k # 只运行指定场景
#   ./run_multi.sh --model-base-path /path/to/models            # 覆盖配置中的模型基础路径
#   ./run_multi.sh --datasets GSM8K_test.json                   # 覆盖数据集设置

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG_FILE="${SCRIPT_DIR}/configs/config.yaml"
MULTI_CONFIG_FILE="${SCRIPT_DIR}/configs/multi_test_config.yaml"
GLOBAL_SETTINGS_FILE="${SCRIPT_DIR}/configs/global_settings.yaml"
SCENARIOS=()
EXTRA_ARGS=()

parse_args() {
    while [[ $# -gt 0 ]]; do
        case $1 in
            --multi-config)
                MULTI_CONFIG_FILE="$2"
                shift 2
                ;;
            --global-settings)
                GLOBAL_SETTINGS_FILE="$2"
                shift 2
                ;;
            --scenarios)
                shift
                while [[ $# -gt 0 && ! "$1" =~ ^-- ]]; do
                    SCENARIOS+=("$1")
                    shift
                done
                ;;
            --config)
                CONFIG_FILE="$2"
                shift 2
                ;;
            *)
                EXTRA_ARGS+=("$1")
                shift
                ;;
        esac
    done
}

parse_args "$@"

if [[ ! -f "$MULTI_CONFIG_FILE" ]]; then
    echo "错误: 批量测试配置文件不存在: $MULTI_CONFIG_FILE"
    exit 1
fi

TEMP_SCRIPT=$(mktemp /tmp/run_multi_XXXXXX.py)
trap "rm -f $TEMP_SCRIPT" EXIT

cat > "$TEMP_SCRIPT" << 'PYTHON_SCRIPT'
#!/usr/bin/env python3
"""批量测试脚本 - 解析配置并调用评估脚本，支持模型、数据集、模板自由组合"""

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml

GRAMMAR_SUPPORT = False
GRAMMAR_DIR = None
TEMPLATE_GRAMMAR_MAP = {}


def load_template_grammar_map_from_config(config_path):
    """
    从配置文件加载模板和语法文件的映射关系
    
    Args:
        config_path: 配置文件路径
        
    Returns:
        模板名称到语法文件名的映射字典
    """
    if not config_path or not os.path.exists(config_path):
        return {}
    
    try:
        config = load_yaml(config_path)
        return config.get('template_grammar_map', {})
    except Exception as e:
        print(f"警告: 加载配置文件中的 template_grammar_map 失败: {e}")
        return {}


def _fallback_get_grammar_path(template_path, config_path=None):
    if not template_path:
        return None
    
    grammar_map = TEMPLATE_GRAMMAR_MAP
    if config_path:
        grammar_map = load_template_grammar_map_from_config(config_path)
    
    template_name = os.path.basename(template_path)
    if "." in template_name:
        template_name = os.path.splitext(template_name)[0]
    grammar_filename = grammar_map.get(template_name)
    if not grammar_filename or not GRAMMAR_DIR:
        return None
    grammar_path = os.path.join(GRAMMAR_DIR, grammar_filename)
    if os.path.exists(grammar_path):
        return grammar_path
    return None


def load_yaml(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def resolve_model_config(scenario, models_config, global_settings, multi_config):
    """
    解析场景中的模型配置
    
    Args:
        scenario: 测试场景配置
        models_config: 模型资源池配置
        global_settings: 全局设置
        multi_config: 批量测试配置（包含global_config）
        
    Returns:
        dict: 包含 model_name, model_base_path, lora_path 的配置
    """
    model_key = scenario.get("model")
    if not model_key:
        raise ValueError(f"场景 '{scenario.get('name')}' 未指定模型")
    
    if model_key not in models_config:
        raise ValueError(f"场景 '{scenario.get('name')}' 引用的模型 '{model_key}' 不存在于模型资源池中")
    
    model_config = models_config[model_key]
    
    lora_path = scenario.get("lora_path")
    
    if not lora_path and scenario.get("use_lora", False):
        lora_path = model_config.get("lora_path", "")
    
    if not lora_path and scenario.get("use_lora", False):
        global_config = multi_config.get("global_config", {})
        lora_base_path = global_config.get("lora_base_path", "")
        default_task_type = global_config.get("default_task_type", "multi_task")
        lora_final_dir = global_config.get("lora_final_dir", "final")
        
        task_type = scenario.get("task_type", default_task_type)
        
        datasets = scenario.get("datasets", [])
        if datasets:
            dataset_file = datasets[0]
            dataset_name = os.path.splitext(dataset_file)[0]
            dataset_name = dataset_name.replace("_test", "")
            
            if lora_base_path and model_key and dataset_name:
                lora_path = os.path.join(
                    lora_base_path,
                    model_key,
                    dataset_name,
                    task_type,
                    lora_final_dir
                )
                print(f"自动拼接LoRA路径: {lora_path}")
    
    return {
        "model_name": model_config.get("model_name"),
        "model_base_path": global_settings.get("model_base_path", ""),
        "lora_path": lora_path,
        "model_description": model_config.get("description", ""),
    }


def resolve_datasets(scenario, global_settings):
    """
    解析场景中的数据集配置
    
    Args:
        scenario: 测试场景配置
        global_settings: 全局设置
        
    Returns:
        list: 数据集文件名列表
    """
    datasets = scenario.get("datasets")
    if datasets:
        return datasets
    
    return global_settings.get("default_datasets", [])


def filter_scenarios(test_scenarios, scenarios_to_run, cmdline_scenarios):
    """
    根据配置和命令行参数过滤要运行的场景
    
    Args:
        test_scenarios: 所有测试场景列表
        scenarios_to_run: 配置文件中指定的场景列表
        cmdline_scenarios: 命令行参数指定的场景列表
        
    Returns:
        list: 过滤后的场景列表
    """
    if cmdline_scenarios:
        return [s for s in test_scenarios if s["name"] in cmdline_scenarios]
    
    if scenarios_to_run:
        return [s for s in test_scenarios if s["name"] in scenarios_to_run]
    
    return test_scenarios


def build_command(
    evaluate_script,
    config_path,
    model_config,
    scenario,
    datasets,
    global_settings,
    extra_args,
    grammar_path=None,
):
    """
    构建评估命令
    
    Args:
        evaluate_script: 评估脚本路径
        config_path: 主配置文件路径
        model_config: 模型配置
        scenario: 测试场景配置
        datasets: 数据集列表
        global_settings: 全局设置
        extra_args: 额外命令行参数
        grammar_path: 语法文件路径
        
    Returns:
        list: 命令行参数列表
    """
    cmd = [
        sys.executable,
        str(evaluate_script),
        "--config", config_path,
        "--model-base-path", model_config["model_base_path"],
        "--model-name", model_config["model_name"],
        "--template", scenario["template"],
    ]
    
    if grammar_path:
        cmd.extend(["--grammar", grammar_path])
    
    if scenario.get("use_lora", False):
        cmd.append("--use-lora")
        if model_config.get("lora_path"):
            cmd.extend(["--lora-path", model_config["lora_path"]])
    else:
        cmd.append("--no-lora")
    
    if datasets:
        cmd.extend(["--datasets"] + datasets)
    
    batch_size = global_settings.get("batch_size")
    if batch_size:
        cmd.extend(["--batch-size", str(batch_size)])

    max_samples = global_settings.get("max_samples")
    if max_samples and max_samples > 0:
        cmd.extend(["--max-samples", str(max_samples)])

    vllm_settings = global_settings.get("vllm", {})
    if vllm_settings.get("temperature") is not None:
        cmd.extend(["--temperature", str(vllm_settings["temperature"])])
    if vllm_settings.get("max_tokens") is not None:
        cmd.extend(["--max-tokens", str(vllm_settings["max_tokens"])])
    if vllm_settings.get("tensor_parallel_size") is not None:
        cmd.extend(["--tensor-parallel-size", str(vllm_settings["tensor_parallel_size"])])
    if vllm_settings.get("gpu_memory_utilization") is not None:
        cmd.extend(["--gpu-memory-utilization", str(vllm_settings["gpu_memory_utilization"])])
    if vllm_settings.get("max_model_len") is not None:
        cmd.extend(["--max-model-len", str(vllm_settings["max_model_len"])])
    
    i = 0
    while i < len(extra_args):
        arg = extra_args[i]
        if arg.startswith("--") and i + 1 < len(extra_args) and not extra_args[i + 1].startswith("--"):
            cmd.append(arg)
            cmd.append(extra_args[i + 1])
            i += 2
        else:
            cmd.append(arg)
            i += 1
    
    return cmd


def execute_scenario(
    scenario,
    evaluate_script,
    config_path,
    models_config,
    global_settings,
    extra_args,
    script_dir,
    multi_config,
):
    """
    执行单个测试场景
    
    Args:
        scenario: 测试场景配置
        evaluate_script: 评估脚本路径
        config_path: 主配置文件路径
        models_config: 模型资源池配置
        global_settings: 全局设置
        extra_args: 额外命令行参数
        script_dir: 脚本目录
        multi_config: 批量测试配置（包含global_config）
        
    Returns:
        dict: 场景执行结果
    """
    try:
        model_config = resolve_model_config(scenario, models_config, global_settings, multi_config)
    except ValueError as e:
        print(f"错误: {e}")
        return {
            "scenario_name": scenario["name"],
            "success": False,
            "error": str(e),
            "exit_code": -1,
        }
    
    datasets = resolve_datasets(scenario, global_settings)
    
    grammar_path = None
    if GRAMMAR_SUPPORT:
        grammar_path = get_grammar_path_for_template(scenario["template"])
    if not grammar_path:
        grammar_path = _fallback_get_grammar_path(scenario["template"], config_path)
    if grammar_path:
        print(f"使用语法约束: {grammar_path}")
    else:
        print(f"未找到匹配的语法文件，将不使用语法约束")
    
    cmd = build_command(
        evaluate_script=evaluate_script,
        config_path=config_path,
        model_config=model_config,
        scenario=scenario,
        datasets=datasets,
        global_settings=global_settings,
        extra_args=extra_args,
        grammar_path=grammar_path,
    )
    
    print(f"模型: {model_config['model_name']}")
    print(f"模型路径: {model_config['model_base_path']}")
    if scenario.get("use_lora") and model_config.get("lora_path"):
        print(f"LoRA路径: {model_config['lora_path']}")
    print(f"数据集: {datasets}")
    if grammar_path:
        print(f"Grammar文件: {grammar_path}")
    else:
        print(f"Grammar文件: 未使用语法约束")
    print(f"执行命令: {' '.join(cmd)}")
    print()
    
    start_time = datetime.now()
    result = subprocess.run(cmd, cwd=str(script_dir))
    elapsed = (datetime.now() - start_time).total_seconds()
    
    scenario_result = {
        "scenario_name": scenario["name"],
        "model": scenario.get("model"),
        "model_name": model_config.get("model_name"),
        "template": scenario["template"],
        "use_lora": scenario["use_lora"],
        "datasets": datasets,
        "grammar_path": grammar_path,
        "description": scenario.get("description", ""),
        "exit_code": result.returncode,
        "elapsed_seconds": elapsed,
        "success": result.returncode == 0,
    }
    
    if result.returncode != 0:
        print(f"\n警告: 场景 {scenario['name']} 执行失败 (退出码: {result.returncode})")
    else:
        print(f"\n场景 {scenario['name']} 执行成功，耗时: {elapsed:.2f}秒")
    
    return scenario_result


def main():
    parser = argparse.ArgumentParser(description="批量测试脚本")
    parser.add_argument("--multi-config", required=True, help="批量测试配置文件路径")
    parser.add_argument("--global-settings", required=True, help="全局设置配置文件路径")
    parser.add_argument("--config", required=True, help="主配置文件路径")
    parser.add_argument("--scenarios", nargs="*", default=[], help="要运行的场景名称列表（命令行参数优先级最高）")
    parser.add_argument("extra_args", nargs="*", help="传递给评估脚本的额外参数")
    args = parser.parse_args()
    
    script_dir = Path(args.config).parent.parent
    sys.path.insert(0, str(script_dir))
    
    global GRAMMAR_SUPPORT, get_grammar_path_for_template, GRAMMAR_DIR, TEMPLATE_GRAMMAR_MAP
    GRAMMAR_DIR = str(script_dir / "grammars")
    
    TEMPLATE_GRAMMAR_MAP = load_template_grammar_map_from_config(args.config)
    
    try:
        from src.grammar_utils import get_grammar_path_for_template as _get_grammar
        get_grammar_path_for_template = _get_grammar
        GRAMMAR_SUPPORT = True
    except ImportError:
        GRAMMAR_SUPPORT = False
        print("警告: 无法导入grammar_utils模块，使用内置fallback逻辑查找语法文件")
    
    multi_config = load_yaml(args.multi_config)
    main_config = load_yaml(args.config)
    
    if os.path.exists(args.global_settings):
        global_settings = load_yaml(args.global_settings)
        print(f"已加载全局设置: {args.global_settings}")
    else:
        print(f"警告: 全局设置文件不存在: {args.global_settings}，使用默认设置")
        global_settings = {}
    
    test_scenarios = multi_config.get("test_scenarios", [])
    models_config = multi_config.get("models", {})
    
    scenarios_to_run = global_settings.get("test_scenarios_to_run", [])
    if not scenarios_to_run:
        scenarios_to_run = None
    
    filtered_scenarios = filter_scenarios(
        test_scenarios, 
        scenarios_to_run, 
        args.scenarios if args.scenarios else None
    )
    
    if not filtered_scenarios:
        print(f"错误: 未找到要运行的场景")
        if args.scenarios:
            print(f"命令行指定场景: {args.scenarios}")
        elif scenarios_to_run:
            print(f"配置文件指定场景: {scenarios_to_run}")
        print(f"可用场景: {[s['name'] for s in test_scenarios]}")
        sys.exit(1)
    
    if not models_config:
        print("错误: 配置文件中未定义模型资源池 (models)")
        sys.exit(1)
    
    print("=" * 80)
    print("批量测试配置")
    print("=" * 80)
    print(f"配置场景总数: {len(test_scenarios)}")
    print(f"实际运行场景: {len(filtered_scenarios)}")
    
    if scenarios_to_run and not args.scenarios:
        print(f"筛选模式: 配置文件指定")
    elif args.scenarios:
        print(f"筛选模式: 命令行参数指定")
    else:
        print(f"筛选模式: 运行所有场景")
    
    print(f"可用模型: {list(models_config.keys())}")
    print(f"语法约束支持: {'启用' if GRAMMAR_SUPPORT else '禁用'}")
    
    for i, scenario in enumerate(filtered_scenarios, 1):
        print(f"\n场景 {i}: {scenario['name']}")
        print(f"  描述: {scenario.get('description', 'N/A')}")
        print(f"  模型: {scenario.get('model', 'N/A')}")
        print(f"  模板: {scenario['template']}")
        print(f"  使用LoRA: {scenario['use_lora']}")
        
        if scenario.get('use_lora'):
            scenario_lora = scenario.get('lora_path')
            model_lora = models_config.get(scenario.get('model'), {}).get('lora_path', '')
            
            if scenario_lora:
                print(f"  LoRA路径: {scenario_lora} (场景指定)")
            elif model_lora:
                print(f"  LoRA路径: {model_lora} (模型默认)")
            else:
                global_config = multi_config.get("global_config", {})
                lora_base_path = global_config.get("lora_base_path", "")
                default_task_type = global_config.get("default_task_type", "multi_task")
                lora_final_dir = global_config.get("lora_final_dir", "final")
                task_type = scenario.get("task_type", default_task_type)
                
                datasets = scenario.get("datasets", [])
                if datasets and lora_base_path:
                    dataset_file = datasets[0]
                    dataset_name = os.path.splitext(dataset_file)[0]
                    dataset_name = dataset_name.replace("_test", "")
                    model_key = scenario.get('model', '')
                    
                    auto_lora_path = os.path.join(
                        lora_base_path,
                        model_key,
                        dataset_name,
                        task_type,
                        lora_final_dir
                    )
                    print(f"  LoRA路径: {auto_lora_path} (自动拼接)")
        
        print(f"  数据集: {scenario.get('datasets', global_settings.get('default_datasets', []))}")
        
        if GRAMMAR_SUPPORT:
            grammar_path = get_grammar_path_for_template(scenario['template'])
            if grammar_path:
                print(f"  语法文件: {grammar_path}")
            else:
                print(f"  语法文件: 无匹配")
    print("=" * 80)
    
    retry_config = global_settings.get("retry", {})
    retry_enabled = retry_config.get("enabled", True)
    retry_wait_minutes = retry_config.get("wait_minutes", 20)
    max_attempts = retry_config.get("max_attempts", 3)
    
    all_results = []
    script_dir = Path(args.config).parent.parent
    evaluate_script = script_dir / "src" / "evaluate.py"
    
    failed_scenarios = []
    attempt = 0
    
    while attempt < max_attempts:
        attempt += 1
        scenarios_to_execute = failed_scenarios if failed_scenarios else filtered_scenarios
        failed_scenarios = []
        
        if attempt > 1:
            print("\n" + "=" * 80)
            print(f"重试第 {attempt - 1} 次")
            print("=" * 80)
            print(f"失败场景数: {len(scenarios_to_execute)}")
            if retry_enabled:
                print(f"等待 {retry_wait_minutes} 分钟后重试...")
                time.sleep(retry_wait_minutes * 60)
        
        for idx, scenario in enumerate(scenarios_to_execute, 1):
            print("\n" + "=" * 80)
            print(f"开始执行场景 [{idx}/{len(scenarios_to_execute)}]: {scenario['name']}")
            if attempt > 1:
                print(f"(重试第 {attempt - 1} 次)")
            print("=" * 80)
            
            scenario_result = execute_scenario(
                scenario=scenario,
                evaluate_script=evaluate_script,
                config_path=args.config,
                models_config=models_config,
                global_settings=global_settings,
                extra_args=args.extra_args,
                script_dir=script_dir,
                multi_config=multi_config,
            )
            
            all_results.append(scenario_result)
            
            if not scenario_result["success"]:
                failed_scenarios.append(scenario)
        
        if not failed_scenarios:
            print("\n所有场景执行成功！")
            break
        
        if not retry_enabled:
            print(f"\n重试功能已禁用，{len(failed_scenarios)} 个场景失败")
            break
        
        if attempt >= max_attempts:
            print(f"\n已达到最大重试次数 {max_attempts}，{len(failed_scenarios)} 个场景仍然失败")
            break
    
    print("\n" + "=" * 80)
    print("批量测试摘要")
    print("=" * 80)
    
    success_count = sum(1 for r in all_results if r["success"])
    print(f"总场景数: {len(all_results)}")
    print(f"成功: {success_count}")
    print(f"失败: {len(all_results) - success_count}")
    
    print("\n详细结果:")
    for result in all_results:
        status = "✓ 成功" if result["success"] else "✗ 失败"
        grammar_info = f", 语法: {result['grammar_path']}" if result.get('grammar_path') else ""
        datasets_info = f", 数据集: {result.get('datasets', [])}"
        print(f"  [{status}] {result['scenario_name']} - 模型: {result.get('model', 'N/A')}, "
              f"模板: {result['template']}, LoRA: {result['use_lora']}{grammar_info}{datasets_info}, "
              f"耗时: {result['elapsed_seconds']:.2f}s")
    
    if global_settings.get("generate_comparison_report", True):
        result_dir = main_config.get("eval", {}).get("result_dir", "results")
        os.makedirs(result_dir, exist_ok=True)
        
        report_path = os.path.join(
            result_dir,
            f"multi_test_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        )
        
        report = {
            "timestamp": datetime.now().isoformat(),
            "total_scenarios": len(all_results),
            "success_count": success_count,
            "scenarios": all_results,
        }
        
        with open(report_path, "w") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        
        print(f"\n批量测试报告已保存至: {report_path}")
    
    print("=" * 80)
    
    if success_count < len(all_results):
        sys.exit(1)


if __name__ == "__main__":
    main()
PYTHON_SCRIPT

python "$TEMP_SCRIPT" \
    --multi-config "$MULTI_CONFIG_FILE" \
    --global-settings "$GLOBAL_SETTINGS_FILE" \
    --config "$CONFIG_FILE" \
    --scenarios "${SCENARIOS[@]}" \
    "${EXTRA_ARGS[@]}"
