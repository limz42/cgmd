#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
按模型和数据集分别训练的入口脚本
支持通过注册表选择模型和数据集，自动管理GPU切换和OOM重试
"""

import argparse
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.config import deep_update, load_config_from_registry
from src.gpu_manager import set_gpu_device, train_with_gpu_fallback
from src.registry import get_gpu_config, list_available_datasets, list_available_models

PROJECT_ROOT = Path(__file__).resolve().parent


def setup_logging(logging_dir: str, debug_log_dir: str) -> None:
    """
    配置日志系统

    Args:
        logging_dir: 日志目录
        debug_log_dir: 调试日志目录
    """
    os.makedirs(logging_dir, exist_ok=True)
    os.makedirs(debug_log_dir, exist_ok=True)

    log_format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    log_file = os.path.join(logging_dir, f"train_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")

    logging.basicConfig(
        level=logging.INFO,
        format=log_format,
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_file, encoding="utf-8"),
        ],
    )

    logging.getLogger("transformers").setLevel(logging.WARNING)
    logging.getLogger("datasets").setLevel(logging.WARNING)


def _build_model_args(config: dict):
    """
    根据配置构造LLaMA-Factory的ModelArguments

    Args:
        config: 配置字典

    Returns:
        ModelArguments实例
    """
    import torch
    from llamafactory.hparams import ModelArguments

    model_config = config["model"]
    # 相对 model_name 拼 MODEL_ROOT 绝对路径（迁移机器设 env DDST_MODEL_ROOT；默认向后兼容）
    _mn = model_config.get("model_name", "")
    if _mn and not os.path.isabs(_mn):
        model_config["model_name"] = os.path.join(
            os.environ.get("DDST_MODEL_ROOT", "/workspace/models"), _mn)
    lora_config = config["lora"]
    training_config = config["training"]

    quantization_bit = 4 if model_config.get("load_in_4bit", True) else None

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }
    compute_dtype = dtype_map.get(model_config.get("dtype"))
    if compute_dtype is None:
        if training_config.get("bf16", True):
            compute_dtype = torch.bfloat16
        elif training_config.get("fp16", False):
            compute_dtype = torch.float16

    model_args = ModelArguments(
        model_name_or_path=model_config["model_name"],
        quantization_bit=quantization_bit,
    )
    model_args.compute_dtype = compute_dtype
    model_args.model_max_length = model_config.get("max_seq_length", 2048)

    from llamafactory.extras.constants import AttentionFunction

    attn_to_flash = {
        "flash_attention_2": AttentionFunction.FA2,
        "sdpa": AttentionFunction.SDPA,
        "eager": AttentionFunction.DISABLED,
    }

    attn_implementation = model_config.get("attn_implementation", None)
    if attn_implementation:
        flash_attn_value = attn_to_flash.get(attn_implementation)
        if flash_attn_value:
            model_args.flash_attn = flash_attn_value
            logger = logging.getLogger(__name__)
            logger.info(f"使用注意力机制实现: {attn_implementation}")
        else:
            logger = logging.getLogger(__name__)
            logger.warning(f"未知的注意力实现: {attn_implementation}")

    if quantization_bit is not None and torch.cuda.is_available():
        model_args.device_map = {"": torch.cuda.current_device()}

    use_gc = lora_config.get("use_gradient_checkpointing", True)
    if isinstance(use_gc, str):
        use_gc = use_gc.lower() not in ("false", "0", "none")
    model_args.disable_gradient_checkpointing = not use_gc

    return model_args


def _build_finetuning_args(config: dict):
    """
    根据配置构造LLaMA-Factory的FinetuningArguments

    Args:
        config: 配置字典

    Returns:
        FinetuningArguments实例
    """
    from llamafactory.hparams import FinetuningArguments

    lora_config = config["lora"]

    target_modules = lora_config.get("target_modules", ["q_proj", "v_proj"])
    lora_target = ",".join(target_modules) if isinstance(target_modules, list) else target_modules

    finetuning_args = FinetuningArguments(
        finetuning_type="lora",
        lora_rank=lora_config["r"],
        lora_alpha=lora_config["lora_alpha"],
        lora_dropout=lora_config.get("lora_dropout", 0),
        lora_target=lora_target,
        use_rslora=lora_config.get("use_rslora", False),
    )

    return finetuning_args


def load_model_and_tokenizer(config: dict):
    """
    使用LLaMA-Factory加载模型和分词器，LoRA在模型加载时自动应用

    Args:
        config: 配置字典

    Returns:
        (model, tokenizer)
    """
    from llamafactory.model import load_tokenizer, load_model

    model_config = config["model"]
    logger = logging.getLogger(__name__)

    logger.info(f"加载模型: {model_config['model_name']}")

    model_args = _build_model_args(config)
    finetuning_args = _build_finetuning_args(config)

    tokenizer_module = load_tokenizer(model_args)
    tokenizer = tokenizer_module["tokenizer"]

    model = load_model(tokenizer, model_args, finetuning_args, is_trainable=True)

    # 方案K Stage-2：从 A0 adapter 续训，注入已有 LoRA 权重
    init_adapter = config.get("init_adapter")
    if init_adapter:
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        adapter_dir = Path(init_adapter)
        st_path = adapter_dir / "adapter_model.safetensors"
        if not st_path.exists():
            raise FileNotFoundError(f"init_adapter safetensors 不存在: {st_path}")
        sd = load_file(str(st_path))
        set_peft_model_state_dict(model, sd)
        logger.info(f"方案K: 已从 {st_path} 加载 init_adapter 权重 ({len(sd)} keys)")

    logger.info("模型和分词器加载完成（LoRA已自动应用）")

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    if tokenizer.eos_token_id != model.config.eos_token_id:
        logger.warning(f"Tokenizer eos_token_id ({tokenizer.eos_token_id}) != model eos_token_id ({model.config.eos_token_id}), aligning...")
        tokenizer.eos_token_id = model.config.eos_token_id
        tokenizer.eos_token = tokenizer.convert_ids_to_tokens(tokenizer.eos_token_id)

    if tokenizer.bos_token_id != model.config.bos_token_id:
        logger.warning(f"Tokenizer bos_token_id ({tokenizer.bos_token_id}) != model bos_token_id ({model.config.bos_token_id}), aligning...")
        tokenizer.bos_token_id = model.config.bos_token_id
        tokenizer.bos_token = tokenizer.convert_ids_to_tokens(tokenizer.bos_token_id)

    logger.info(f"Tokenizer配置: PAD={tokenizer.pad_token_id}, EOS={tokenizer.eos_token_id}, BOS={tokenizer.bos_token_id}")
    logger.info(f"Model配置: vocab_size={model.config.vocab_size}, EOS={model.config.eos_token_id}, BOS={model.config.bos_token_id}")

    return model, tokenizer


def run_training(config: Dict[str, Any]) -> None:
    """
    执行单次训练流程

    Args:
        config: 完整训练配置字典
    """
    from src.data_utils import prepare_data
    from src.mlflow_utils import (
        end_mlflow_run,
        generate_run_name,
        log_config_file,
        log_hyperparameters,
        log_model_artifacts,
        log_prompts,
        log_training_stats,
        setup_mlflow,
    )
    from src.trainer import create_trainer, get_resume_checkpoint

    logger = logging.getLogger(__name__)
    total_start_time = time.time()

    model_name = config.get("_model_name", "unknown")
    dataset_name = config.get("_dataset_name", "unknown")

    logger.info("=" * 60)
    logger.info("按模型和数据集分别训练")
    logger.info(f"模型: {model_name}")
    logger.info(f"数据集: {dataset_name}")
    logger.info(f"训练模式: {config['train_mode']}")
    logger.info(f"任务权重: {config.get('task_weights', [])}")
    logger.info(f"训练样本数量限制(train_samples): {config['data'].get('train_samples')}")
    logger.info(f"数据缓存启用: {config['data'].get('cache', {}).get('enabled', False)}")
    logger.info(f"适配器输出目录: {config['output']['output_dir']}")
    logger.info("=" * 60)

    step_start = time.time()
    model, tokenizer = load_model_and_tokenizer(config)
    logger.info(f"[耗时] 加载模型耗时: {time.time() - step_start:.2f}秒")

    # KL 锚定：加载冻结的 A0 reference model
    kl_anchor = config.get("kl_anchor")
    kl_weight = config.get("kl_weight", 0.0)
    ref_model = None
    if kl_anchor:
        import torch as _torch
        logger.info(f"KL 锚定: 加载冻结参考模型 from {kl_anchor} (λ={kl_weight})")
        step_start = time.time()
        model_args = _build_model_args(config)
        finetuning_args = _build_finetuning_args(config)
        from llamafactory.model import load_model
        # is_trainable=True 才会被 llamafactory 套上 LoRA wrapper（PeftModel），
        # 否则 set_peft_model_state_dict 找不到 peft_config。下方 .eval()+requires_grad_(False) 负责冻结。
        ref_model = load_model(tokenizer, model_args, finetuning_args, is_trainable=True)
        # 注入 A0 LoRA 权重
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        adapter_dir = Path(kl_anchor)
        st_path = adapter_dir / "adapter_model.safetensors"
        if not st_path.exists():
            raise FileNotFoundError(f"kl_anchor safetensors 不存在: {st_path}")
        sd = load_file(str(st_path))
        set_peft_model_state_dict(ref_model, sd)
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)
        ref_mb = _torch.cuda.memory_allocated() / 1024**3
        ref_reserved = _torch.cuda.memory_reserved() / 1024**3
        logger.info(
            f"KL 锚定: 已加载 A0 reference model ({len(sd)} keys), "
            f"CUDA allocated={ref_mb:.1f}GB, reserved={ref_reserved:.1f}GB, "
            f"[耗时] {time.time() - step_start:.2f}秒"
        )
        # 释放 model_args/finetuning_args 对象，避免误用
        del model_args, finetuning_args

    step_start = time.time()
    logger.info("开始准备数据...")
    train_dataset, eval_dataset, stats = prepare_data(config, tokenizer)
    logger.info(f"[耗时] 准备数据耗时: {time.time() - step_start:.2f}秒")

    train_samples = stats.get("train_samples", 0)
    run_name = generate_run_name(
        model_name=model_name,
        dataset_name=dataset_name,
        train_samples=train_samples,
    )
    config["mlflow"]["run_name"] = run_name
    logger.info(f"MLflow运行名: {run_name}")

    step_start = time.time()
    run_id = setup_mlflow(config)
    logger.info(f"[耗时] 设置MLflow耗时: {time.time() - step_start:.2f}秒")

    if run_id:
        step_start = time.time()
        log_hyperparameters(config, run_id)
        log_config_file(config.get("_model_config_path", ""), run_id)
        log_prompts(str(PROJECT_ROOT / "prompts"), run_id)
        log_training_stats(stats, run_id)
        logger.info(f"[耗时] 上报MLflow超参数和配置耗时: {time.time() - step_start:.2f}秒")

    step_start = time.time()
    logger.info("创建训练器...")
    downstream_test_samples = stats.get("downstream_test_samples")
    trainer = create_trainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        config=config,
        downstream_test_samples=downstream_test_samples,
        mlflow_run_id=run_id,
        ref_model=ref_model,
        kl_weight=kl_weight,
    )
    logger.info(f"[耗时] 创建训练器耗时: {time.time() - step_start:.2f}秒")

    resume_checkpoint = get_resume_checkpoint(config)
    if resume_checkpoint:
        logger.info(f"从checkpoint恢复训练: {resume_checkpoint}")

    step_start = time.time()
    logger.info("开始训练...")
    train_result = trainer.train(resume_from_checkpoint=resume_checkpoint)
    logger.info(f"[耗时] 训练耗时: {time.time() - step_start:.2f}秒")

    step_start = time.time()
    metrics = train_result.metrics
    trainer.log_metrics("train", metrics)
    trainer.save_metrics("train", metrics)
    logger.info(f"训练完成，训练loss: {metrics.get('train_loss', 'N/A')}")
    logger.info(f"[耗时] 记录训练指标耗时: {time.time() - step_start:.2f}秒")

    step_start = time.time()
    logger.info("评估模型...")
    eval_metrics = trainer.evaluate()
    trainer.log_metrics("eval", eval_metrics)
    trainer.save_metrics("eval", eval_metrics)
    logger.info(f"评估完成，评估loss: {eval_metrics.get('eval_loss', 'N/A')}")
    logger.info(f"[耗时] 评估模型耗时: {time.time() - step_start:.2f}秒")

    step_start = time.time()
    logger.info("保存模型...")
    output_dir = config["output"]["output_dir"]
    final_model_dir = os.path.join(output_dir, "final")
    trainer.save_model(final_model_dir)
    logger.info(f"模型已保存到: {final_model_dir}")
    logger.info(f"[耗时] 保存模型耗时: {time.time() - step_start:.2f}秒")

    if run_id:
        step_start = time.time()
        log_model_artifacts(final_model_dir, run_id)
        logger.info(f"[耗时] 上报模型产物到MLflow耗时: {time.time() - step_start:.2f}秒")

    step_start = time.time()
    end_mlflow_run(run_id)
    logger.info(f"[耗时] 结束MLflow运行耗时: {time.time() - step_start:.2f}秒")

    logger.info("=" * 60)
    logger.info(f"模型 {model_name} + 数据集 {dataset_name} 训练完成！")
    logger.info(f"[总耗时] 整个训练流程耗时: {time.time() - total_start_time:.2f}秒")
    logger.info("=" * 60)

    test_config = config.get("testing", {})
    if test_config.get("enabled", False):
        step_start = time.time()
        logger.info("开始执行自动测试...")
        from src.testing.evaluator import run_test_after_training
        test_result = run_test_after_training(
            config=config,
            model_name=model_name,
            dataset_name=dataset_name,
        )
        logger.info(f"[耗时] 自动测试耗时: {time.time() - step_start:.2f}秒")
        if test_result:
            logger.info("自动测试完成")
        else:
            logger.info("自动测试未执行或失败")


def build_train_argument_parser() -> argparse.ArgumentParser:
    """
    构建训练入口的命令行参数解析器

    Returns:
        ArgumentParser实例
    """
    parser = argparse.ArgumentParser(description="按模型和数据集分别训练")

    parser.add_argument(
        "--model", type=str, default=None,
        help="模型名称（需在registry.yaml中注册），不指定则训练所有注册模型"
    )
    parser.add_argument(
        "--dataset", type=str, default=None,
        help="数据集名称（需在registry.yaml中注册），不指定则使用所有注册数据集"
    )
    parser.add_argument(
        "--registry", type=str, default="config/registry.yaml",
        help="注册表配置文件路径"
    )
    parser.add_argument(
        "--base_config", type=str, default="config/config.yaml",
        help="基础配置文件路径"
    )
    parser.add_argument(
        "--train_mode", type=str, default=None,
        choices=["multi_loss", "multi_task"],
        help="训练模式: multi_loss(多损失函数加权) 或 multi_task(多任务联合)"
    )
    parser.add_argument(
        "--learning_rate", type=float, default=None,
        help="学习率（覆盖模型配置）"
    )
    parser.add_argument(
        "--num_epochs", type=int, default=None,
        help="训练轮数（覆盖模型配置）"
    )
    parser.add_argument(
        "--train_samples", type=int, default=None,
        help="训练样本数量限制（覆盖配置文件中的train_samples）"
    )
    parser.add_argument(
        "--no_gpu_fallback", action="store_true",
        help="禁用GPU自动切换和OOM重试机制"
    )
    parser.add_argument(
        "--gpu", type=int, default=None,
        help="指定物理GPU ID（覆盖 registry default_gpu；--no_gpu_fallback 时生效）"
    )
    parser.add_argument(
        "--force_rebuild_cache", action="store_true",
        help="强制重建数据缓存，忽略已有缓存"
    )
    parser.add_argument(
        "--structure_weighted", action="store_true",
        help="方案A：启用结构 token 加权损失（structure_weighted_loss.enabled=True，即 A1）"
    )
    parser.add_argument(
        "--output_dir", type=str, default=None,
        help="adapter 输出目录覆盖（output.output_dir）"
    )
    # ---------------- 训练加速相关（等价超参，不改变论文口径时可安全使用） -------------
    parser.add_argument(
        "--batch_size", type=int, default=None,
        help="单卡 micro-batch（覆盖 training.train_batch_size；与 --grad_accum 联动保持等效批大小）"
    )
    parser.add_argument(
        "--grad_accum", type=int, default=None,
        help="梯度累积步数（覆盖 training.gradient_accumulation_steps）"
    )
    parser.add_argument(
        "--no_grad_checkpointing", action="store_true",
        help="关闭 gradient checkpointing（约省 25-30%% 时间，但显存 +10-15GB）"
    )
    parser.add_argument(
        "--max_seq_length", type=int, default=None,
        help="覆盖 model.max_seq_length（数据实际长度远小于 2048 时可降低以提速）"
    )
    parser.add_argument(
        "--attn", choices=["flash_attention_2", "sdpa", "eager"], default=None,
        help="注意力实现（flash_attention_2 需先安装 flash-attn，否则自动回退 sdpa）"
    )
    parser.add_argument(
        "--dataloader_workers", type=int, default=None,
        help="DataLoader 工作进程数（默认 0）"
    )
    parser.add_argument(
        "--group_by_length", action="store_true",
        help="按长度分桶组 batch（减少动态 padding 浪费，序列长度方差大时提速明显）"
    )
    parser.add_argument(
        "--eval_steps", type=int, default=None,
        help="训练内验证间隔（0=关闭训练内验证，可省数分钟/次）"
    )
    parser.add_argument(
        "--no_4bit", action="store_true",
        help="关闭 4bit QLoRA，改用 bf16 LoRA（省去 bnb 反量化，显存 +10GB 左右；"
             "注意与论文 QLoRA 设定不同，建议仅用于超参扫描，正式结果需复核）"
    )
    parser.add_argument(
        "--tasks", nargs="+", default=None,
        help="只启用这些任务（按 name，如 dag reasoning combined）。用于消融："
             "`--tasks combined` 即论文 Table 2 的 w/o multi-task learning"
    )
    parser.add_argument(
        "--task_weights", nargs="+", type=float, default=None,
        help="覆盖任务损失权重 λ（按 task_type 顺序），如论文的 0.35 0.35 0.30"
    )
    parser.add_argument(
        "--missing_pairs", type=str, default=None,
        help="方案K：missing_pairs JSON 路径（启用 structure_weighted_loss）"
    )
    parser.add_argument(
        "--high_weight", type=float, default=None,
        help="方案K：覆盖 structure_weighted_loss.high_weight（默认 2.5）"
    )
    parser.add_argument(
        "--cap", type=float, default=0.25,
        help="方案K：boosted token 上限比例（默认 0.25）"
    )
    parser.add_argument(
        "--init_adapter", type=str, default=None,
        help="方案K Stage-2：从 A0 LoRA adapter 路径续训"
    )
    parser.add_argument(
        "--kl_anchor", type=str, default=None,
        help="KL 锚定：A0 adapter 路径，加载为冻结参考模型（防止 mistral 加权 CE 塌缩）"
    )
    parser.add_argument(
        "--kl_weight", type=float, default=None,
        help="KL 散度正则项权重（CLI 未传则从 model yaml scheme_k.kl_weight 读取；均无则 0=关）"
    )
    parser.add_argument(
        "--list", action="store_true",
        help="列出所有已注册的模型和数据集"
    )

    return parser


def collect_train_tasks(
    model_names: Optional[List[str]],
    dataset_names: Optional[List[str]],
    registry_path: str,
) -> List[tuple]:
    """
    收集需要执行的训练任务（模型×数据集组合）

    Args:
        model_names: 指定的模型名称列表，None表示使用所有注册模型
        dataset_names: 指定的数据集名称列表，None表示使用所有注册数据集
        registry_path: 注册表配置文件路径

    Returns:
        (model_name, dataset_name) 元组列表
    """
    if model_names is None:
        model_names = list_available_models(registry_path)
    if dataset_names is None:
        dataset_names = list_available_datasets(registry_path)

    tasks = []
    for model_name in model_names:
        for dataset_name in dataset_names:
            tasks.append((model_name, dataset_name))

    return tasks


def main():
    """主函数：按模型和数据集分别训练"""
    parser = build_train_argument_parser()
    args = parser.parse_args()

    if args.list:
        models = list_available_models(args.registry)
        datasets = list_available_datasets(args.registry)
        gpu_config = get_gpu_config(args.registry)

        print("=" * 60)
        print("已注册的模型:")
        for m in models:
            print(f"  - {m}")
        print("\n已注册的数据集:")
        for d in datasets:
            print(f"  - {d}")
        print(f"\nGPU配置:")
        print(f"  可用GPU: {gpu_config['available_gpus']}")
        print(f"  默认GPU: {gpu_config['default_gpu']}")
        print(f"  OOM重试等待: {gpu_config['oom_retry_wait_minutes']}分钟")
        print("=" * 60)
        return

    model_names = [args.model] if args.model else None
    dataset_names = [args.dataset] if args.dataset else None

    tasks = collect_train_tasks(model_names, dataset_names, args.registry)

    if not tasks:
        print("没有找到可训练的任务，请检查注册表配置")
        return

    gpu_config = get_gpu_config(args.registry)

    print("=" * 60)
    print(f"训练任务列表 ({len(tasks)} 个):")
    for i, (m, d) in enumerate(tasks, 1):
        print(f"  {i}. 模型: {m}, 数据集: {d}")
    print(f"\nGPU配置:")
    print(f"  可用GPU: {gpu_config['available_gpus']}")
    print(f"  默认GPU: {gpu_config['default_gpu']}")
    print(f"  OOM重试等待: {gpu_config['oom_retry_wait_minutes']}分钟")
    print(f"  GPU自动切换: {'禁用' if args.no_gpu_fallback else '启用'}")
    print("=" * 60)

    cli_overrides = {}
    _logger = logging.getLogger(__name__)
    if args.train_mode is not None:
        cli_overrides["train_mode"] = args.train_mode
    if args.learning_rate is not None:
        if "training" not in cli_overrides:
            cli_overrides["training"] = {}
        cli_overrides["training"]["learning_rate"] = args.learning_rate
    if args.num_epochs is not None:
        if "training" not in cli_overrides:
            cli_overrides["training"] = {}
        cli_overrides["training"]["num_epochs"] = float(args.num_epochs)
    if args.train_samples is not None:
        if "data" not in cli_overrides:
            cli_overrides["data"] = {}
        cli_overrides["data"]["train_samples"] = args.train_samples
    # ---- 训练加速相关覆盖 ----
    if args.batch_size is not None:
        cli_overrides.setdefault("training", {})["train_batch_size"] = args.batch_size
    if args.grad_accum is not None:
        cli_overrides.setdefault("training", {})["gradient_accumulation_steps"] = args.grad_accum
    if args.no_grad_checkpointing:
        cli_overrides.setdefault("lora", {})["use_gradient_checkpointing"] = False
    if args.max_seq_length is not None:
        cli_overrides.setdefault("model", {})["max_seq_length"] = args.max_seq_length
    if args.attn is not None:
        cli_overrides.setdefault("model", {})["attn_implementation"] = args.attn
    if args.dataloader_workers is not None:
        cli_overrides.setdefault("training", {})["dataloader_num_workers"] = args.dataloader_workers
    if args.eval_steps is not None:
        cli_overrides.setdefault("training", {})["eval_steps"] = args.eval_steps
    if args.no_4bit:
        cli_overrides.setdefault("model", {})["load_in_4bit"] = False
    if args.group_by_length:
        cli_overrides.setdefault("training", {})["group_by_length"] = True
    if args.force_rebuild_cache:
        if "data" not in cli_overrides:
            cli_overrides["data"] = {}
        if "cache" not in cli_overrides["data"]:
            cli_overrides["data"]["cache"] = {}
        cli_overrides["data"]["cache"]["force_rebuild"] = True
    if args.structure_weighted:
        cli_overrides["structure_weighted_loss"] = {"enabled": True}
    if args.task_weights is not None:
        # 显式 λ：覆盖由 tasks[*].weight 派生的权重（论文式 (8)）
        cli_overrides["task_weights"] = [float(w) for w in args.task_weights]
        cli_overrides["_task_weights_explicit"] = True
        _logger.info(f"task_weights 由 CLI 覆盖: {cli_overrides['task_weights']}")
    # 方案K: CLI --high_weight 未显式传时，从 model yaml 的 scheme_k.high_weight 读取
    _k_hw_from_model = None  # per-task loop 内注入
    if args.missing_pairs is not None and args.high_weight is None:
        cli_overrides["missing_pairs"] = args.missing_pairs
        # --missing_pairs 给定时自动启用 structure_weighted_loss
        sw = cli_overrides.setdefault("structure_weighted_loss", {})
        sw["enabled"] = True
        # high_weight 在 task loop 内从 model config 读取并注入
        if args.cap is not None:
            sw["cap"] = args.cap
    elif args.missing_pairs is not None:
        cli_overrides["missing_pairs"] = args.missing_pairs
        sw = cli_overrides.setdefault("structure_weighted_loss", {})
        sw["enabled"] = True
        sw["high_weight"] = args.high_weight
        if args.cap is not None:
            sw["cap"] = args.cap
        _logger.info(f"方案K high_weight: {args.high_weight} (source: cli)")
    if args.init_adapter is not None:
        cli_overrides["init_adapter"] = args.init_adapter
    if args.kl_anchor is not None:
        cli_overrides["kl_anchor"] = args.kl_anchor
    if args.kl_weight is not None:
        cli_overrides["kl_weight"] = args.kl_weight
    if args.output_dir is not None:
        cli_overrides["output"] = {"output_dir": args.output_dir}
    # 方案A实验：统一关闭 profiler/mlflow/resume，避免无关开销与续训串扰
    cli_overrides.setdefault("profiler", {})["enabled"] = False
    cli_overrides.setdefault("mlflow", {})["enabled"] = False
    cli_overrides.setdefault("resume", {})["enabled"] = False

    for task_idx, (model_name, dataset_name) in enumerate(tasks, 1):
        print(f"\n{'#' * 60}")
        print(f"# 任务 {task_idx}/{len(tasks)}: 模型={model_name}, 数据集={dataset_name}")
        print(f"{'#' * 60}")

        # 方案K: per-model 权重从 model yaml 的 scheme_k 段读取（各权重仅在对应 CLI 未传时读配置）
        if args.missing_pairs is not None:
            from src.config import load_yaml_config
            from src.registry import load_registry, get_model_config_path
            _reg = load_registry(args.registry)
            _model_cfg = load_yaml_config(get_model_config_path(_reg, model_name))
            _sk = _model_cfg.get("scheme_k", {})
            # high_weight
            if args.high_weight is None:
                _k_hw = _sk.get("high_weight")
                if _k_hw is not None:
                    cli_overrides.setdefault("structure_weighted_loss", {})["high_weight"] = _k_hw
                _logger.info(f"方案K high_weight: {_k_hw} (source: model_config)")
            # lr
            if args.learning_rate is None:
                _k_lr = _sk.get("lr")
                if _k_lr is not None:
                    cli_overrides.setdefault("training", {})["learning_rate"] = _k_lr
                    _logger.info(f"方案K lr: {_k_lr} (source: model_config)")
            # kl_weight（散度约束，可选；>0 自动以 init_adapter 作 ref anchor）
            if args.kl_weight is None:
                _k_kl = _sk.get("kl_weight")
                if _k_kl and _k_kl > 0:
                    cli_overrides["kl_weight"] = _k_kl
                    if "kl_anchor" not in cli_overrides and args.init_adapter:
                        cli_overrides["kl_anchor"] = args.init_adapter
                    _logger.info(f"方案K kl_weight: {_k_kl} (source: model_config, anchor=init_adapter)")

        config = load_config_from_registry(
            model_name=model_name,
            dataset_name=dataset_name,
            registry_path=args.registry,
            base_config_path=args.base_config,
            cli_overrides=cli_overrides if cli_overrides else None,
        )

        # 任务子集（消融）：--tasks combined 只保留 joint generation。
        if args.tasks:
            wanted = set(args.tasks)
            available = {t.get("name") for t in config.get("tasks", [])}
            unknown = wanted - available
            if unknown:
                raise SystemExit(f"未知任务: {sorted(unknown)}；可选: {sorted(available)}")
            for t in config.get("tasks", []):
                t["enabled"] = t.get("name") in wanted
            print(f"[tasks] 仅启用: {sorted(wanted)}（其余任务关闭）")

        setup_logging(config["output"]["logging_dir"], config["output"]["debug_log_dir"])

        if args.no_gpu_fallback:
            pinned_gpu = args.gpu if args.gpu is not None else gpu_config["default_gpu"]
            set_gpu_device(pinned_gpu)
            run_training(config)
        else:
            train_with_gpu_fallback(
                train_fn=run_training,
                available_gpus=gpu_config["available_gpus"],
                default_gpu=gpu_config["default_gpu"],
                oom_retry_wait_minutes=gpu_config["oom_retry_wait_minutes"],
                config=config,
            )

    print("\n" + "=" * 60)
    print(f"全部 {len(tasks)} 个训练任务完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()
