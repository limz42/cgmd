#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
因果图推理数据微调项目主入口
支持多损失函数加权训练和多任务联合训练两种模式
使用LLaMA-Factory框架加载模型和应用LoRA
支持按模型和数据集分别训练，适配器按模型/数据集分目录存储
"""

import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

from src.config import build_argument_parser, deep_update, load_config, load_config_from_registry
from src.data_utils import prepare_data
from src.gpu_manager import set_gpu_device, train_with_gpu_fallback
from src.registry import get_gpu_config
from src.trainer import create_trainer, get_resume_checkpoint
from src.mlflow_utils import (
    setup_mlflow,
    log_hyperparameters,
    log_training_stats,
    log_model_artifacts,
    log_config_file,
    log_prompts,
    end_mlflow_run,
    generate_run_name,
)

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


def _apply_output_dir_structure(config: Dict[str, Any], model_name: str, dataset_name: str) -> Dict[str, Any]:
    """
    根据模型、数据集名称和训练模式调整输出目录结构
    适配器存放路径: adapters/<model_name>/<dataset_name>/<train_mode>/
    日志存放路径: logs/<model_name>/<dataset_name>/<train_mode>/

    Args:
        config: 配置字典
        model_name: 模型名称
        dataset_name: 数据集名称

    Returns:
        调整后的配置字典
    """
    train_mode = config.get("train_mode", "multi_task")

    adapter_base_dir = config.get("output", {}).get("output_dir", "adapters")
    config["output"]["output_dir"] = str(Path(adapter_base_dir) / model_name / dataset_name / train_mode)

    logging_base_dir = config.get("output", {}).get("logging_dir", "logs")
    config["output"]["logging_dir"] = str(Path(logging_base_dir) / model_name / dataset_name / train_mode)

    debug_base_dir = config.get("output", {}).get("debug_log_dir", "logs/debug")
    config["output"]["debug_log_dir"] = str(Path(debug_base_dir) / model_name / dataset_name / train_mode)

    return config


def run_training(config: Dict[str, Any]) -> None:
    """
    执行训练流程

    Args:
        config: 完整训练配置字典
    """
    logger = logging.getLogger(__name__)

    model_name = config.get("_model_name", "")
    dataset_name = config.get("_dataset_name", "")

    logger.info("=" * 60)
    logger.info("因果图推理数据微调项目")
    if model_name and dataset_name:
        logger.info(f"模型: {model_name}")
        logger.info(f"数据集: {dataset_name}")
    logger.info(f"训练模式: {config['train_mode']}")
    logger.info(f"任务权重: {config.get('task_weights', [])}")
    logger.info(f"适配器输出目录: {config['output']['output_dir']}")
    logger.info("=" * 60)

    model, tokenizer = load_model_and_tokenizer(config)

    logger.info("开始准备数据...")
    train_dataset, eval_dataset, stats = prepare_data(config, tokenizer)

    train_samples = stats.get("train_samples", 0)
    run_name = generate_run_name(
        model_name=model_name,
        dataset_name=dataset_name,
        train_samples=train_samples,
    )
    config["mlflow"]["run_name"] = run_name
    logger.info(f"MLflow运行名: {run_name}")

    run_id = setup_mlflow(config)

    if run_id:
        log_hyperparameters(config, run_id)
        log_config_file(config.get("_config_path", ""), run_id)
        log_prompts(str(PROJECT_ROOT / "prompts"), run_id)
        log_training_stats(stats, run_id)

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
    )

    resume_checkpoint = get_resume_checkpoint(config)
    if resume_checkpoint:
        logger.info(f"从checkpoint恢复训练: {resume_checkpoint}")

    logger.info("开始训练...")
    train_result = trainer.train(resume_from_checkpoint=resume_checkpoint)

    metrics = train_result.metrics
    trainer.log_metrics("train", metrics)
    trainer.save_metrics("train", metrics)
    logger.info(f"训练完成，训练loss: {metrics.get('train_loss', 'N/A')}")

    logger.info("评估模型...")
    eval_metrics = trainer.evaluate()
    trainer.log_metrics("eval", eval_metrics)
    trainer.save_metrics("eval", eval_metrics)
    logger.info(f"评估完成，评估loss: {eval_metrics.get('eval_loss', 'N/A')}")

    logger.info("保存模型...")
    output_dir = config["output"]["output_dir"]
    final_model_dir = os.path.join(output_dir, "final")
    trainer.save_model(final_model_dir)
    logger.info(f"模型已保存到: {final_model_dir}")

    if run_id:
        log_model_artifacts(final_model_dir, run_id)

    end_mlflow_run(run_id)

    logger.info("=" * 60)
    if model_name and dataset_name:
        logger.info(f"模型 {model_name} + 数据集 {dataset_name} 训练完成！")
    else:
        logger.info("全部流程完成！")
    logger.info("=" * 60)

    test_config = config.get("testing", {})
    if test_config.get("enabled", False):
        logger.info("开始执行自动测试...")
        from src.testing.evaluator import run_test_after_training
        test_result = run_test_after_training(
            config=config,
            model_name=model_name or "default",
            dataset_name=dataset_name or "default",
        )
        if test_result:
            logger.info("自动测试完成")
        else:
            logger.info("自动测试未执行或失败")


def main():
    """主函数：训练流程入口，支持按模型和数据集分别训练"""
    parser = build_argument_parser()
    args = parser.parse_args()

    if args.model and args.dataset:
        config = load_config_from_registry(
            model_name=args.model,
            dataset_name=args.dataset,
            registry_path=args.registry,
        )
        config["_config_path"] = args.config
    else:
        config = load_config(args)
        config["_config_path"] = args.config

        if args.model or args.dataset:
            model_name = args.model or "default"
            dataset_name = args.dataset or "default"
            config = _apply_output_dir_structure(config, model_name, dataset_name)
            config["_model_name"] = model_name
            config["_dataset_name"] = dataset_name

            os.makedirs(config["output"]["output_dir"], exist_ok=True)
            os.makedirs(config["output"]["logging_dir"], exist_ok=True)
            os.makedirs(config["output"]["debug_log_dir"], exist_ok=True)

    setup_logging(config["output"]["logging_dir"], config["output"]["debug_log_dir"])

    gpu_config = get_gpu_config(args.registry)

    if args.no_gpu_fallback:
        set_gpu_device(gpu_config["default_gpu"])
        run_training(config)
    else:
        train_with_gpu_fallback(
            train_fn=run_training,
            available_gpus=gpu_config["available_gpus"],
            default_gpu=gpu_config["default_gpu"],
            oom_retry_wait_minutes=gpu_config["oom_retry_wait_minutes"],
            config=config,
        )


if __name__ == "__main__":
    main()
