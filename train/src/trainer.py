#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
训练模块：实现多损失函数加权训练和多任务联合训练的自定义Trainer
包含下游任务测试回调和最佳检查点保存
"""

import json
import logging
import os
import re
import shutil
import time
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, schedule

from transformers import DataCollatorForSeq2Seq, TrainerCallback, TrainingArguments

# trl 0.2x 把 SFTTrainer / SFTConfig 放在 trl.trainer.sft_{trainer,config}；
# 旧版本（<0.20）只在顶层导出 SFTTrainer，且没有 SFTConfig。这里做兼容导入，
# 避免在旧 venv 里 import 失败导致无法复用本文件的损失实现。
try:
    from trl.trainer.sft_trainer import SFTTrainer
except ImportError:  # pragma: no cover - 旧版 trl
    from trl import SFTTrainer

try:
    from trl.trainer.sft_config import SFTConfig
except ImportError:  # pragma: no cover - 旧版 trl 无 SFTConfig
    try:
        from trl import SFTConfig
    except ImportError:
        from transformers import TrainingArguments as SFTConfig


logger = logging.getLogger(__name__)


def extract_final_answer(text: str) -> Optional[str]:
    """
    从模型输出中提取Final Answer

    Args:
        text: 模型输出文本

    Returns:
        提取的答案字符串，未找到则返回None
    """
    if not text:
        return None

    patterns = [
        r'[Ff]inal\s*[Aa]nswer[:\s]*([^\n]+)',
        r'(?:答案是|答案为|答案)[:\s]*([^\n]+)',
    ]

    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            answer = match.group(1).strip()
            answer = re.sub(r'[`*#]', '', answer).strip()
            if answer:
                return answer

    return None


def normalize_answer(answer: Any) -> Optional[str]:
    """
    标准化答案格式用于对比

    Args:
        answer: 原始答案

    Returns:
        标准化后的答案字符串
    """
    if answer is None:
        return None

    if isinstance(answer, (int, float)):
        if answer == int(answer):
            return str(int(answer))
        return str(round(answer, 4))

    answer_str = str(answer).strip()
    answer_str = re.sub(r'[`*#\s]', '', answer_str)

    try:
        num = float(answer_str)
        if num == int(num):
            return str(int(num))
        return str(round(num, 4))
    except ValueError:
        return answer_str


def compute_downstream_accuracy(
    model: Any,
    tokenizer: Any,
    test_samples: List[Dict[str, Any]],
    combined_prompt_template: str,
    max_new_tokens: int = 512,
    batch_size: int = 16,
) -> Tuple[float, List[Dict[str, Any]]]:
    """
    计算下游任务（combined_response）的正确率

    Args:
        model: 模型实例
        tokenizer: 分词器实例
        test_samples: 测试样本列表
        combined_prompt_template: combined任务提示词模板
        max_new_tokens: 最大生成token数
        batch_size: 进度输出批次大小

    Returns:
        (正确率, 详细结果列表)
    """
    model.eval()
    correct = 0
    total = len(test_samples)
    results = []

    with torch.no_grad():
        for idx, sample in enumerate(test_samples, 1):
            question = sample.get("question", "")
            gold_answer = sample.get("gold_answer")

            prompt = combined_prompt_template.format(question=question)

            messages = [{"role": "user", "content": prompt}]
            input_text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

            inputs = tokenizer(input_text, return_tensors="pt").to(model.device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )

            generated_text = tokenizer.decode(
                outputs[0][inputs["input_ids"].shape[1]:],
                skip_special_tokens=True,
            )

            predicted_answer = extract_final_answer(generated_text)
            pred_normalized = normalize_answer(predicted_answer)
            gold_normalized = normalize_answer(gold_answer)

            is_match = False
            if pred_normalized is not None and gold_normalized is not None:
                try:
                    pred_num = float(pred_normalized)
                    gold_num = float(gold_normalized)
                    is_match = abs(pred_num - gold_num) < 1e-4
                except ValueError:
                    is_match = pred_normalized == gold_normalized

            if is_match:
                correct += 1

            results.append({
                "question": question,
                "gold_answer": gold_answer,
                "model_output": generated_text,
                "predicted_answer": predicted_answer,
                "is_correct": is_match,
            })

            if idx % batch_size == 0:
                logger.info(f"下游测试进度: {idx}/{total} ({idx/total*100:.1f}%), 当前正确率: {correct/idx:.4f}")

    accuracy = correct / total if total > 0 else 0.0
    logger.info(f"下游测试完成: {correct}/{total}, 正确率: {accuracy:.4f}")

    return accuracy, results


class DebugLoggingCallback(TrainerCallback):
    """
    调试日志回调：记录模型原始输入和输出到单独的调试日志文件
    """

    def __init__(self, debug_log_dir: str, log_interval: int = 100):
        """
        初始化调试日志回调

        Args:
            debug_log_dir: 调试日志目录
            log_interval: 日志记录间隔步数
        """
        self.debug_log_dir = debug_log_dir
        self.log_interval = log_interval
        self._log_file = None
        self._step_count = 0

    def on_train_begin(self, args, state, control, **kwargs):
        """训练开始时打开日志文件"""
        os.makedirs(self.debug_log_dir, exist_ok=True)
        log_path = os.path.join(self.debug_log_dir, "debug_io.log")
        self._log_file = open(log_path, "a", encoding="utf-8")
        self._log_file.write("=" * 80 + "\n")
        self._log_file.write("训练调试日志开始\n")
        self._log_file.write("=" * 80 + "\n")
        self._log_file.flush()

    def on_log(self, args, state, control, logs=None, **kwargs):
        """
        记录训练日志时，同时记录输入输出到调试日志

        Args:
            args: 训练参数
            state: 训练状态
            control: 训练控制
            logs: 日志字典
        """
        if self._log_file is None:
            return

        self._step_count = state.global_step
        if self._step_count % self.log_interval != 0:
            return

        if logs:
            self._log_file.write(f"\n--- Step {state.global_step} ---\n")
            for key, value in logs.items():
                self._log_file.write(f"{key}: {value}\n")
            self._log_file.flush()

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        """评估时记录指标"""
        if self._log_file and metrics:
            self._log_file.write(f"\n--- Evaluation Step {state.global_step} ---\n")
            for key, value in metrics.items():
                self._log_file.write(f"{key}: {value}\n")
            self._log_file.flush()

    def on_train_end(self, args, state, control, **kwargs):
        """训练结束时关闭日志文件"""
        if self._log_file:
            self._log_file.write("\n" + "=" * 80 + "\n")
            self._log_file.write("训练调试日志结束\n")
            self._log_file.write("=" * 80 + "\n")
            self._log_file.close()
            self._log_file = None


class InputOutputLoggingCallback(TrainerCallback):
    """
    输入输出记录回调：定期记录模型的原始输入文本和生成输出
    """

    def __init__(self, debug_log_dir: str, tokenizer, log_interval: int = 500):
        """
        初始化输入输出记录回调

        Args:
            debug_log_dir: 调试日志目录
            tokenizer: 分词器
            log_interval: 日志记录间隔步数
        """
        self.debug_log_dir = debug_log_dir
        self.tokenizer = tokenizer
        self.log_interval = log_interval

    def on_step_end(self, args, state, control, **kwargs):
        """每log_interval步记录一次输入输出"""
        if state.global_step % self.log_interval != 0:
            return

        model = kwargs.get("model")
        if model is None:
            return

        try:
            train_dataloader = kwargs.get("train_dataloader")
            if train_dataloader is None:
                return

            log_path = os.path.join(self.debug_log_dir, "model_io.log")
            os.makedirs(self.debug_log_dir, exist_ok=True)

            with open(log_path, "a", encoding="utf-8") as f:
                f.write(f"\n{'='*80}\n")
                f.write(f"Step {state.global_step} - 模型输入输出记录\n")
                f.write(f"{'='*80}\n")
                f.write(f"当前loss: {state.log_history[-1] if state.log_history else 'N/A'}\n")
                f.flush()
        except Exception as e:
            logger.warning(f"记录输入输出时出错: {e}")


class ProfilerCallback(TrainerCallback):
    """
    PyTorch Profiler回调：监控训练性能，只输出统计摘要（JSON格式）
    避免生成大型trace文件，仅保存关键性能统计数据
    """

    def __init__(
        self,
        output_dir: str = "logs/profiler",
        enabled: bool = True,
        activities: Optional[List[str]] = None,
        schedule_wait: int = 1,
        schedule_warmup: int = 1,
        schedule_active: int = 3,
        schedule_repeat: int = 1,
        top_k_events: int = 20,
        record_shapes: bool = False,
        profile_memory: bool = False,
        with_stack: bool = False,
        with_flops: bool = False,
        export_trace: bool = False,
        min_cpu_time_ms: float = 1.0,
        min_cuda_time_ms: float = 1.0,
    ):
        """
        初始化Profiler回调

        Args:
            output_dir: profiler输出目录
            enabled: 是否启用profiler
            activities: 监控的活动类型列表，可选"cpu"和"cuda"，None表示自动检测
            schedule_wait: 调度：跳过的初始步数
            schedule_warmup: 调度：预热步数
            schedule_active: 调度：活跃记录步数
            schedule_repeat: 调度：重复次数，1表示只记录一次
            top_k_events: 输出耗时最长的K个事件
            record_shapes: 是否记录张量形状信息
            profile_memory: 是否记录内存分配信息
            with_stack: 是否记录Python调用栈
            with_flops: 是否估算FLOPs
            export_trace: 是否导出完整的trace文件（文件很大，仅在详细调试时启用）
            min_cpu_time_ms: CPU事件最小记录时间阈值（毫秒），低于此值的事件不记录
            min_cuda_time_ms: CUDA事件最小记录时间阈值（毫秒），低于此值的事件不记录
        """
        self.output_dir = output_dir
        self.enabled = enabled
        self.schedule_wait = schedule_wait
        self.schedule_warmup = schedule_warmup
        self.schedule_active = schedule_active
        self.schedule_repeat = schedule_repeat
        self.top_k_events = top_k_events
        self.record_shapes = record_shapes
        self.profile_memory = profile_memory
        self.with_stack = with_stack
        self.with_flops = with_flops
        self.export_trace = export_trace
        self.min_cpu_time_ms = min_cpu_time_ms
        self.min_cuda_time_ms = min_cuda_time_ms

        if activities is None:
            self.activities = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
        else:
            self.activities = activities

        self._profiler = None
        self._start_time = None
        
        if self.export_trace:
            logger.warning("export_trace=True 会生成大型trace文件，建议仅在详细调试时启用")

    def _get_profiler_activities(self) -> List:
        """将字符串活动列表转为ProfilerActivity枚举列表"""
        activity_map = {
            "cpu": ProfilerActivity.CPU,
            "cuda": ProfilerActivity.CUDA,
        }
        return [activity_map[a] for a in self.activities if a in activity_map]

    def on_train_begin(self, args, state, control, **kwargs):
        """训练开始时启动profiler"""
        if not self.enabled:
            return

        os.makedirs(self.output_dir, exist_ok=True)

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            logger.info("CUDA同步完成，准备启动profiler")

        profiler_activities = self._get_profiler_activities()

        profiler_schedule = schedule(
            wait=self.schedule_wait,
            warmup=self.schedule_warmup,
            active=self.schedule_active,
            repeat=self.schedule_repeat,
        )

        self._profiler = torch.profiler.profile(
            activities=profiler_activities,
            schedule=profiler_schedule,
            record_shapes=self.record_shapes,
            profile_memory=self.profile_memory,
            with_stack=self.with_stack,
            with_flops=self.with_flops,
            on_trace_ready=lambda p: None,
        )
        self._profiler.__enter__()
        self._start_time = datetime.now()
        logger.info(f"PyTorch Profiler已启动，输出目录: {self.output_dir}")
        logger.info(f"  监控活动: {self.activities}")
        logger.info(f"  调度策略: wait={self.schedule_wait}, warmup={self.schedule_warmup}, active={self.schedule_active}, repeat={self.schedule_repeat}")
        logger.info(f"  CUDA时间追踪: {'启用' if 'cuda' in self.activities else '禁用'}")

    def on_step_end(self, args, state, control, **kwargs):
        """每步结束时推进profiler调度"""
        if self._profiler is not None:
            self._profiler.step()

    def on_train_end(self, args, state, control, **kwargs):
        """训练结束时停止profiler并导出统计摘要"""
        if self._profiler is not None:
            profiler_start = time.time()
            logger.info("[Profiler] 开始停止profiler并提取统计摘要...")

            step_start = time.time()
            self._profiler.__exit__(None, None, None)
            logger.info(f"[Profiler耗时] 停止profiler耗时: {time.time() - step_start:.2f}秒")

            end_time = datetime.now()
            duration_seconds = (end_time - self._start_time).total_seconds() if self._start_time else 0

            if self.export_trace:
                step_start = time.time()
                trace_file = os.path.join(self.output_dir, "profiler_trace.json")
                try:
                    self._profiler.export_chrome_trace(trace_file)
                    logger.info(f"[Profiler耗时] 导出trace文件耗时: {time.time() - step_start:.2f}秒")
                    logger.info(f"Chrome trace文件已保存: {trace_file}")
                    logger.info("  可在 chrome://tracing 或 https://ui.perfetto.dev/ 中打开分析")
                except Exception as e:
                    logger.warning(f"导出trace文件失败: {e}")

            step_start = time.time()
            summary = self._extract_summary(duration_seconds)
            logger.info(f"[Profiler耗时] 提取统计摘要耗时: {time.time() - step_start:.2f}秒")

            step_start = time.time()
            summary_file = os.path.join(self.output_dir, "profiler_summary.json")
            with open(summary_file, "w", encoding="utf-8") as f:
                json.dump(summary, f, ensure_ascii=False, indent=2)
            logger.info(f"[Profiler耗时] 保存摘要文件耗时: {time.time() - step_start:.2f}秒")

            self._print_summary(summary)

            self._profiler = None
            logger.info(f"[Profiler耗时] Profiler总耗时: {time.time() - profiler_start:.2f}秒")
            logger.info(f"PyTorch Profiler统计摘要已保存: {summary_file}")

    def _extract_summary(self, duration_seconds: float) -> Dict[str, Any]:
        """
        从profiler提取统计摘要

        Args:
            duration_seconds: profiler运行时长

        Returns:
            统计摘要字典
        """
        summary = {
            "profiler_info": {
                "start_time": self._start_time.isoformat() if self._start_time else None,
                "duration_seconds": round(duration_seconds, 2),
                "activities": self.activities,
                "schedule": {
                    "wait": self.schedule_wait,
                    "warmup": self.schedule_warmup,
                    "active": self.schedule_active,
                    "repeat": self.schedule_repeat,
                },
            },
            "top_cpu_events": [],
            "top_cuda_events": [],
            "total_cpu_time_ms": 0,
            "total_cuda_time_ms": 0,
        }

        if self._profiler is None:
            logger.warning("Profiler实例为None，无法提取统计信息")
            return summary

        try:
            if torch.cuda.is_available():
                cuda_sync_start = time.time()
                torch.cuda.synchronize()
                logger.info(f"[Profiler耗时] CUDA同步耗时: {time.time() - cuda_sync_start:.2f}秒")

            key_avg_start = time.time()
            key_averages = self._profiler.key_averages()
            logger.info(f"[Profiler耗时] 获取key_averages耗时: {time.time() - key_avg_start:.2f}秒")
            if key_averages is None:
                logger.warning("key_averages返回None，无法提取统计信息")
                return summary

            cpu_events = []
            cuda_events = []
            total_cpu_time = 0
            total_cuda_time = 0
            filtered_cpu_count = 0
            filtered_cuda_count = 0

            for event_avg in key_averages:
                key = getattr(event_avg, "key", "unknown")
                count = getattr(event_avg, "count", 0) or 0
                
                cpu_time_total = getattr(event_avg, "cpu_time_total", 0) or 0
                cuda_time_total = getattr(event_avg, "cuda_time_total", 0) or 0
                self_cpu_time_total = getattr(event_avg, "self_cpu_time_total", 0) or 0
                self_cuda_time_total = getattr(event_avg, "self_cuda_time_total", 0) or 0

                event_info = {
                    "name": key,
                    "count": count,
                    "cpu_time_ms": round(cpu_time_total / 1000, 3),
                    "cuda_time_ms": round(cuda_time_total / 1000, 3),
                    "self_cpu_time_ms": round(self_cpu_time_total / 1000, 3),
                    "self_cuda_time_ms": round(self_cuda_time_total / 1000, 3),
                }

                if event_info["cpu_time_ms"] > 0:
                    total_cpu_time += event_info["cpu_time_ms"]
                    if event_info["self_cpu_time_ms"] >= self.min_cpu_time_ms:
                        cpu_events.append(event_info)
                    else:
                        filtered_cpu_count += 1

                if event_info["cuda_time_ms"] > 0:
                    total_cuda_time += event_info["cuda_time_ms"]
                    if event_info["self_cuda_time_ms"] >= self.min_cuda_time_ms:
                        cuda_events.append(event_info)
                    else:
                        filtered_cuda_count += 1

            cpu_events.sort(key=lambda x: x["self_cpu_time_ms"], reverse=True)
            cuda_events.sort(key=lambda x: x["self_cuda_time_ms"], reverse=True)

            summary["top_cpu_events"] = cpu_events[:self.top_k_events]
            summary["top_cuda_events"] = cuda_events[:self.top_k_events]
            summary["total_cpu_time_ms"] = round(total_cpu_time, 3)
            summary["total_cuda_time_ms"] = round(total_cuda_time, 3)

            logger.info(f"提取到 {len(cpu_events)} 个CPU事件 (过滤掉 {filtered_cpu_count} 个低耗时事件)")
            logger.info(f"提取到 {len(cuda_events)} 个CUDA事件 (过滤掉 {filtered_cuda_count} 个低耗时事件)")
            logger.info(f"总CPU时间: {total_cpu_time:.2f}ms, 总CUDA时间: {total_cuda_time:.2f}ms")

            if total_cuda_time == 0 and "cuda" in self.activities:
                logger.warning("CUDA时间追踪启用但未捕获到CUDA事件，可能原因：")
                logger.warning("  1. 训练过程主要在CPU上执行")
                logger.warning("  2. CUDA kernel启动是异步的，需要同步才能准确测量")
                logger.warning("  3. Profiler schedule配置可能导致未捕获到CUDA事件")

        except Exception as e:
            logger.warning(f"提取profiler统计信息时出错: {e}", exc_info=True)
            summary["error"] = str(e)

        return summary

    def _print_summary(self, summary: Dict[str, Any]) -> None:
        """
        打印统计摘要到日志

        Args:
            summary: 统计摘要字典
        """
        logger.info("=" * 60)
        logger.info("PyTorch Profiler 性能统计摘要")
        logger.info("=" * 60)
        logger.info(f"运行时长: {summary['profiler_info']['duration_seconds']}秒")
        logger.info(f"总CPU时间: {summary['total_cpu_time_ms']:.2f}ms")
        logger.info(f"总CUDA时间: {summary['total_cuda_time_ms']:.2f}ms")

        if summary["top_cpu_events"]:
            logger.info("-" * 40)
            logger.info(f"Top {len(summary['top_cpu_events'])} CPU事件 (按self_time排序):")
            for i, event in enumerate(summary["top_cpu_events"], 1):
                logger.info(f"  {i}. {event['name']}: {event['self_cpu_time_ms']:.2f}ms (count={event['count']})")

        if summary["top_cuda_events"]:
            logger.info("-" * 40)
            logger.info(f"Top {len(summary['top_cuda_events'])} CUDA事件 (按self_time排序):")
            for i, event in enumerate(summary["top_cuda_events"], 1):
                logger.info(f"  {i}. {event['name']}: {event['self_cuda_time_ms']:.2f}ms (count={event['count']})")

        logger.info("=" * 60)


class DownstreamTestCallback(TrainerCallback):
    """
    下游任务测试回调：在每次评估时执行combined_response任务测试
    计算正确率、保存最佳检查点、上报MLflow
    """

    def __init__(
        self,
        test_samples: List[Dict[str, Any]],
        combined_prompt_template: str,
        tokenizer: Any,
        output_dir: str,
        debug_log_dir: str,
        mlflow_run_id: Optional[str] = None,
        max_new_tokens: int = 512,
        batch_size: int = 16,
    ):
        """
        初始化下游任务测试回调

        Args:
            test_samples: 下游测试样本列表
            combined_prompt_template: combined任务提示词模板
            tokenizer: 分词器
            output_dir: 输出目录
            debug_log_dir: 调试日志目录
            mlflow_run_id: MLflow运行ID
            max_new_tokens: 最大生成token数
            batch_size: 批次大小
        """
        self.test_samples = test_samples
        self.combined_prompt_template = combined_prompt_template
        self.tokenizer = tokenizer
        self.output_dir = output_dir
        self.debug_log_dir = debug_log_dir
        self.mlflow_run_id = mlflow_run_id
        self.max_new_tokens = max_new_tokens
        self.batch_size = batch_size

        self.best_accuracy = 0.0
        self.best_step = 0
        self.best_checkpoint_dir = os.path.join(output_dir, "best_checkpoint")
        self.test_history = []
        self._trainer = None

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        """
        每次评估时执行下游任务测试

        Args:
            args: 训练参数
            state: 训练状态
            control: 训练控制
            metrics: 评估指标
        """
        if not self.test_samples:
            logger.warning("下游测试样本为空，跳过测试")
            return

        model = kwargs.get("model")
        if model is None:
            logger.warning("无法获取模型实例，跳过下游测试")
            return

        trainer = self._trainer
        if trainer is None:
            logger.warning("无法获取trainer实例，跳过下游测试")
            return

        logger.info(f"Step {state.global_step}: 开始执行下游任务测试...")

        try:
            accuracy, results = compute_downstream_accuracy(
                model=model,
                tokenizer=self.tokenizer,
                test_samples=self.test_samples,
                combined_prompt_template=self.combined_prompt_template,
                max_new_tokens=self.max_new_tokens,
                batch_size=self.batch_size,
            )
        except Exception as e:
            logger.error(f"下游任务测试失败: {e}", exc_info=True)
            return

        test_record = {
            "step": state.global_step,
            "accuracy": accuracy,
            "correct": sum(1 for r in results if r["is_correct"]),
            "total": len(results),
            "timestamp": datetime.now().isoformat(),
        }
        self.test_history.append(test_record)

        if metrics is not None:
            metrics["downstream_accuracy"] = accuracy

        logger.info(f"Step {state.global_step}: 下游任务正确率 = {accuracy:.4f} ({test_record['correct']}/{test_record['total']})")

        self._save_test_results(state.global_step, accuracy, results)

        self._log_to_mlflow(state.global_step, accuracy)

        if accuracy > self.best_accuracy:
            logger.info(f"Step {state.global_step}: 新的最佳正确率 {accuracy:.4f} > {self.best_accuracy:.4f}, 保存最佳检查点")
            self._save_best_checkpoint(args, state.global_step, accuracy)
            self.best_accuracy = accuracy
            self.best_step = state.global_step

    def _save_test_results(self, step: int, accuracy: float, results: List[Dict[str, Any]]) -> None:
        """
        保存测试结果到文件

        Args:
            step: 当前步数
            accuracy: 正确率
            results: 详细结果列表
        """
        results_dir = os.path.join(self.debug_log_dir, "downstream_test")
        os.makedirs(results_dir, exist_ok=True)

        results_file = os.path.join(results_dir, f"test_step_{step}.json")
        output = {
            "step": step,
            "accuracy": accuracy,
            "results": results,
        }
        with open(results_file, "w", encoding="utf-8") as f:
            json.dump(output, f, ensure_ascii=False, indent=2)

        history_file = os.path.join(results_dir, "test_history.json")
        with open(history_file, "w", encoding="utf-8") as f:
            json.dump(self.test_history, f, ensure_ascii=False, indent=2)

        logger.info(f"下游测试结果已保存: {results_file}")

    def _save_best_checkpoint(self, args, step: int, accuracy: float) -> None:
        """
        保存正确率最高的检查点

        Args:
            args: 训练参数
            step: 当前步数
            accuracy: 正确率
        """
        if os.path.exists(self.best_checkpoint_dir):
            shutil.rmtree(self.best_checkpoint_dir)

        os.makedirs(self.best_checkpoint_dir, exist_ok=True)

        checkpoint_src = os.path.join(args.output_dir, f"checkpoint-{step}")
        if os.path.exists(checkpoint_src):
            shutil.copytree(checkpoint_src, self.best_checkpoint_dir, dirs_exist_ok=True)
            logger.info(f"已复制检查点 {checkpoint_src} -> {self.best_checkpoint_dir}")
        else:
            logger.info(f"检查点 {checkpoint_src} 不存在，保存当前模型状态为最佳检查点")
            trainer = self._trainer
            if trainer is not None:
                trainer.save_model(self.best_checkpoint_dir)
                logger.info(f"已保存当前模型状态到 {self.best_checkpoint_dir}")
            else:
                logger.error("无法保存最佳检查点：trainer实例不可用")

        meta_file = os.path.join(self.best_checkpoint_dir, "best_checkpoint_meta.json")
        meta = {
            "step": step,
            "accuracy": accuracy,
            "timestamp": datetime.now().isoformat(),
        }
        with open(meta_file, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

    def _log_to_mlflow(self, step: int, accuracy: float) -> None:
        """
        上报测试正确率到MLflow

        Args:
            step: 当前步数
            accuracy: 正确率
        """
        if self.mlflow_run_id is None:
            return

        try:
            import mlflow

            mlflow.log_metric("downstream_accuracy", accuracy, step=step)
            logger.info(f"已上报下游正确率到MLflow: step={step}, accuracy={accuracy:.4f}")
        except Exception as e:
            logger.warning(f"上报MLflow失败: {e}")

    def on_train_end(self, args, state, control, **kwargs):
        """训练结束时输出最佳检查点信息"""
        if self.test_history:
            logger.info("=" * 60)
            logger.info("下游任务测试汇总:")
            logger.info(f"  最佳正确率: {self.best_accuracy:.4f} (Step {self.best_step})")
            logger.info(f"  最佳检查点: {self.best_checkpoint_dir}")
            logger.info(f"  测试历史: {len(self.test_history)} 次评估")
            logger.info("=" * 60)


class WeightedDataCollator(DataCollatorForSeq2Seq):
    """扩展 DataCollatorForSeq2Seq：额外把 label_weights / task_type 透传并 pad。

    - label_weights（逐 token 权重）按 batch 最大长度补 0.0，与 labels 对齐。
    - task_type（每样本标量）堆叠为 long tensor。
    其余 key 委托父类处理。当数据集无 label_weights 列时退化为父类行为。
    """

    def __call__(self, features, return_tensors=None):
        extra = {}
        for key in ("label_weights", "task_type"):
            if features and key in features[0]:
                extra[key] = [f.pop(key) for f in features]
        batch = super().__call__(features, return_tensors=return_tensors)
        if "task_type" in extra:
            batch["task_type"] = torch.tensor(extra["task_type"], dtype=torch.long)
        if "label_weights" in extra:
            max_len = batch["labels"].shape[1]
            padded = []
            for lw in extra["label_weights"]:
                arr = list(lw) + [0.0] * (max_len - len(lw))
                padded.append(arr[:max_len])
            batch["label_weights"] = torch.tensor(padded, dtype=torch.float32)
        return batch


class MultiLossTrainer(SFTTrainer):
    """
    多损失函数加权训练器
    支持对不同的任务类型应用不同的损失权重
    """

    def __init__(
        self,
        task_weights: Optional[List[float]] = None,
        ref_model=None,
        kl_weight: float = 0.0,
        *args,
        **kwargs,
    ):
        """
        初始化多损失函数训练器

        Args:
            task_weights: 各任务的损失权重列表，默认[0.4, 0.2, 0.4]
            ref_model: 冻结的参考模型（A0 adapter），用于 KL 正则化。None 时跳过 KL。
            kl_weight: KL 散度正则项权重（默认 0.0，即关闭）。
            *args: 传递给SFTTrainer的参数
            **kwargs: 传递给SFTTrainer的关键字参数
        """
        self.task_weights = task_weights or [0.4, 0.2, 0.4]
        self.ref_model = ref_model
        self.kl_weight = kl_weight
        self._kl_log_counter = 0
        super().__init__(*args, **kwargs)
        self._task_loss_accumulator = {i: 0.0 for i in range(len(self.task_weights))}
        self._task_count_accumulator = {i: 0 for i in range(len(self.task_weights))}

    @staticmethod
    def _chunked_ce(logits, labels, chunk: int = 1024):
        """分块计算逐 token 交叉熵，返回 (B, L-1) 的 ce，避免 (N, vocab) 级中间张量。

        gemma 词表 256k：不设块时 `F.cross_entropy(reduction="none")` 会为
        13.6k tokens 分配 ~14GB 的 log_softmax 缓冲区（显存 + 带宽双击）。
        """
        B, L, V = logits.shape
        logits_flat = logits[:, :-1, :].reshape(-1, V)
        labels_flat = labels[:, 1:].reshape(-1)
        out = torch.empty(logits_flat.size(0), device=logits.device, dtype=torch.float32)
        for i in range(0, logits_flat.size(0), chunk):
            j = min(i + chunk, logits_flat.size(0))
            out[i:j] = F.cross_entropy(
                logits_flat[i:j], labels_flat[i:j].clamp(min=0), reduction="none"
            )
        return out.view(B, L - 1)

    def compute_loss(
        self,
        model,
        inputs,
        return_outputs=False,
        num_items_in_batch=None,
    ):
        """
        计算加权损失：根据task_type对损失应用对应权重，并按token数量归一化

        Args:
            model: 模型
            inputs: 输入数据
            return_outputs: 是否返回模型输出
            num_items_in_batch: 批次中的项目数

        Returns:
            加权损失（和模型输出）
        """
        task_type = inputs.get("task_type", None)

        # label_weights 不参与 model.forward，单独取出
        label_weights = inputs.get("label_weights", None)
        model_inputs = {k: v for k, v in inputs.items()
                        if k not in ("task_type", "label_weights")}

        per_sample_task = None
        if isinstance(task_type, torch.Tensor) and task_type.dim() > 0 \
                and task_type.numel() == model_inputs["labels"].size(0):
            per_sample_task = task_type.to(model_inputs["labels"].device).long()

        single_task = (per_sample_task is not None
                       and per_sample_task.numel() > 0
                       and bool((per_sample_task == per_sample_task[0]).all()))

        # ---------- 快路径：无逐 token 权重 + batch 单任务 ----------
        # 直接使用模型在 forward 里算好的 fused loss（等价于 token 平均 CE），
        # 避免重复计算一次 256k 词表的 CE（gemma vocab=256000，reduction='none'
        # 会临时分配 (B*L, V) 量级缓冲区，是显存与带宽的主要开销）。
        if label_weights is None and single_task:
            outputs = model(**model_inputs)
            loss = outputs.loss
            tidx = int(per_sample_task[0].item())
            if 0 <= tidx < len(self.task_weights):
                weight = float(self.task_weights[tidx])
                loss = loss * weight
                self._task_loss_accumulator[tidx] += loss.detach().item()
                self._task_count_accumulator[tidx] += 1
            return (loss, outputs) if return_outputs else loss

        # ---------- 通用路径：需要逐 token 权重，或 batch 混合任务 ----------
        # 自己算 CE 时把 labels 从 forward 中去掉，避免模型再算一遍。
        labels_in = model_inputs.pop("labels")
        outputs = model(**model_inputs)
        logits = outputs.logits
        ce = self._chunked_ce(logits, labels_in)          # (B, L-1), fp32, 不占 (N,V) 缓冲

        if label_weights is not None:
            lw = label_weights[..., 1:].contiguous().to(ce.device).float()
        else:
            lw = (labels_in[..., 1:] != -100).to(ce.device).float()
        tok_loss = ce * lw

        if per_sample_task is not None:
            loss = torch.zeros((), device=ce.device, dtype=tok_loss.dtype)
            for t in torch.unique(per_sample_task):
                mask = per_sample_task == t
                task_loss = tok_loss[mask].sum() / lw[mask].sum().clamp(min=1e-6)
                tidx = int(t.item())
                if 0 <= tidx < len(self.task_weights):
                    weight = float(self.task_weights[tidx])
                    self._task_loss_accumulator[tidx] += (task_loss.detach() * weight).item()
                    self._task_count_accumulator[tidx] += int(mask.sum().item())
                else:
                    weight = 1.0
                loss = loss + weight * task_loss
        else:
            loss = tok_loss.sum() / lw.sum().clamp(min=1e-6)
            task_idx = None
            if isinstance(task_type, torch.Tensor) and task_type.numel() > 0:
                task_idx = int(task_type.reshape(-1)[0].item())
            elif isinstance(task_type, (list, tuple)) and len(task_type) > 0:
                task_idx = int(task_type[0])
            elif isinstance(task_type, (int, float)):
                task_idx = int(task_type)
            if task_idx is not None and 0 <= task_idx < len(self.task_weights):
                loss = loss * self.task_weights[task_idx]
                self._task_loss_accumulator[task_idx] += loss.item()
                self._task_count_accumulator[task_idx] += 1

        # KL 锚定到 A0 reference model（防止 mistral 加权 CE 导致分布漂移/早停作弊）
        if self.ref_model is not None and self.kl_weight > 0:
            with torch.no_grad():
                ref_out = self.ref_model(**model_inputs)
            ref_logits = ref_out.logits[..., :-1, :].contiguous()
            cur_logits = outputs.logits[..., :-1, :].contiguous()
            # 有效 token mask（与 CE 同样的 shift：labels[..., 1:] vs logits[..., :-1]）
            labels_shift = model_inputs["labels"][..., 1:].contiguous()
            valid_mask = (labels_shift != -100)
            # 前向 KL: KL(π_A0 ‖ π_θ) = sum(π_A0 * log(π_A0 / π_θ))
            # F.kl_div expects log-prob input, target (non-log) prob
            log_pi_theta = F.log_softmax(cur_logits, dim=-1)
            pi_ref = F.softmax(ref_logits, dim=-1).detach()
            per_token_kl = F.kl_div(
                log_pi_theta, pi_ref, reduction="none"
            ).sum(dim=-1)  # (batch, seq_len)
            if valid_mask.any():
                kl_loss = per_token_kl[valid_mask].mean()
            else:
                kl_loss = torch.tensor(0.0, device=loss.device)
            loss = loss + self.kl_weight * kl_loss
            # 每 50 步打印一次 kl_loss
            self._kl_log_counter += 1
            if self._kl_log_counter % 50 == 0:
                logger.info(
                    f"KL anchor (step {self._kl_log_counter}): "
                    f"kl_loss={kl_loss.item():.6f}, combined={loss.item():.6f}, "
                    f"λ={self.kl_weight}"
                )

        return (loss, outputs) if return_outputs else loss

    def log(self, logs: Dict[str, float], start_time: Optional[float] = None) -> None:
        """
        扩展日志记录，添加各任务的平均损失

        Args:
            logs: 日志字典
            start_time: 训练开始时间
        """
        for task_idx in range(len(self.task_weights)):
            count = self._task_count_accumulator[task_idx]
            if count > 0:
                avg_loss = self._task_loss_accumulator[task_idx] / count
                logs[f"task{task_idx}_avg_loss"] = round(avg_loss, 6)

        super().log(logs, start_time)

        for task_idx in range(len(self.task_weights)):
            self._task_loss_accumulator[task_idx] = 0.0
            self._task_count_accumulator[task_idx] = 0


def find_latest_checkpoint(output_dir: str) -> Optional[str]:
    """
    查找最新的checkpoint目录

    Args:
        output_dir: 输出目录

    Returns:
        最新checkpoint路径，如果没有则返回None
    """
    if not os.path.isdir(output_dir):
        return None

    checkpoints = []
    for entry in os.listdir(output_dir):
        if entry.startswith("checkpoint-"):
            checkpoint_path = os.path.join(output_dir, entry)
            if os.path.isdir(checkpoint_path):
                try:
                    step = int(entry.split("-")[1])
                    checkpoints.append((step, checkpoint_path))
                except (ValueError, IndexError):
                    continue

    if not checkpoints:
        return None

    checkpoints.sort(key=lambda x: x[0])
    latest = checkpoints[-1][1]
    logger.info(f"找到最新checkpoint: {latest}")
    return latest


def get_resume_checkpoint(config: Dict[str, Any]) -> Optional[str]:
    """
    获取续训的checkpoint路径

    Args:
        config: 配置字典

    Returns:
        checkpoint路径，如果不续训则返回None
    """
    resume_config = config.get("resume", {})
    if not resume_config.get("enabled", True):
        logger.info("断点续训已禁用")
        return None

    checkpoint_dir = resume_config.get("checkpoint_dir")
    if checkpoint_dir:
        if os.path.isdir(checkpoint_dir):
            logger.info(f"使用指定checkpoint: {checkpoint_dir}")
            return checkpoint_dir
        else:
            logger.warning(f"指定的checkpoint目录不存在: {checkpoint_dir}")
            return None

    output_dir = config["output"]["output_dir"]
    latest = find_latest_checkpoint(output_dir)
    if latest:
        logger.info(f"自动找到最新checkpoint: {latest}")
    else:
        logger.info("未找到已有checkpoint，将从头开始训练")
    return latest


def create_training_arguments(config: Dict[str, Any], train_dataset_length: int = 0) -> SFTConfig:
    """
    根据配置创建SFTConfig

    Args:
        config: 配置字典
        train_dataset_length: 训练数据集长度，用于计算warmup_steps

    Returns:
        SFTConfig实例
    """
    training_config = config["training"]
    output_config = config["output"]

    optim_args_str = training_config.get("optim_args", "")

    warmup_ratio = training_config.get("lr_scheduler_warmup_ratio", 0.1)
    if train_dataset_length > 0:
        total_steps = int(
            (training_config["num_epochs"] * train_dataset_length)
            / (training_config["train_batch_size"] * training_config["gradient_accumulation_steps"])
        )
        warmup_steps = int(total_steps * warmup_ratio)
        logger.info(f"总训练步数: {total_steps}, 预热步数: {warmup_steps} (warmup_ratio={warmup_ratio})")
    else:
        warmup_steps = int(warmup_ratio * 100)
        logger.warning(f"未提供训练数据集长度，使用默认warmup_steps: {warmup_steps}")

    max_seq_length = config["model"].get("max_seq_length", 2048)

    _eval_on = (training_config.get("eval_steps") or 0) > 0
    training_args = SFTConfig(
        output_dir=output_config["output_dir"],
        learning_rate=training_config["learning_rate"],
        per_device_train_batch_size=training_config["train_batch_size"],
        per_device_eval_batch_size=training_config["eval_batch_size"],
        seed=training_config["seed"],
        gradient_accumulation_steps=training_config["gradient_accumulation_steps"],
        optim=training_config["optimizer"],
        optim_args=optim_args_str if optim_args_str else None,
        lr_scheduler_type=training_config["lr_scheduler_type"],
        warmup_steps=warmup_steps,
        num_train_epochs=training_config["num_epochs"],
        weight_decay=training_config.get("weight_decay", 0.01),
        max_grad_norm=training_config.get("max_grad_norm", 1.0),
        fp16=training_config.get("fp16", False),
        bf16=training_config.get("bf16", True),
        logging_steps=training_config.get("logging_steps", 10),
        save_steps=training_config.get("save_steps", 100),
        # eval_steps<=0 时关闭训练内验证（每次验证约 3.4 min / 890 样本）
        eval_strategy=("no" if (training_config.get("eval_steps") or 0) <= 0 else "steps"),
        eval_steps=None if (training_config.get("eval_steps") or 0) <= 0
        else training_config.get("eval_steps", 100),
        dataloader_num_workers=int(training_config.get("dataloader_num_workers", 0) or 0),
        group_by_length=bool(training_config.get("group_by_length", False)),
        save_total_limit=training_config.get("save_total_limit", 3),
        report_to=["mlflow"] if config["mlflow"].get("enabled", True) else [],
        run_name=config["mlflow"].get("run_name"),
        remove_unused_columns=False,
        # 关闭训练内验证时不能再用 eval_loss 选最优/回载模型（否则 HF 报错）
        metric_for_best_model=("eval_loss" if _eval_on else None),
        greater_is_better=False if _eval_on else None,
        load_best_model_at_end=_eval_on,
        dataset_text_field="text",
        packing=False,
        max_length=max_seq_length,
    )

    return training_args


def create_trainer(
    model,
    tokenizer,
    train_dataset,
    eval_dataset,
    config: Dict[str, Any],
    formatting_func=None,
    downstream_test_samples: Optional[List[Dict[str, Any]]] = None,
    mlflow_run_id: Optional[str] = None,
    ref_model=None,
    kl_weight: float = 0.0,
) -> MultiLossTrainer:
    """
    创建多损失函数训练器

    Args:
        model: 模型
        tokenizer: 分词器
        train_dataset: 训练集
        eval_dataset: 验证集
        config: 配置字典
        formatting_func: 格式化函数
        downstream_test_samples: 下游测试样本列表
        mlflow_run_id: MLflow运行ID

    Returns:
        MultiLossTrainer实例
    """
    train_dataset_length = len(train_dataset) if train_dataset else 0
    training_args = create_training_arguments(config, train_dataset_length)

    task_weights = config.get("task_weights", [0.4, 0.2, 0.4])

    padding = config["model"].get("padding", "longest")
    data_collator = None
    if padding != "max_length":
        max_seq_length = config["model"].get("max_seq_length", 2048)
        data_collator = WeightedDataCollator(
            tokenizer=tokenizer,
            padding=True,
            max_length=max_seq_length,
            pad_to_multiple_of=8,
            label_pad_token_id=-100,
        )
        logger.info(f"使用WeightedDataCollator动态padding (pad_to_multiple_of=8, max_length={max_seq_length})")
    else:
        logger.info("使用固定长度padding(max_length)，无需DataCollator")

    trainer = MultiLossTrainer(
        task_weights=task_weights,
        ref_model=ref_model,
        kl_weight=kl_weight,
        model=model,
        processing_class=tokenizer,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
    )

    debug_log_dir = config["output"]["debug_log_dir"]
    debug_callback = DebugLoggingCallback(debug_log_dir)
    trainer.add_callback(debug_callback)

    io_callback = InputOutputLoggingCallback(debug_log_dir, tokenizer)
    trainer.add_callback(io_callback)

    profiler_config = config.get("profiler", {})
    if profiler_config.get("enabled", False):
        profiler_output_dir = profiler_config.get("output_dir", "logs/profiler")
        profiler_callback = ProfilerCallback(
            output_dir=profiler_output_dir,
            enabled=True,
            activities=profiler_config.get("activities", None),
            schedule_wait=profiler_config.get("schedule", {}).get("wait", 1),
            schedule_warmup=profiler_config.get("schedule", {}).get("warmup", 1),
            schedule_active=profiler_config.get("schedule", {}).get("active", 3),
            schedule_repeat=profiler_config.get("schedule", {}).get("repeat", 1),
            top_k_events=profiler_config.get("top_k_events", 20),
            record_shapes=profiler_config.get("record_shapes", False),
            profile_memory=profiler_config.get("profile_memory", False),
            with_stack=profiler_config.get("with_stack", False),
            with_flops=profiler_config.get("with_flops", False),
            export_trace=profiler_config.get("export_trace", False),
            min_cpu_time_ms=profiler_config.get("min_cpu_time_ms", 1.0),
            min_cuda_time_ms=profiler_config.get("min_cuda_time_ms", 1.0),
        )
        trainer.add_callback(profiler_callback)
        logger.info(f"已添加PyTorch Profiler回调，输出目录: {profiler_output_dir}")

    test_config = config.get("testing", {})
    if test_config.get("enabled", False) and downstream_test_samples:
        from src.data_utils import load_prompt_template
        from src.config import resolve_path

        combined_prompt_path = config["prompts"]["user"]["combined_prompt"]
        combined_prompt_path = resolve_path(combined_prompt_path)
        if combined_prompt_path is None:
            raise ValueError(f"无法解析提示词路径: {config['prompts']['user']['combined_prompt']}")
        combined_prompt_template = load_prompt_template(combined_prompt_path)

        downstream_callback = DownstreamTestCallback(
            test_samples=downstream_test_samples,
            combined_prompt_template=combined_prompt_template,
            tokenizer=tokenizer,
            output_dir=config["output"]["output_dir"],
            debug_log_dir=debug_log_dir,
            mlflow_run_id=mlflow_run_id,
            max_new_tokens=test_config.get("max_new_tokens", 512),
            batch_size=config["data"].get("batch_save_size", 16),
        )
        downstream_callback._trainer = trainer
        trainer.add_callback(downstream_callback)
        logger.info(f"已添加下游任务测试回调，测试样本数: {len(downstream_test_samples)}")

    return trainer
