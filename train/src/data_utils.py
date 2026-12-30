#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据处理模块：加载、格式化和预处理训练数据，支持多任务数据构造
使用简洁提示词模板并应用模型的chatML模板
"""

import json
import os
import re
import random
import hashlib
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from datasets import Dataset

logger = logging.getLogger(__name__)


def load_prompt_template(prompt_path: str) -> str:
    """
    从md文件加载提示词模板

    Args:
        prompt_path: 提示词模板文件路径

    Returns:
        提示词模板文本
    """
    with open(prompt_path, "r", encoding="utf-8") as f:
        return f.read().strip()


def load_dataset(input_file: str) -> List[Dict[str, Any]]:
    """
    加载JSON格式的数据集

    Args:
        input_file: 输入JSON文件路径

    Returns:
        数据列表
    """
    logger.info(f"加载数据集: {input_file}")
    with open(input_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    logger.info(f"数据集大小: {len(data)}")
    return data


def validate_sample(sample: Dict[str, Any]) -> bool:
    """
    验证单个数据样本是否包含必要字段

    Args:
        sample: 单个数据样本

    Returns:
        是否有效
    """
    if "question" not in sample or not sample["question"]:
        return False
    if "positive" not in sample or not isinstance(sample["positive"], dict):
        return False
    positive = sample["positive"]
    if "dag" not in positive or not positive["dag"]:
        return False
    if "dag_reasoning" not in positive or not positive["dag_reasoning"]:
        return False
    return True


def filter_valid_samples(data: List[Dict[str, Any]], batch_size: int = 16) -> List[Dict[str, Any]]:
    """
    过滤无效数据样本，输出处理进度

    Args:
        data: 原始数据列表
        batch_size: 进度输出批次大小

    Returns:
        有效数据列表
    """
    valid_data = []
    invalid_count = 0
    total = len(data)

    for idx, sample in enumerate(data, 1):
        if validate_sample(sample):
            valid_data.append(sample)
        else:
            invalid_count += 1

        if idx % batch_size == 0:
            logger.info(f"数据验证进度: {idx}/{total} ({idx/total*100:.1f}%)")

    logger.info(f"有效样本: {len(valid_data)}, 无效样本: {invalid_count}")
    return valid_data


def format_task1_sample(sample: Dict[str, Any], dag_template: str, dag_response_template: str) -> Dict[str, Any]:
    """
    构造任务1样本：根据问题构造因果图
    输入: <question>，输出: <dag>

    Args:
        sample: 原始数据样本
        dag_template: DAG构造提示词模板（user侧）
        dag_response_template: DAG回复模板（model侧）

    Returns:
        格式化后的样本，包含conversations和task_type
    """
    question = sample["question"]
    dag = sample["positive"]["dag"]

    user_content = dag_template.format(question=question)
    assistant_content = dag_response_template.format(dag=dag)

    return {
        "conversations": [
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": assistant_content},
        ],
        "task_type": 0,
        "source_question": question,
    }


def format_task2_sample_multi_loss(sample: Dict[str, Any], dag_reasoning_template: str, dag_reasoning_response_template: str) -> Dict[str, Any]:
    """
    构造任务2样本（多损失函数模式）：根据问题和因果图进行推理
    输入: <question>和<dag>，输出: <dag_reasoning>

    Args:
        sample: 原始数据样本
        dag_reasoning_template: DAG推理提示词模板（user侧）
        dag_reasoning_response_template: DAG推理回复模板（model侧）

    Returns:
        格式化后的样本
    """
    question = sample["question"]
    dag = sample["positive"]["dag"]
    dag_reasoning = sample["positive"]["dag_reasoning"]

    user_content = dag_reasoning_template.format(question=question, dag=dag)
    assistant_content = dag_reasoning_response_template.format(dag_reasoning=dag_reasoning)

    return {
        "conversations": [
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": assistant_content},
        ],
        "task_type": 1,
        "source_question": question,
    }


def format_task2_sample_multi_task(sample: Dict[str, Any], dag_reasoning_simple_template: str, dag_reasoning_response_template: str) -> Dict[str, Any]:
    """
    构造任务2样本（多任务联合模式）：根据问题进行推理
    输入: <question>，输出: <dag_reasoning>

    Args:
        sample: 原始数据样本
        dag_reasoning_simple_template: DAG推理简化提示词模板（user侧，无dag占位符）
        dag_reasoning_response_template: DAG推理回复模板（model侧）

    Returns:
        格式化后的样本
    """
    question = sample["question"]
    dag_reasoning = sample["positive"]["dag_reasoning"]

    user_content = dag_reasoning_simple_template.format(question=question)
    assistant_content = dag_reasoning_response_template.format(dag_reasoning=dag_reasoning)

    return {
        "conversations": [
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": assistant_content},
        ],
        "task_type": 1,
        "source_question": question,
    }


def format_task3_sample(sample: Dict[str, Any], combined_template: str, combined_response_template: str) -> Dict[str, Any]:
    """
    构造任务3样本：根据问题构造因果图并进行推理
    输入: <question>，输出: <dag>和<dag_reasoning>

    Args:
        sample: 原始数据样本
        combined_template: 组合提示词模板（user侧）
        combined_response_template: 组合回复模板（model侧）

    Returns:
        格式化后的样本
    """
    question = sample["question"]
    dag = sample["positive"]["dag"]
    dag_reasoning = sample["positive"]["dag_reasoning"]

    user_content = combined_template.format(question=question)
    assistant_content = combined_response_template.format(dag=dag, dag_reasoning=dag_reasoning)

    return {
        "conversations": [
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": assistant_content},
        ],
        "task_type": 2,
        "source_question": question,
    }


# =====================================================================
# Configurable tasks (config-driven multi-task data building)
# =====================================================================
# When config["tasks"] is present, the set of training tasks and their
# templates / fields / weights are fully driven by that config list, instead
# of the hardcoded format_task1/2/3_sample functions above. The legacy
# functions (and build_multi_loss/multi_task_dataset) are retained for
# backward compatibility and are used when "tasks" is absent from the config.


_FIELD_ALIASES = {
    # 论文式 (6)：教师目标是融合后的 (G_fused, R_fused)。
    # 只跑了 pos_generate、未跑 fusion 时没有 fused_* 字段，此时回退到候选
    # 的 dag/dag_reasoning（run.py 的 wiring 会把 preferred positive 写进
    # sample["positive"]），避免整条 SFT 链因缺列直接报错。
    "fused_dag": ("dag",),
    "fused_dag_reasoning": ("dag_reasoning",),
    "fused_dag_answer": ("dag_answer",),
}


def _lookup(sample: Dict[str, Any], name: str):
    if name in sample:
        return sample[name]
    positive = sample.get("positive", {})
    if isinstance(positive, dict) and name in positive:
        return positive[name]
    for alias in _FIELD_ALIASES.get(name, ()):
        if alias in sample:
            return sample[alias]
        if isinstance(positive, dict) and alias in positive:
            return positive[alias]
    return None


def _get_field(sample: Dict[str, Any], name: str) -> str:
    """从样本解析占位符字段值。

    顶层字段（question / gold_answer）直接取自 sample；positive 字段
    （dag / dag_reasoning / dag_answer）取自 sample["positive"]。
    fused_* 字段缺失时回退到同义的候选字段（见 _FIELD_ALIASES）。
    """
    value = _lookup(sample, name)
    if value is not None:
        return value
    raise KeyError(f"字段 '{name}' 在样本中不存在（顶层与 positive 均无）")


def _resolve_per_mode(value: Any, train_mode: str) -> Any:
    """若 value 为 {multi_loss: X, multi_task: Y} 的按模式区分字典，则按
    train_mode 选取对应分支；否则原样返回。"""
    if isinstance(value, dict) and "multi_loss" in value and "multi_task" in value:
        return value.get(train_mode, value.get("multi_task"))
    return value


def resolve_tasks(config: Dict[str, Any]) -> List[Dict[str, Any]]:
    """从 config["tasks"] 加载并解析启用的任务列表。

    对每个 enabled 任务，按 config["train_mode"] 解析其 user/model 模板路径
    及字段列表（支持按模式区分），并加载模板文本。

    Returns:
        按 task_type 升序排列的已解析任务字典列表，每项含：
        name / task_type / weight / user_template(str) / model_template(str)
        / user_fields(list) / model_fields(list)
    """
    tasks_cfg = config["tasks"]
    train_mode = config["train_mode"]
    resolved = []
    for t in tasks_cfg:
        if not t.get("enabled", True):
            continue
        user_tpl_path = _resolve_per_mode(t["user_template"], train_mode)
        model_tpl_path = _resolve_per_mode(t["model_template"], train_mode)
        user_fields = _resolve_per_mode(t["user_fields"], train_mode)
        model_fields = _resolve_per_mode(t["model_fields"], train_mode)
        # model_sources/user_sources 解耦"模板占位符名"与"数据来源字段"；
        # 缺省时与 *_fields 同名（向后兼容）。
        user_sources = _resolve_per_mode(t.get("user_sources"), train_mode) or user_fields
        model_sources = _resolve_per_mode(t.get("model_sources"), train_mode) or model_fields
        resolved.append({
            "name": t["name"],
            "task_type": t["task_type"],
            "weight": t.get("weight", 0.0),
            "structure_weight": t.get("structure_weight", False),
            "user_template": load_prompt_template(user_tpl_path),
            "model_template": load_prompt_template(model_tpl_path),
            "user_fields": list(user_fields),
            "model_fields": list(model_fields),
            "user_sources": list(user_sources),
            "model_sources": list(model_sources),
        })
    resolved.sort(key=lambda x: x["task_type"])
    # 重编号为连续 0..N-1：仅启用部分任务时（如只开 combined），保证 sample 的
    # task_type 仍能正确索引 task_weights 列表（trainer 用 task_type 作下标取权重）。
    for i, t in enumerate(resolved):
        t["task_type"] = i
    logger.info(
        "已启用任务(%d): %s"
        % (len(resolved), ", ".join(
            "%s(type=%d,w=%s)" % (t["name"], t["task_type"], t["weight"]) for t in resolved))
    )
    return resolved


def derive_task_weights(tasks: List[Dict[str, Any]]) -> List[float]:
    """从已解析任务列表派生 task_weights（按 task_type 升序的权重列表）。"""
    return [t["weight"] for t in tasks]


def format_task_sample(sample: Dict[str, Any], task: Dict[str, Any]) -> Dict[str, Any]:
    """通用任务样本格式化（配置驱动）。

    用 task.user_fields 作为模板占位符名，task.user_sources 作为取值字段名（缺省同名）；
    model 侧同理。产出 conversations + task_type。
    """
    user_ctx = {name: _get_field(sample, src)
                for name, src in zip(task["user_fields"], task.get("user_sources") or task["user_fields"])}
    model_ctx = {name: _get_field(sample, src)
                 for name, src in zip(task["model_fields"], task.get("model_sources") or task["model_fields"])}
    user_content = task["user_template"].format(**user_ctx)
    assistant_content = task["model_template"].format(**model_ctx)
    return {
        "conversations": [
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": assistant_content},
        ],
        "task_type": task["task_type"],
        "structure_weight": task.get("structure_weight", False),
        "source_question": sample["question"],
    }


def build_dataset_from_tasks(
    data: List[Dict[str, Any]],
    tasks: List[Dict[str, Any]],
    batch_size: int = 16,
) -> List[Dict[str, Any]]:
    """构建配置驱动的多任务训练数据集：对每个 (样本, 任务) 组合格式化。"""
    all_samples = []
    total = len(data)
    for idx, sample in enumerate(data, 1):
        for task in tasks:
            all_samples.append(format_task_sample(sample, task))
        if idx % batch_size == 0:
            logger.info(f"数据构造进度(tasks): {idx}/{total} ({idx/total*100:.1f}%)")
    per_task = ", ".join("%s=%d" % (t["name"], total) for t in tasks)
    logger.info(f"配置驱动多任务: 共构造 {len(all_samples)} 个训练样本 ({per_task})")
    return all_samples


def build_multi_loss_dataset(
    data: List[Dict[str, Any]],
    dag_template: str,
    dag_reasoning_template: str,
    combined_template: str,
    dag_response_template: str,
    dag_reasoning_response_template: str,
    combined_response_template: str,
    batch_size: int = 16,
) -> List[Dict[str, Any]]:
    """
    构建多损失函数加权训练数据集
    任务1: question -> dag
    任务2: question+dag -> dag_reasoning
    任务3: question -> dag+dag_reasoning

    Args:
        data: 有效数据列表
        dag_template: DAG构造提示词模板（user侧）
        dag_reasoning_template: DAG推理提示词模板（user侧）
        combined_template: 组合提示词模板（user侧）
        dag_response_template: DAG回复模板（model侧）
        dag_reasoning_response_template: DAG推理回复模板（model侧）
        combined_response_template: 组合回复模板（model侧）
        batch_size: 进度输出批次大小

    Returns:
        格式化后的训练样本列表
    """
    all_samples = []
    total = len(data)

    for idx, sample in enumerate(data, 1):
        all_samples.append(format_task1_sample(sample, dag_template, dag_response_template))
        all_samples.append(format_task2_sample_multi_loss(sample, dag_reasoning_template, dag_reasoning_response_template))
        all_samples.append(format_task3_sample(sample, combined_template, combined_response_template))

        if idx % batch_size == 0:
            logger.info(f"数据构造进度(multi_loss): {idx}/{total} ({idx/total*100:.1f}%)")

    logger.info(f"多损失函数模式: 共构造 {len(all_samples)} 个训练样本 "
                f"(任务1: {total}, 任务2: {total}, 任务3: {total})")
    return all_samples


def build_multi_task_dataset(
    data: List[Dict[str, Any]],
    dag_template: str,
    dag_reasoning_simple_template: str,
    combined_template: str,
    dag_response_template: str,
    dag_reasoning_response_template: str,
    combined_response_template: str,
    batch_size: int = 16,
) -> List[Dict[str, Any]]:
    """
    构建多任务联合训练数据集
    任务1: question -> dag
    任务2: question -> dag_reasoning
    任务3: question -> dag+dag_reasoning

    Args:
        data: 有效数据列表
        dag_template: DAG构造提示词模板（user侧）
        dag_reasoning_simple_template: DAG推理简化提示词模板（user侧，无dag占位符）
        combined_template: 组合提示词模板（user侧）
        dag_response_template: DAG回复模板（model侧）
        dag_reasoning_response_template: DAG推理回复模板（model侧）
        combined_response_template: 组合回复模板（model侧）
        batch_size: 进度输出批次大小

    Returns:
        格式化后的训练样本列表
    """
    all_samples = []
    total = len(data)

    for idx, sample in enumerate(data, 1):
        all_samples.append(format_task1_sample(sample, dag_template, dag_response_template))
        all_samples.append(format_task2_sample_multi_task(sample, dag_reasoning_simple_template, dag_reasoning_response_template))
        all_samples.append(format_task3_sample(sample, combined_template, combined_response_template))

        if idx % batch_size == 0:
            logger.info(f"数据构造进度(multi_task): {idx}/{total} ({idx/total*100:.1f}%)")

    logger.info(f"多任务联合模式: 共构造 {len(all_samples)} 个训练样本 "
                f"(任务1: {total}, 任务2: {total}, 任务3: {total})")
    return all_samples


def conversations_to_text(
    conversations: List[Dict[str, str]],
    tokenizer,
) -> str:
    """
    将对话格式转换为文本，使用tokenizer的chat_template（chatML模板）

    Args:
        conversations: 对话列表
        tokenizer: 分词器

    Returns:
        格式化后的文本
    """
    text = tokenizer.apply_chat_template(
        conversations,
        tokenize=False,
        add_generation_prompt=False,
    )
    return text


# 方案 A：结构 token 识别模式
_DAG_CLAUSE_RE = re.compile(r'\[Causes\]:\s*(.*?)\s*\[Effect\]:\s*(.*)')
_MID_PATTERNS = [
    re.compile(r'#\s*DAG\b'),
    re.compile(r'#\s*Reasoning\b'),
    re.compile(r'Step\s*\d+\s*:'),
    re.compile(r'Final\s+Answer\s*:'),
]


def _find_structure_spans(text: str) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
    """在 assistant_content 文本中定位结构 token 的字符区间。
    返回 (high_spans, mid_spans)，区间为相对 text 的 (start, end) 字符偏移。
    high = 整条 DAG 子句（[Causes]... [Effect]... 一行），覆盖标记符与因/果文本片段。
    mid  = 节标题(# DAG/# Reasoning)、Step N:、Final Answer: 标记。
    """
    high = [(m.start(), m.end()) for m in _DAG_CLAUSE_RE.finditer(text)]
    mid = []
    for pat in _MID_PATTERNS:
        mid.extend((m.start(), m.end()) for m in pat.finditer(text))
    return high, mid


def select_missing(
    high_spans: List[Tuple[int, int]],
    missing_idx: List[int],
    ac_len: int,
    cap: float = 0.25,
) -> List[Tuple[int, int]]:
    """从因果对 span 列表中按下标选 missing 子集，最早优先贪心截断至 ≤ cap*ac_len 字符。

    Args:
        high_spans: _find_structure_spans 返回的全部因果对 span（finditer 顺序）。
        missing_idx: gold DAG 中 missing 的因果对 0-based 下标列表。
        ac_len: assistant_content 字符长度。
        cap: boosted 字符占比上限。

    Returns:
        保留的 span 列表（按原始因果对下标升序/最早优先前缀）。
    """
    budget = int(cap * ac_len)
    kept: List[Tuple[int, int]] = []
    cum = 0
    # 按下标升序（最早优先）
    for idx in sorted(missing_idx):
        if idx < 0 or idx >= len(high_spans):
            continue
        span = high_spans[idx]
        span_len = span[1] - span[0]
        if cum + span_len > budget and kept:
            break  # 已有至少一条且再加会超 cap
        kept.append(span)
        cum += span_len
    return kept


def _build_label_weights(
    labels: List[int],
    full_text: str,
    assistant_content: str,
    prompt_length: int,
    tokenizer,
    sw_config: Optional[Dict[str, Any]],
    want_boost: bool,
    boost_spans: Optional[List[Tuple[int, int]]] = None,
) -> List[float]:
    """生成与 labels 同 shape 的逐 token 权重。
    prompt/pad 区(labels=-100)权重 0.0；目标 token 默认 1.0。
    仅当 sw_config.enabled 且 want_boost 时，对结构 token 叠加 high/mid 权重。

    Args:
        boost_spans: 方案K 可选；给定时代替 _find_structure_spans 的 high（仅加权
            missing 子集），且不叠加 mid。为 None 时行为完全等同 schemeA（向后兼容）。
    """
    n = len(labels)
    weights = [1.0 if lab != -100 else 0.0 for lab in labels]
    if not sw_config or not sw_config.get("enabled") or not want_boost:
        return weights
    high_w = float(sw_config.get("high_weight", 2.0))
    mid_w = float(sw_config.get("mid_weight", 1.5))

    ac_start = full_text.rfind(assistant_content)
    if ac_start < 0:
        logger.warning("structure_weight: assistant_content 未在 full_text 中定位，降级为均匀权重")
        return weights

    if boost_spans is not None:
        # 方案K：只加权 missing 子集，不叠加 mid
        high_abs = [(ac_start + s, ac_start + e) for s, e in boost_spans]
        mid_abs = []
    else:
        high, mid = _find_structure_spans(assistant_content)
        if not high and not mid:
            return weights
        high_abs = [(ac_start + s, ac_start + e) for s, e in high]
        mid_abs = [(ac_start + s, ac_start + e) for s, e in mid]

    try:
        enc = tokenizer(full_text, return_offsets_mapping=True, truncation=True, max_length=n)
        offsets = enc.get("offset_mapping")
    except Exception as e:
        logger.warning(f"structure_weight: offset_mapping 失败 ({e})，降级为均匀权重")
        return weights
    if offsets is None or len(offsets) != n:
        logger.warning("structure_weight: offset_mapping 长度与 labels 不一致，降级为均匀权重")
        return weights

    for i in range(prompt_length - 1, n):
        if labels[i] == -100:
            continue
        ts, te = offsets[i]
        if te <= ts:
            continue  # 特殊 token (0,0)
        if any(ts < se and ss < te for ss, se in high_abs):
            weights[i] = high_w
        elif mid_abs and any(ts < se and ss < te for ss, se in mid_abs):
            weights[i] = mid_w
    return weights


def build_hf_dataset(
    samples: List[Dict[str, Any]],
    tokenizer,
    batch_size: int = 16,
    max_length: int = 2048,
    padding: str = "longest",
    structure_weight_config: Optional[Dict[str, Any]] = None,
    missing_pairs_map: Optional[Dict[str, List[int]]] = None,
    cap: float = 0.25,
    need_label_weights: bool = True,
) -> Dataset:
    """
    将格式化样本列表转换为HuggingFace Dataset
    显式处理标签，屏蔽prompt部分，确保模型只学习assistant回复

    Args:
        samples: 格式化样本列表
        tokenizer: 分词器
        batch_size: 进度输出批次大小
        max_length: 最大序列长度
        padding: padding策略，"longest"=动态padding(不填充，由DataCollator按批次填充)，"max_length"=固定长度padding
        structure_weight_config: 方案A结构token加权配置 {enabled, high_weight, mid_weight} 或 None

    Returns:
        HuggingFace Dataset
    """
    all_input_ids = []
    all_attention_mask = []
    all_labels = []
    all_task_types = []
    all_label_weights = []
    total = len(samples)
    use_max_length_padding = (padding == "max_length")

    for idx, sample in enumerate(samples, 1):
        conversations = sample["conversations"]

        full_text = tokenizer.apply_chat_template(
            conversations,
            tokenize=False,
            add_generation_prompt=False,
        )

        if use_max_length_padding:
            encoding = tokenizer(
                full_text,
                max_length=max_length,
                padding="max_length",
                truncation=True,
                return_tensors="pt"
            )
            input_ids = encoding["input_ids"].squeeze()
            attention_mask = encoding["attention_mask"].squeeze()
        else:
            encoding = tokenizer(
                full_text,
                max_length=max_length,
                padding=False,
                truncation=True,
            )
            input_ids = encoding["input_ids"]
            attention_mask = encoding["attention_mask"]

        prompt_messages = [conversations[0]]
        prompt_text = tokenizer.apply_chat_template(
            prompt_messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        prompt_encoding = tokenizer(
            prompt_text,
            max_length=max_length,
            padding=False,
            truncation=True,
            return_tensors="pt"
        )
        prompt_length = prompt_encoding["input_ids"].shape[1]

        if use_max_length_padding:
            labels = input_ids.clone()
            # 掩码prompt部分，但保留最后一个token（assistant起始标记）
            # 因为prompt_length包含了add_generation_prompt=True添加的assistant起始标记
            labels[:prompt_length-1] = -100
            labels_list = labels.tolist() if hasattr(labels, "tolist") else list(labels)
        else:
            labels = list(input_ids)
            # 掩码prompt部分，但保留最后一个token（assistant起始标记）
            for i in range(prompt_length-1):
                labels[i] = -100
            labels_list = list(labels)

        # 方案A/K：逐 token 结构加权（prompt/pad=0.0；目标 token 默认 1.0；结构 token 叠加 high/mid）
        boost_spans = None
        assistant_content = conversations[1]["content"]
        if (
            missing_pairs_map
            and sample.get("structure_weight", False)
            and sample.get("source_question") in missing_pairs_map
        ):
            hs, _ = _find_structure_spans(assistant_content)
            if hs:
                boost_spans = select_missing(
                    hs, missing_pairs_map[sample["source_question"]],
                    len(assistant_content), cap,
                )
        # 只有真正需要结构/缺失加权时才构造逐 token 权重（否则省掉一次
        # tokenizer+offset_mapping，并让 trainer 走模型自带的 fused loss）
        if need_label_weights:
            label_weights = _build_label_weights(
                labels_list,
                full_text,
                assistant_content,
                prompt_length,
                tokenizer,
                structure_weight_config,
                sample.get("structure_weight", False),
                boost_spans=boost_spans,
            )
            all_label_weights.append(label_weights)

        all_input_ids.append(input_ids)
        all_attention_mask.append(attention_mask)
        all_labels.append(labels)
        all_task_types.append(sample["task_type"])

        if idx % batch_size == 0:
            logger.info(f"数据处理进度: {idx}/{total} ({idx/total*100:.1f}%)")

    payload = {
        "input_ids": all_input_ids,
        "attention_mask": all_attention_mask,
        "labels": all_labels,
        "task_type": all_task_types,
    }
    if all_label_weights:
        payload["label_weights"] = all_label_weights
    dataset = Dataset.from_dict(payload)
    if not all_label_weights:
        logger.info("未启用结构/缺失加权：跳过 label_weights（trainer 将使用模型自带 loss）")

    padding_desc = "固定长度padding(max_length)" if use_max_length_padding else "动态padding(longest)"
    logger.info(f"HuggingFace Dataset构建完成，大小: {len(dataset)}，padding策略: {padding_desc}")
    logger.info(f"标签处理: 显式屏蔽prompt部分，确保模型只学习assistant回复")
    return dataset


def split_dataset(
    dataset: Dataset,
    train_test_split: float = 0.95,
    seed: int = 42,
) -> Tuple[Dataset, Dataset]:
    """
    划分训练集和验证集

    Args:
        dataset: 完整数据集
        train_test_split: 训练集比例
        seed: 随机种子

    Returns:
        (训练集, 验证集)
    """
    split = dataset.train_test_split(test_size=1 - train_test_split, seed=seed)
    train_dataset = split["train"]
    eval_dataset = split["test"]
    logger.info(f"训练集大小: {len(train_dataset)}, 验证集大小: {len(eval_dataset)}")
    return train_dataset, eval_dataset


def generate_cache_key(config: Dict[str, Any], input_file: str) -> str:
    """
    根据配置生成缓存键，确保配置变化时缓存失效

    Args:
        config: 配置字典
        input_file: 输入数据文件路径

    Returns:
        缓存键字符串
    """
    data_hash = "missing"
    try:
        hasher = hashlib.md5()
        with open(input_file, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                hasher.update(chunk)
        data_hash = hasher.hexdigest()
    except OSError as e:
        logger.warning(f"无法读取训练数据文件以生成缓存键: {input_file}, 错误: {e}")

    key_components = [
        str(Path(input_file).resolve()),
        data_hash,
        str(config["data"].get("train_samples")),
        str(config["train_mode"]),
        str(config["training"]["seed"]),
        str(config["data"]["train_test_split"]),
        str(config["data"]["batch_save_size"]),
    ]

    if config["train_mode"] == "multi_loss":
        key_components.append(str(config.get("task_weights", [])))

    # 配置驱动任务：任务集合/模板/字段变化时缓存应失效
    if config.get("tasks"):
        import json as _json
        key_components.append(_json.dumps(config["tasks"], sort_keys=True, ensure_ascii=False))

    key_str = "_".join(key_components)
    cache_key = hashlib.md5(key_str.encode()).hexdigest()[:12]

    return cache_key


def get_cache_paths(cache_dir: str, cache_key: str) -> Tuple[str, str]:
    """
    获取缓存文件路径

    Args:
        cache_dir: 缓存目录
        cache_key: 缓存键

    Returns:
        (训练集缓存路径, 验证集缓存路径)
    """
    train_cache = os.path.join(cache_dir, f"train_dataset_{cache_key}")
    eval_cache = os.path.join(cache_dir, f"eval_dataset_{cache_key}")
    return train_cache, eval_cache


def save_dataset_cache(
    train_dataset: Dataset,
    eval_dataset: Dataset,
    cache_dir: str,
    cache_key: str,
) -> None:
    """
    保存数据集到缓存

    Args:
        train_dataset: 训练集
        eval_dataset: 验证集
        cache_dir: 缓存目录
        cache_key: 缓存键
    """
    os.makedirs(cache_dir, exist_ok=True)
    train_cache, eval_cache = get_cache_paths(cache_dir, cache_key)

    train_dataset.save_to_disk(train_cache)
    eval_dataset.save_to_disk(eval_cache)

    logger.info(f"数据集已缓存到: {cache_dir} (key: {cache_key})")


def load_dataset_cache(
    cache_dir: str,
    cache_key: str,
) -> Optional[Tuple[Dataset, Dataset]]:
    """
    从缓存加载数据集

    Args:
        cache_dir: 缓存目录
        cache_key: 缓存键

    Returns:
        (训练集, 验证集) 或 None（缓存不存在）
    """
    train_cache, eval_cache = get_cache_paths(cache_dir, cache_key)

    if not os.path.exists(train_cache) or not os.path.exists(eval_cache):
        return None

    try:
        train_dataset = Dataset.load_from_disk(train_cache)
        eval_dataset = Dataset.load_from_disk(eval_cache)
        logger.info(f"从缓存加载数据集: {cache_dir} (key: {cache_key})")
        logger.info(f"训练集大小: {len(train_dataset)}, 验证集大小: {len(eval_dataset)}")
        return train_dataset, eval_dataset
    except Exception as e:
        logger.warning(f"缓存加载失败: {e}，将重新构建数据集")
        return None


def generate_preview(
    data: List[Dict[str, Any]],
    preview_file: str,
    tokenizer,
    dag_template: str,
    dag_reasoning_template: str,
    dag_reasoning_simple_template: str,
    combined_template: str,
    dag_response_template: str,
    dag_reasoning_response_template: str,
    combined_response_template: str,
    train_mode: str = "multi_loss",
    sample_count: int = 10,
    seed: int = 42,
    max_length: int = 2048,
    padding: str = "longest",
) -> None:
    """
    随机抽取样本生成预览文件，包含原始数据、应用chatML模板后的最终训练数据和token信息

    Args:
        data: 原始数据列表
        preview_file: 预览文件输出路径
        tokenizer: 分词器（用于应用chatML模板）
        dag_template: DAG构造提示词模板（user侧）
        dag_reasoning_template: DAG推理提示词模板（user侧）
        dag_reasoning_simple_template: DAG推理简化提示词模板（user侧）
        combined_template: 组合提示词模板（user侧）
        dag_response_template: DAG回复模板（model侧）
        dag_reasoning_response_template: DAG推理回复模板（model侧）
        combined_response_template: 组合回复模板（model侧）
        train_mode: 训练模式
        sample_count: 抽取样本数量
        seed: 随机种子
        max_length: 最大序列长度
        padding: padding策略，"longest"=动态padding，"max_length"=固定长度padding
    """
    rng = random.Random(seed)
    preview_samples = rng.sample(data, min(sample_count, len(data)))
    use_max_length_padding = (padding == "max_length")

    preview_data = []
    for sample in preview_samples:
        task1 = format_task1_sample(sample, dag_template, dag_response_template)
        task3 = format_task3_sample(sample, combined_template, combined_response_template)

        if train_mode == "multi_loss":
            task2 = format_task2_sample_multi_loss(sample, dag_reasoning_template, dag_reasoning_response_template)
        else:
            task2 = format_task2_sample_multi_task(sample, dag_reasoning_simple_template, dag_reasoning_response_template)

        training_samples = {}
        for task_name, task_data in [
            ("task1_dag", task1),
            ("task2_reasoning", task2),
            ("task3_combined", task3),
        ]:
            conversations = task_data["conversations"]
            full_text = tokenizer.apply_chat_template(
                conversations,
                tokenize=False,
                add_generation_prompt=False,
            )

            if use_max_length_padding:
                encoding = tokenizer(
                    full_text,
                    max_length=max_length,
                    padding="max_length",
                    truncation=True,
                    return_tensors="pt"
                )
                input_ids = encoding["input_ids"].squeeze()
                attention_mask = encoding["attention_mask"].squeeze()
            else:
                encoding = tokenizer(
                    full_text,
                    max_length=max_length,
                    padding=False,
                    truncation=True,
                )
                input_ids = encoding["input_ids"]
                attention_mask = encoding["attention_mask"]

            prompt_messages = [conversations[0]]
            prompt_text = tokenizer.apply_chat_template(
                prompt_messages,
                tokenize=False,
                add_generation_prompt=True,
            )

            prompt_encoding = tokenizer(
                prompt_text,
                max_length=max_length,
                padding=False,
                truncation=True,
                return_tensors="pt"
            )
            prompt_length = prompt_encoding["input_ids"].shape[1]

            if use_max_length_padding:
                labels = input_ids.clone()
                # 掩码prompt部分，但保留最后一个token（assistant起始标记）
                labels[:prompt_length-1] = -100
                labels[attention_mask == 0] = -100
                valid_token_count = (labels != -100).sum().item()
                total_token_count = attention_mask.sum().item()
                # 注意：这里valid_token_ids从prompt_length-1开始，包含assistant起始标记
                valid_token_ids = input_ids[prompt_length-1:total_token_count]
                prompt_token_ids = input_ids[:prompt_length-1]
            else:
                labels = list(input_ids)
                # 掩码prompt部分，但保留最后一个token（assistant起始标记）
                for i in range(prompt_length-1):
                    labels[i] = -100
                valid_token_count = sum(1 for l in labels if l != -100)
                total_token_count = len(input_ids)
                # 注意：这里valid_token_ids从prompt_length-1开始，包含assistant起始标记
                valid_token_ids = input_ids[prompt_length-1:]
                prompt_token_ids = input_ids[:prompt_length-1]

            valid_token_text = tokenizer.decode(valid_token_ids, skip_special_tokens=False)
            prompt_token_text = tokenizer.decode(prompt_token_ids, skip_special_tokens=False)

            prompt_token_ids_list = prompt_token_ids.tolist() if hasattr(prompt_token_ids, 'tolist') else list(prompt_token_ids)
            valid_token_ids_list = valid_token_ids.tolist() if hasattr(valid_token_ids, 'tolist') else list(valid_token_ids)

            training_samples[task_name] = {
                "description": {
                    "task1_dag": "任务1: question -> dag",
                    "task2_reasoning": f"任务2: {'question+dag -> reasoning' if train_mode == 'multi_loss' else 'question -> reasoning'}",
                    "task3_combined": "任务3: question -> dag+reasoning",
                }[task_name],
                "conversations": conversations,
                "chatml_text": full_text,
                "token_info": {
                    "total_tokens": total_token_count,
                    "prompt_tokens": prompt_length,
                    "trainable_tokens": valid_token_count,
                    "prompt_token_ids": prompt_token_ids_list,
                    "trainable_token_ids": valid_token_ids_list,
                    "prompt_text": prompt_token_text,
                    "trainable_text": valid_token_text,
                },
            }

        preview_item = {
            "question": sample["question"],
            "gold_answer": sample.get("gold_answer"),
            "positive": sample.get("positive", {}),
            "training_samples": training_samples,
        }
        preview_data.append(preview_item)

    with open(preview_file, "w", encoding="utf-8") as f:
        json.dump(preview_data, f, ensure_ascii=False, indent=2)

    logger.info(f"预览文件已生成: {preview_file}，共 {len(preview_data)} 个样本（含chatML模板和token信息）")


def save_training_stats(
    stats: Dict[str, Any],
    stats_file: str,
) -> None:
    """
    保存训练统计数据到文件

    Args:
        stats: 统计信息字典
        stats_file: 统计文件输出路径
    """
    with open(stats_file, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    logger.info(f"训练统计数据已保存: {stats_file}")


def prepare_data(config: Dict[str, Any], tokenizer) -> Tuple[Dataset, Dataset, Dict[str, Any]]:
    """
    数据准备主函数：加载、验证、格式化、划分数据集
    将每个数据集的后N个样本（默认20个）分离为下游测试样本

    Args:
        config: 配置字典
        tokenizer: 分词器

    Returns:
        (训练集, 验证集, 统计信息)  统计信息中包含 downstream_test_samples 字段
    """
    test_config = config.get("testing", {})
    downstream_test_count = test_config.get("test_samples", 20)

    cache_config = config["data"].get("cache", {})
    cache_enabled = cache_config.get("enabled", False)
    cache_dir = cache_config.get("cache_dir", "data/cache")
    force_rebuild = cache_config.get("force_rebuild", False)

    train_samples_limit = config["data"].get("train_samples")
    logger.info(f"train_samples配置值: {train_samples_limit}, 缓存启用: {cache_enabled}, 强制重建: {force_rebuild}")

    # 配置驱动任务：在缓存检查前派生 task_weights（不加载模板），使缓存键与命中路径使用一致权重
    if config.get("tasks"):
        _all_tasks = sorted(config["tasks"], key=lambda t: t.get("task_type", 0))
        _enabled = [t for t in _all_tasks if t.get("enabled", True)]
        if config.get("_task_weights_explicit") and config.get("task_weights"):
            # CLI --task_weights 按原始 task_type 顺序给出；任务子集时按原名映射到启用任务
            _explicit = list(config["task_weights"])
            _weights = []
            for t in _enabled:
                try:
                    _idx = _all_tasks.index(t)
                except ValueError:
                    _idx = 0
                _weights.append(_explicit[_idx] if _idx < len(_explicit) else t.get("weight", 0.0))
            config["task_weights"] = _weights
        else:
            config["task_weights"] = [t.get("weight", 0.0) for t in _enabled]
        logger.info(f"由tasks派生task_weights(early): {config['task_weights']}")

    if cache_enabled and not force_rebuild:
        cache_key = generate_cache_key(config, config["data"]["input_file"])
        logger.info(f"缓存键: {cache_key}, train_samples参与键计算: {str(train_samples_limit)}")
        cached_data = load_dataset_cache(cache_dir, cache_key)
        if cached_data is not None:
            train_dataset, eval_dataset = cached_data
            raw_data = load_dataset(config["data"]["input_file"])
            downstream_test_samples = raw_data[-downstream_test_count:]
            stats = {
                "total_raw_samples": "from_cache",
                "valid_samples": "from_cache",
                "train_samples_limit": train_samples_limit,
                "total_training_samples": len(train_dataset) + len(eval_dataset),
                "train_samples": len(train_dataset),
                "eval_samples": len(eval_dataset),
                "train_mode": config["train_mode"],
                "task_weights": config.get("task_weights", []),
                "loaded_from_cache": True,
                "downstream_test_samples": downstream_test_samples,
                "downstream_test_count": len(downstream_test_samples),
            }
            logger.info(f"从缓存加载数据集: 训练集{len(train_dataset)}样本, 验证集{len(eval_dataset)}样本, train_samples_limit={train_samples_limit}")
            save_training_stats(stats, config["data"]["stats_file"])
            return train_dataset, eval_dataset, stats

    dag_template = load_prompt_template(config["prompts"]["user"]["dag_prompt"])
    dag_reasoning_template = load_prompt_template(config["prompts"]["user"]["dag_reasoning_prompt"])
    dag_reasoning_simple_template = load_prompt_template(config["prompts"]["user"]["dag_reasoning_simple_prompt"])
    combined_template = load_prompt_template(config["prompts"]["user"]["combined_prompt"])
    dag_response_template = load_prompt_template(config["prompts"]["model"]["dag_response"])
    dag_reasoning_response_template = load_prompt_template(config["prompts"]["model"]["dag_reasoning_response"])
    combined_response_template = load_prompt_template(config["prompts"]["model"]["combined_response"])

    raw_data = load_dataset(config["data"]["input_file"])
    valid_data = filter_valid_samples(raw_data, config["data"]["batch_save_size"])

    downstream_test_samples = valid_data[-downstream_test_count:]
    train_data = valid_data[:-downstream_test_count] if len(valid_data) > downstream_test_count else valid_data
    logger.info(f"分离下游测试样本: 训练数据 {len(train_data)} 个, 测试样本 {len(downstream_test_samples)} 个")

    if train_samples_limit is not None and train_samples_limit > 0:
        original_count = len(train_data)
        train_data = train_data[:train_samples_limit]
        logger.info(f"限制训练样本数量: {original_count} -> {len(train_data)}")

    train_mode = config["train_mode"]
    max_seq_length = config["model"]["max_seq_length"]
    padding = config["model"].get("padding", "longest")

    generate_preview(
        train_data,
        config["data"]["preview_file"],
        tokenizer,
        dag_template,
        dag_reasoning_template,
        dag_reasoning_simple_template,
        combined_template,
        dag_response_template,
        dag_reasoning_response_template,
        combined_response_template,
        train_mode,
        config["data"]["preview_sample_count"],
        config["training"]["seed"],
        max_seq_length,
        padding,
    )

    if "tasks" in config and config["tasks"]:
        # 配置驱动：任务集合/模板/字段/权重完全由 config["tasks"] 决定
        # （task_weights 已在缓存检查前派生写入 config）
        resolved_tasks = resolve_tasks(config)
        samples = build_dataset_from_tasks(
            train_data, resolved_tasks, config["data"]["batch_save_size"],
        )
    elif train_mode == "multi_loss":
        samples = build_multi_loss_dataset(
            train_data, dag_template, dag_reasoning_template, combined_template,
            dag_response_template, dag_reasoning_response_template, combined_response_template,
            config["data"]["batch_save_size"],
        )
    else:
        samples = build_multi_task_dataset(
            train_data, dag_template, dag_reasoning_simple_template, combined_template,
            dag_response_template, dag_reasoning_response_template, combined_response_template,
            config["data"]["batch_save_size"],
        )

    missing_pairs_map = None
    missing_pairs_path = config.get("missing_pairs")
    if missing_pairs_path and isinstance(missing_pairs_path, str):
        with open(missing_pairs_path, "r") as f:
            missing_pairs_map = json.load(f)
        logger.info(f"方案K: 加载 missing_pairs map ({len(missing_pairs_map)} questions) from {missing_pairs_path}")
    cap = config.get("structure_weighted_loss", {}).get("cap", 0.25)

    _sw_cfg = config.get("structure_weighted_loss") or {}
    need_label_weights = bool(_sw_cfg.get("enabled")) or bool(missing_pairs_map)
    logger.info(
        f"结构/缺失加权: {'开启' if need_label_weights else '关闭'} "
        f"(structure_weighted_loss.enabled={_sw_cfg.get('enabled')}, "
        f"missing_pairs={'有' if missing_pairs_map else '无'})"
    )
    dataset = build_hf_dataset(
        samples, tokenizer, config["data"]["batch_save_size"], max_seq_length, padding,
        structure_weight_config=config.get("structure_weighted_loss"),
        missing_pairs_map=missing_pairs_map,
        cap=cap,
        need_label_weights=need_label_weights,
    )
    dataset = dataset.shuffle(seed=config["training"]["seed"])

    train_dataset, eval_dataset = split_dataset(
        dataset,
        config["data"]["train_test_split"],
        config["training"]["seed"],
    )

    if cache_enabled:
        cache_key = generate_cache_key(config, config["data"]["input_file"])
        save_dataset_cache(train_dataset, eval_dataset, cache_dir, cache_key)

    stats = {
        "total_raw_samples": len(raw_data),
        "valid_samples": len(valid_data),
        "train_samples_limit": train_samples_limit,
        "total_training_samples": len(dataset),
        "train_samples": len(train_dataset),
        "eval_samples": len(eval_dataset),
        "train_mode": train_mode,
        "task_weights": config.get("task_weights", []),
        "loaded_from_cache": False,
        "downstream_test_samples": downstream_test_samples,
        "downstream_test_count": len(downstream_test_samples),
    }

    save_training_stats(stats, config["data"]["stats_file"])

    return train_dataset, eval_dataset, stats


def verify_labels(
    dataset: Dataset,
    tokenizer,
    sample_idx: int = 0,
) -> Dict[str, Any]:
    """
    验证单个样本的标签处理是否正确

    Args:
        dataset: 数据集
        tokenizer: 分词器
        sample_idx: 样本索引

    Returns:
        验证结果字典
    """
    sample = dataset[sample_idx]
    input_ids = sample["input_ids"]
    labels = sample["labels"]

    total_tokens = len(input_ids)
    prompt_length = (labels == -100).sum().item()
    assistant_length = total_tokens - prompt_length

    prompt_tokens = input_ids[:prompt_length]
    assistant_tokens = input_ids[prompt_length:]

    prompt_text = tokenizer.decode(prompt_tokens, skip_special_tokens=True)
    assistant_text = tokenizer.decode(assistant_tokens, skip_special_tokens=True)

    result = {
        "sample_idx": sample_idx,
        "total_tokens": total_tokens,
        "prompt_length": prompt_length,
        "assistant_length": assistant_length,
        "prompt_text": prompt_text,
        "assistant_text": assistant_text,
        "valid_labels_count": (labels != -100).sum().item(),
        "masked_labels_count": prompt_length,
    }

    logger.info(f"\n{'='*80}")
    logger.info(f"样本 {sample_idx} 标签验证结果:")
    logger.info(f"总 token 数: {total_tokens}")
    logger.info(f"Prompt 长度（被屏蔽）: {prompt_length}")
    logger.info(f"Assistant 长度（有效）: {assistant_length}")
    logger.info(f"\nPrompt 文本:\n{prompt_text}")
    logger.info(f"\nAssistant 回复:\n{assistant_text}")
    logger.info(f"{'='*80}\n")

    return result


def verify_dataset_labels(
    dataset: Dataset,
    tokenizer,
    num_samples: int = 5,
    output_dir: str = "logs/label_verify",
) -> List[Dict[str, Any]]:
    """
    批量验证数据集标签处理是否正确

    Args:
        dataset: 数据集
        tokenizer: 分词器
        num_samples: 验证样本数量
        output_dir: 输出目录

    Returns:
        验证结果列表
    """
    os.makedirs(output_dir, exist_ok=True)

    results = []
    for i in range(min(num_samples, len(dataset))):
        result = verify_labels(dataset, tokenizer, sample_idx=i)
        results.append(result)

    output_file = os.path.join(output_dir, "label_verification.json")
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    logger.info(f"标签验证结果已保存到: {output_file}")
    return results
