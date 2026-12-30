import os
import yaml
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class ModelConfig:
    model_path: str = "/workspace/models/Qwen"
    generator_model_names: List[str] = field(default_factory=lambda: ["Qwen3.5-4B"])
    validator_model_name: str = "Qwen3-1.7B"
    neg_generator_model_name: str = "Qwen3.5-4B"
    lora_path: str = ""
    temperature: float = 0.7  # 兼容旧配置；实际采样温度由下面两项控制
    # 论文 Implementation Details：DAG 候选生成 temperature=0.3, top_p=0.9；
    # 可执行性验证 temperature=0.1。
    generation_temperature: float = 0.3
    validation_temperature: float = 0.1
    max_tokens: int = 4096
    top_p: float = 0.9
    max_model_len: int = 4096
    # vLLM attention backend; empty → env DDST_VLLM_ATTENTION_BACKEND → "TRITON_ATTN".
    # CUDA 12.8 / driver 570 cannot run vLLM 0.19.1's bundled FlashAttention PTX, so
    # TRITON_ATTN is the default; use "auto" to let vLLM choose.
    attention_backend: str = ""


@dataclass
class PathConfig:
    input_dir: str = "data/input"
    output_dir: str = "data/output"
    intermediate_dir: str = "data/output/intermediate"
    preview_dir: str = "data/output/preview"
    sft_dir: str = "data/output/sft"
    dpo_dir: str = "data/output/dpo"
    logs_dir: str = "logs"
    state_dir: str = "data/output/state"
    prompts_dir: str = "prompts"


@dataclass
class ProcessingConfig:
    batch_size: int = 16
    max_iterations: int = 3
    save_frequency: int = 16
    max_length: int = 2000
    fewshot_num: int = 3
    # 论文式 (1) 要求候选是 DAG：生成后先做格式/无环校验，非法候选不进入可执行性验证，
    # 直接进入下一轮重试（计入 unmatched）。
    validate_positive_dags: bool = True


@dataclass
class PipelineConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    paths: PathConfig = field(default_factory=PathConfig)
    processing: ProcessingConfig = field(default_factory=ProcessingConfig)

    def ensure_directories(self):
        for attr_name in ['intermediate_dir', 'preview_dir', 'sft_dir', 'dpo_dir', 'logs_dir', 'state_dir']:
            path = getattr(self.paths, attr_name)
            os.makedirs(path, exist_ok=True)
        os.makedirs(self.paths.input_dir, exist_ok=True)
        os.makedirs(self.paths.output_dir, exist_ok=True)


def load_config(config_path: str = "config.yaml") -> PipelineConfig:
    config = PipelineConfig()
    if os.path.exists(config_path):
        with open(config_path, 'r', encoding='utf-8') as f:
            raw = yaml.safe_load(f) or {}

        if 'model' in raw:
            for k, v in raw['model'].items():
                if k == 'generator_model_name':
                    if isinstance(v, str):
                        config.model.generator_model_names = [v]
                    elif isinstance(v, list):
                        config.model.generator_model_names = v
                elif hasattr(config.model, k):
                    setattr(config.model, k, v)
        if 'paths' in raw:
            for k, v in raw['paths'].items():
                if hasattr(config.paths, k):
                    setattr(config.paths, k, v)
        if 'processing' in raw:
            for k, v in raw['processing'].items():
                if hasattr(config.processing, k):
                    setattr(config.processing, k, v)

    config.ensure_directories()
    return config
