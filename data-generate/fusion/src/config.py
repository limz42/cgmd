"""
融合模块配置管理
"""

import os
import yaml
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class FusionModelConfig:
    """
    模型配置
    """
    model_path: str = "/workspace/models"
    fusion_model_name: str = "Qwen/Qwen3.5-4B"
    temperature: float = 0.3
    max_tokens: int = 1024
    top_p: float = 0.9
    max_model_len: int = 4096
    # 先融合 DAG，再以 G_fused 为条件生成 R_fused（论文式 (5) 的 graph-guided reasoning）。
    condition_reasoning_on_dag: bool = True
    # 记录融合答案是否可执行（match(fused_answer, a*)）及融合图是否合法（无环）。
    verify_fused_output: bool = True


@dataclass
class FusionPathConfig:
    """
    路径配置
    """
    input_dir: str = "data/input"
    output_dir: str = "data/output"
    fewshot_dir: str = "data/fewshot"
    templates_dir: str = "templates"
    logs_dir: str = "logs"
    debug_dir: str = "logs/debug"
    state_dir: str = "data/output/state"


@dataclass
class FusionProcessingConfig:
    """
    处理参数配置
    """
    batch_size: int = 16
    fewshot_num: int = 3
    save_frequency: int = 16
    retry_wait_time: int = 1200


@dataclass
class FusionGPUConfig:
    """
    GPU配置
    """
    default_utilization: float = 0.4
    utilization_candidates: List[float] = field(default_factory=lambda: [0.4, 0.3, 0.2, 0.1])
    memory_threshold: int = 2000
    min_utilization: float = 0.1


@dataclass
class FusionConfig:
    """
    融合模块总配置
    """
    model: FusionModelConfig = field(default_factory=FusionModelConfig)
    paths: FusionPathConfig = field(default_factory=FusionPathConfig)
    processing: FusionProcessingConfig = field(default_factory=FusionProcessingConfig)
    gpu: FusionGPUConfig = field(default_factory=FusionGPUConfig)

    def ensure_directories(self):
        """
        确保所有必要目录存在
        """
        dirs_to_create = [
            self.paths.output_dir,
            self.paths.logs_dir,
            self.paths.debug_dir,
            self.paths.state_dir,
        ]
        for dir_path in dirs_to_create:
            os.makedirs(dir_path, exist_ok=True)


def load_fusion_config(config_path: str = None) -> FusionConfig:
    """
    从YAML文件加载配置
    
    Args:
        config_path: 配置文件路径，如果为None则使用默认配置
        
    Returns:
        FusionConfig: 配置对象
    """
    config = FusionConfig()
    
    if config_path and os.path.exists(config_path):
        with open(config_path, 'r', encoding='utf-8') as f:
            raw = yaml.safe_load(f) or {}
        
        if 'model' in raw:
            for k, v in raw['model'].items():
                if hasattr(config.model, k):
                    setattr(config.model, k, v)
        
        if 'paths' in raw:
            for k, v in raw['paths'].items():
                if hasattr(config.paths, k):
                    setattr(config.paths, k, v)
        
        if 'processing' in raw:
            for k, v in raw['processing'].items():
                if hasattr(config.processing, k):
                    setattr(config.processing, k, v)
        
        if 'gpu' in raw:
            for k, v in raw['gpu'].items():
                if hasattr(config.gpu, k):
                    setattr(config.gpu, k, v)
    
    config.ensure_directories()
    return config