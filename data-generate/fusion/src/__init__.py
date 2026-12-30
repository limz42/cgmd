"""
融合模块：使用大模型将同一个问题的多个回答和因果图融合起来

这里用 PEP 562 的模块级 `__getattr__` 做**惰性导出**：外部仍可
`from src import FusionEngine`，但导入 `src.prompt_builder` 时不会连带加载
vllm（fusion_engine → model_manager）。模板构造逻辑因此可以在没有
GPU / vllm 的环境里被单元测试。
"""

from .config import FusionConfig, load_fusion_config
from .prompt_builder import FusionPromptBuilder

__all__ = ["FusionConfig", "load_fusion_config", "FusionPromptBuilder",
           "FusionEngine"]


def __getattr__(name):
    if name == "FusionEngine":
        from .fusion_engine import FusionEngine
        return FusionEngine
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
