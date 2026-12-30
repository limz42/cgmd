import os
import gc
import logging
import time
from typing import Optional, List

from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest
from transformers import AutoTokenizer

logger = logging.getLogger(__name__)


def _get_gpu_free_memory() -> list:
    try:
        import subprocess
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=memory.free', '--format=csv,nounits,noheader'],
            capture_output=True, text=True
        )
        return [int(x.strip()) for x in result.stdout.strip().split('\n') if x.strip()]
    except Exception:
        return []


def _adaptive_gpu_utilization(
    default_utilization: float = 0.4,
    utilization_candidates: Optional[List[float]] = None,
    memory_threshold: int = 2000,
    min_utilization: float = 0.1
) -> float:
    """
    根据GPU空闲内存自适应计算gpu_memory_utilization参数
    
    Args:
        default_utilization: 默认GPU利用率(无法获取GPU信息时使用)
        utilization_candidates: 候选利用率列表(从高到低)
        memory_threshold: 内存阈值(MB)
        min_utilization: 最小利用率
    
    Returns:
        float: 推荐的GPU利用率
    """
    if utilization_candidates is None:
        utilization_candidates = [0.4, 0.3, 0.2, 0.1]
    
    free_memories = _get_gpu_free_memory()
    if not free_memories:
        return default_utilization

    max_free = max(free_memories)
    for util in utilization_candidates:
        estimated = max_free * util
        if estimated > memory_threshold:
            return util
    return min_utilization


class ModelManager:
    def __init__(self, config):
        self.config = config
        self.llm: Optional[LLM] = None
        self.tokenizer = None
        self._current_model_path: Optional[str] = None

    def load_model(self, model_name: str, lora_path: str = "", retry_wait: int = 1200):
        model_path = model_name if os.path.sep in model_name or '/' in model_name \
            else os.path.join(self.config.model.model_path, model_name)

        if self._current_model_path == model_path and self.llm is not None:
            return

        self.unload_model()

        while True:
            gpu_config = getattr(self.config, 'gpu', None)
            if gpu_config:
                gpu_util = _adaptive_gpu_utilization(
                    default_utilization=getattr(gpu_config, 'default_utilization', 0.4),
                    utilization_candidates=getattr(gpu_config, 'utilization_candidates', None),
                    memory_threshold=getattr(gpu_config, 'memory_threshold', 2000),
                    min_utilization=getattr(gpu_config, 'min_utilization', 0.1)
                )
            else:
                gpu_util = _adaptive_gpu_utilization()
            logger.info(f"Loading model: {model_path}, gpu_memory_utilization={gpu_util}")
            try:
                kwargs = dict(
                    model=model_path,
                    tensor_parallel_size=1,
                    dtype="auto",
                    max_model_len=self.config.model.max_model_len,
                    gpu_memory_utilization=gpu_util,
                    enforce_eager=True,
                    disable_log_stats=True,
                )
                if lora_path:
                    kwargs['enable_lora'] = True
                    kwargs['max_lora_rank'] = 64

                attention_backend = (
                    getattr(self.config.model, "attention_backend", "")
                    or os.environ.get("DDST_VLLM_ATTENTION_BACKEND", "TRITON_ATTN")
                ).strip()
                if attention_backend and attention_backend.lower() != "auto":
                    kwargs['attention_config'] = {'backend': attention_backend}

                self.llm = LLM(**kwargs)
                self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
                self._current_model_path = model_path

                if lora_path:
                    logger.info(f"LoRA adapter will be applied at inference: {lora_path}")

                logger.info("Model loaded successfully")
                return
            except Exception as e:
                logger.error(f"Failed to load model: {e}")
                logger.info(f"Retrying in {retry_wait // 60} minutes...")
                time.sleep(retry_wait)

    def unload_model(self):
        if self.llm is not None:
            del self.llm
            self.llm = None
        if self.tokenizer is not None:
            del self.tokenizer
            self.tokenizer = None
        self._current_model_path = None
        gc.collect()
        
        try:
            import ray
            if ray.is_initialized():
                ray.shutdown()
                logger.info("Ray shutdown completed")
        except ImportError:
            pass
        
        try:
            import torch
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            gc.collect()
            torch.cuda.synchronize()
        except ImportError:
            pass
        logger.info("Model unloaded")

    def generate_batch(self, prompts: list, temperature: float = None,
                       max_tokens: int = None, top_p: float = None,
                       lora_path: str = "") -> list:
        if self.llm is None:
            raise RuntimeError("Model not loaded")

        params = SamplingParams(
            temperature=temperature or self.config.model.temperature,
            max_tokens=max_tokens or self.config.model.max_tokens,
            top_p=top_p or self.config.model.top_p,
        )

        if lora_path:
            lora_request = LoRARequest("lora_adapter", 1, lora_path)
            outputs = self.llm.generate(prompts, params, lora_request=lora_request)
        else:
            outputs = self.llm.generate(prompts, params)

        return [output.outputs[0].text for output in outputs]

    def format_chat_prompt(self, content: str, enable_thinking: bool = False) -> str:
        if self.tokenizer is None:
            raise RuntimeError("Tokenizer not loaded")
        messages = [{"role": "user", "content": content}]
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )

    def count_tokens(self, text: str) -> int:
        """
        计算文本的 token 数量
        
        Args:
            text: 要计算的文本
        
        Returns:
            int: token 数量
        """
        if self.tokenizer is None:
            raise RuntimeError("Tokenizer not loaded")
        return len(self.tokenizer.encode(text))

    def check_prompt_length(self, prompt: str, max_tokens: int) -> tuple:
        """
        检查 prompt 长度是否超过模型限制
        
        Args:
            prompt: 输入 prompt
            max_tokens: 计划生成的最大 token 数
        
        Returns:
            tuple: (是否超限, 当前 token 数, 最大允许 token 数)
        """
        prompt_tokens = self.count_tokens(prompt)
        total_tokens = prompt_tokens + max_tokens
        max_model_len = self.config.model.max_model_len
        
        is_exceeded = total_tokens > max_model_len
        return is_exceeded, prompt_tokens, max_model_len

