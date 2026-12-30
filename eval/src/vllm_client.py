"""vLLM离线推理模块，支持加载指定LoRA适配器和BNF语法约束，支持答案模式截断停止生成。"""

import logging
import os
import re
from typing import Optional, List

logger = logging.getLogger(__name__)


def _validate_grammar(grammar_str: str) -> bool:
    """
    使用xgrammar验证BNF语法是否有效
    
    Args:
        grammar_str: BNF语法字符串
        
    Returns:
        语法是否有效
    """
    try:
        import xgrammar as xgr
        xgr.Grammar.from_ebnf(grammar_str)
        return True
    except ImportError:
        logger.warning("xgrammar未安装，跳过语法验证")
        return True
    except Exception as e:
        logger.error(f"BNF语法验证失败: {e}")
        return False


def _build_structured_outputs(grammar_str: str):
    """
    构建结构化输出参数，兼容不同版本的vLLM API
    
    Args:
        grammar_str: BNF语法字符串
        
    Returns:
        结构化输出参数对象，如果构建失败则返回None
    """
    try:
        from vllm.sampling_params import StructuredOutputsParams
        return StructuredOutputsParams(grammar=grammar_str)
    except ImportError:
        pass

    try:
        from vllm.sampling_params import GuidedDecodingParams
        logger.warning("StructuredOutputsParams不可用，使用GuidedDecodingParams（已弃用）")
        return GuidedDecodingParams(grammar=grammar_str)
    except ImportError:
        pass

    logger.error("无法导入结构化输出参数类（StructuredOutputsParams/GuidedDecodingParams），语法约束将不生效")
    return None


class VLLMClient:
    """vLLM离线推理客户端，支持LoRA适配器加载和BNF语法约束。"""

    def __init__(
        self,
        model_path: str,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        top_p: float = 1.0,
        top_k: int = -1,
        stop: Optional[List[str]] = None,
        use_lora: bool = True,
        lora_path: Optional[str] = None,
        tensor_parallel_size: int = 1,
        gpu_memory_utilization: float = 0.9,
        max_loras: int = 1,
        max_lora_rank: int = 16,
        dtype: str = "auto",
        trust_remote_code: bool = False,
        max_model_len: Optional[int] = None,
        grammar_path: Optional[str] = None,
        answer_stop_patterns: Optional[List[str]] = None,
        enforce_eager: bool = False,
        cpu_offload_gb: float = 0.0,
        chat_template_kwargs: Optional[dict] = None,
        enable_prefix_caching: Optional[bool] = None,
        max_num_seqs: Optional[int] = None,
        attention_backend: Optional[str] = None,
        language_model_only: bool = False,
        include_stop_str_in_output: bool = False,
        async_scheduling: Optional[bool] = None,
    ):
        """
        初始化vLLM离线推理客户端
        
        Args:
            model_path: 基础模型路径
            temperature: 采样温度
            max_tokens: 最大生成token数
            top_p: nucleus采样参数
            top_k: top-k采样参数
            stop: 停止词列表
            use_lora: 是否使用LoRA
            lora_path: LoRA适配器路径
            tensor_parallel_size: 张量并行大小
            gpu_memory_utilization: GPU内存利用率
            max_loras: 最大LoRA数量
            max_lora_rank: 最大LoRA秩
            dtype: 数据类型
            trust_remote_code: 是否信任远程代码
            max_model_len: 模型最大序列长度
            grammar_path: BNF语法文件路径，用于结构化输出
            answer_stop_patterns: 答案停止模式列表（正则表达式），
                当输出匹配任一模式时，截断至该行末尾，停止后续生成
        """
        self.model_path = model_path
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.top_p = top_p
        self.top_k = top_k
        self.stop = stop
        self.use_lora = use_lora
        self.lora_path = lora_path
        self.tensor_parallel_size = tensor_parallel_size
        self.gpu_memory_utilization = gpu_memory_utilization
        self.max_loras = max_loras
        self.max_lora_rank = max_lora_rank
        self.dtype = dtype
        self.trust_remote_code = trust_remote_code
        self.max_model_len = max_model_len
        self.grammar_path = grammar_path
        self.answer_stop_patterns = answer_stop_patterns or []
        # 若为 True，stop 字符串会保留在输出中（用于在 # Reasoning 前截断但保持原解析逻辑）
        self.include_stop_str_in_output = include_stop_str_in_output
        self.async_scheduling = async_scheduling
        # 额外传给 apply_chat_template 的关键字参数，如 {"enable_thinking": False}
        self.chat_template_kwargs = dict(chat_template_kwargs or {})
        self.enforce_eager = enforce_eager
        self.cpu_offload_gb = cpu_offload_gb
        self.enable_prefix_caching = enable_prefix_caching
        self.max_num_seqs = max_num_seqs
        # 留空 → env DDST_VLLM_ATTENTION_BACKEND → TRITON_ATTN；"auto" 表示交给 vLLM 自动选择。
        self.attention_backend = attention_backend
        # 多模态架构（如 Qwen3.5）仅做纯文本推理时跳过视觉塔与多模态 dummy profiling
        self.language_model_only = language_model_only

        self._llm = None
        self._lora_request = None
        self._grammar = None
        self._grammar_valid = False
        self._initialized = False
        self._compiled_patterns = self._compile_answer_patterns()

    def _lazy_init(self):
        """延迟初始化LLM引擎"""
        if self._initialized:
            return

        from vllm import LLM
        from vllm.lora.request import LoRARequest

        logger.info(f"加载模型: {self.model_path}")
        logger.info(f"张量并行大小: {self.tensor_parallel_size}")
        logger.info(f"GPU内存利用率: {self.gpu_memory_utilization}")

        llm_kwargs = {
            "model": self.model_path,
            "tensor_parallel_size": self.tensor_parallel_size,
            "gpu_memory_utilization": self.gpu_memory_utilization,
            "dtype": self.dtype,
            "trust_remote_code": self.trust_remote_code,
            "enforce_eager": self.enforce_eager,
        }
        if self.cpu_offload_gb:
            llm_kwargs["cpu_offload_gb"] = self.cpu_offload_gb
            logger.info(f"CPU 权重卸载: {self.cpu_offload_gb} GiB")
        if self.language_model_only:
            llm_kwargs["language_model_only"] = True
            logger.info("仅加载语言模型（跳过视觉塔/多模态 profiling）")

        if self.use_lora and self.lora_path:
            llm_kwargs["enable_lora"] = True
            llm_kwargs["max_loras"] = self.max_loras
            llm_kwargs["max_lora_rank"] = self.max_lora_rank
            logger.info(f"启用LoRA: {self.lora_path}")

        if self.max_model_len:
            llm_kwargs["max_model_len"] = self.max_model_len
        if self.enable_prefix_caching is not None:
            llm_kwargs["enable_prefix_caching"] = self.enable_prefix_caching
        if self.max_num_seqs is not None:
            llm_kwargs["max_num_seqs"] = self.max_num_seqs
        if self.async_scheduling is not None:
            llm_kwargs["async_scheduling"] = self.async_scheduling
            logger.info(f"vLLM async scheduling: {self.async_scheduling}")

        attention_backend = (
            self.attention_backend
            or os.environ.get("DDST_VLLM_ATTENTION_BACKEND", "TRITON_ATTN")
        ).strip()
        if attention_backend and attention_backend.lower() != "auto":
            llm_kwargs["attention_config"] = {"backend": attention_backend}
            logger.info(f"vLLM attention backend: {attention_backend}")

        if self.grammar_path:
            self._load_grammar(self.grammar_path)
            if self._grammar_valid:
                llm_kwargs["structured_outputs_config"] = {"backend": "xgrammar"}
                logger.info("启用结构化输出后端: xgrammar")
            else:
                logger.warning("语法文件验证失败，将不启用结构化输出")

        self._llm = LLM(**llm_kwargs)

        if self.use_lora and self.lora_path:
            self._lora_request = LoRARequest(
                lora_name="default_lora",
                lora_int_id=1,
                lora_path=self.lora_path,
            )
            logger.info(f"LoRA适配器已加载: {self.lora_path}")

        self._initialized = True
        logger.info("vLLM引擎初始化完成")

    def _compile_answer_patterns(self) -> List[re.Pattern]:
        """预编译答案停止模式的正则表达式"""
        compiled = []
        for pattern in self.answer_stop_patterns:
            try:
                compiled.append(re.compile(pattern, re.IGNORECASE))
                logger.debug(f"答案停止模式已编译: {pattern}")
            except re.error as e:
                logger.warning(f"答案停止模式编译失败，已跳过: {pattern}, 错误: {e}")
        return compiled

    def _truncate_at_answer(self, text: str) -> str:
        """
        根据答案停止模式截断输出文本
        
        当输出中匹配到任一答案停止模式时，截断至该行末尾，
        丢弃匹配行之后的所有内容，实现"生成答案后停止"的效果。
        
        Args:
            text: 模型原始输出文本
            
        Returns:
            截断后的文本（如果匹配到答案模式）或原始文本
        """
        if not self._compiled_patterns:
            return text

        last_match_end = -1
        for pattern in self._compiled_patterns:
            for match in pattern.finditer(text):
                match_end = match.end()
                newline_after = text.find("\n", match_end)
                if newline_after != -1:
                    candidate_end = newline_after
                else:
                    candidate_end = len(text)
                if candidate_end > last_match_end:
                    last_match_end = candidate_end

        if last_match_end > 0:
            truncated = text[:last_match_end]
            if truncated != text:
                logger.debug(
                    f"答案模式截断: 原始长度={len(text)}, 截断后长度={len(truncated)}"
                )
            return truncated

        return text

    def _load_grammar(self, grammar_path: str):
        """
        加载并验证BNF语法文件
        
        Args:
            grammar_path: BNF语法文件路径
        """
        try:
            with open(grammar_path, 'r', encoding='utf-8') as f:
                grammar_str = f.read()

            if not grammar_str.strip():
                logger.warning(f"语法文件为空: {grammar_path}")
                self._grammar = None
                self._grammar_valid = False
                return

            self._grammar_valid = _validate_grammar(grammar_str)
            if self._grammar_valid:
                self._grammar = grammar_str
                logger.info(f"语法文件已加载并验证通过: {grammar_path}")
            else:
                self._grammar = None
                logger.error(f"语法文件验证失败，将不使用语法约束: {grammar_path}")
        except Exception as e:
            logger.error(f"无法加载语法文件: {e}")
            self._grammar = None
            self._grammar_valid = False

    def _build_sampling_params(self) -> tuple:
        """
        构建采样参数，包含语法约束
        
        Returns:
            (SamplingParams类, 采样参数字典)
        """
        from vllm import SamplingParams

        sampling_kwargs = {
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "top_p": self.top_p,
            "top_k": self.top_k,
        }

        if self.stop:
            sampling_kwargs["stop"] = self.stop
            if self.include_stop_str_in_output:
                sampling_kwargs["include_stop_str_in_output"] = True

        if self._grammar:
            structured_outputs = _build_structured_outputs(self._grammar)
            if structured_outputs is not None:
                param_name = "structured_outputs"
                if not hasattr(SamplingParams(), param_name):
                    param_name = "guided_decoding"
                    logger.warning("使用guided_decoding参数（已弃用）")
                sampling_kwargs[param_name] = structured_outputs
                logger.debug(f"语法约束已设置，参数名: {param_name}")
            else:
                logger.error("无法构建结构化输出参数，语法约束将不生效")

        return SamplingParams, sampling_kwargs

    def generate(self, prompt: str) -> str:
        """
        生成单个提示词的回复
        
        Args:
            prompt: 输入提示词
            
        Returns:
            生成的文本（已应用答案模式截断）
        """
        self._lazy_init()

        SamplingParams, sampling_kwargs = self._build_sampling_params()
        sampling_params = SamplingParams(**sampling_kwargs)

        if self._lora_request:
            outputs = self._llm.generate([prompt], sampling_params, lora_request=self._lora_request)
        else:
            outputs = self._llm.generate([prompt], sampling_params)

        raw_text = outputs[0].outputs[0].text
        return self._truncate_at_answer(raw_text)

    def generate_batch(self, prompts: List[str]) -> List[str]:
        """
        批量生成多个提示词的回复
        
        Args:
            prompts: 输入提示词列表
            
        Returns:
            生成的文本列表（已应用答案模式截断）
        """
        self._lazy_init()

        SamplingParams, sampling_kwargs = self._build_sampling_params()
        sampling_params = SamplingParams(**sampling_kwargs)

        if self._lora_request:
            outputs = self._llm.generate(prompts, sampling_params, lora_request=self._lora_request)
        else:
            outputs = self._llm.generate(prompts, sampling_params)

        return [self._truncate_at_answer(output.outputs[0].text) for output in outputs]

    def generate_batch_with_chat(self, prompts: List[str]) -> List[str]:
        """
        批量生成多个提示词的回复，应用模型的chatML模板
        
        将每个提示词包装为user消息，使用tokenizer的apply_chat_template
        方法应用模型对应的聊天模板格式
        
        Args:
            prompts: 输入提示词列表
            
        Returns:
            生成的文本列表（已应用答案模式截断）
        """
        self._lazy_init()

        # 构建消息列表，每个prompt包装为user消息
        messages_list = [{"role": "user", "content": prompt} for prompt in prompts]
        
        # 应用聊天模板
        formatted_prompts = self._apply_chat_template_batch(messages_list)

        SamplingParams, sampling_kwargs = self._build_sampling_params()
        sampling_params = SamplingParams(**sampling_kwargs)

        if self._lora_request:
            outputs = self._llm.generate(formatted_prompts, sampling_params, lora_request=self._lora_request)
        else:
            outputs = self._llm.generate(formatted_prompts, sampling_params)

        return [self._truncate_at_answer(output.outputs[0].text) for output in outputs]

    def _apply_chat_template_batch(self, messages_list: List[dict]) -> List[str]:
        """
        批量应用聊天模板
        
        Args:
            messages_list: 消息列表，每个元素为单条user消息
            
        Returns:
            格式化后的提示词列表
        """
        try:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(
                self.model_path,
                trust_remote_code=self.trust_remote_code,
            )
            formatted_prompts = []
            for messages in messages_list:
                prompt = tokenizer.apply_chat_template(
                    [messages],
                    tokenize=False,
                    add_generation_prompt=True,
                    **self.chat_template_kwargs,
                )
                formatted_prompts.append(prompt)
            return formatted_prompts
        except Exception as e:
            logger.warning(f"无法批量应用聊天模板: {e}, 使用简单格式")
            formatted_prompts = []
            for messages in messages_list:
                content = messages.get("content", "")
                formatted_prompts.append(f"<|user|>\n{content}\n<|assistant|>\n")
            return formatted_prompts

    def generate_with_chat(self, messages: list) -> str:
        """
        使用聊天格式生成回复
        
        Args:
            messages: 消息列表，每条消息包含 'role' 和 'content'
            
        Returns:
            生成的文本
        """
        self._lazy_init()

        prompt = self._apply_chat_template(messages)
        return self.generate(prompt)

    def _apply_chat_template(self, messages: list) -> str:
        """
        应用聊天模板
        
        Args:
            messages: 消息列表
            
        Returns:
            格式化后的提示词
        """
        try:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(
                self.model_path,
                trust_remote_code=self.trust_remote_code,
            )
            prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            return prompt
        except Exception as e:
            logger.warning(f"无法应用聊天模板: {e}, 使用简单格式")
            formatted = ""
            for msg in messages:
                role = msg.get("role", "user")
                content = msg.get("content", "")
                formatted += f"<|{role}|>\n{content}\n"
            formatted += "<|assistant|>\n"
            return formatted

    def get_model_info(self) -> dict:
        """获取模型信息"""
        return {
            "model_path": self.model_path,
            "use_lora": self.use_lora,
            "lora_path": self.lora_path if self.use_lora else None,
            "tensor_parallel_size": self.tensor_parallel_size,
            "gpu_memory_utilization": self.gpu_memory_utilization,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "grammar_path": self.grammar_path,
            "grammar_valid": self._grammar_valid,
            "answer_stop_patterns": self.answer_stop_patterns,
        }
