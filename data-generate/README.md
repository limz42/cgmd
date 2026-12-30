# Causal Reasoning Data Generation Pipeline

基于因果推理的数据生成流水线，用于自动生成因果图（DAG）正负样本，并构建 SFT / DPO 训练数据集。

## 项目概述

本项目实现了一个完整的因果推理数据生成流水线，包含四个核心阶段：

1. **正样本生成（pos_generate）**：使用生成模型为问题构建因果图（DAG），再由验证模型对因果图进行推理验证，通过迭代筛选出与标准答案匹配的正样本。
2. **SFT 数据构建（sft_build）**：将正样本转换为 Alpaca 格式的 SFT 训练数据，包含"生成因果图"和"依据因果图推理"两种任务。
3. **负样本生成（neg_generate）**：使用 LoRA 微调后的模型重新生成因果图，通过 NetworkX 图同构检测筛选出与正样本不同构的负样本。
4. **DPO 数据构建（dpo_build）**：将正负样本配对，构建 DPO（Direct Preference Optimization）训练数据，包含 chosen（正样本因果图+推理）和 rejected（负样本因果图）。

## 项目结构

```
data-generate/
├── main.py                          # 入口脚本，命令行参数解析与流水线调度
├── config.yaml                      # 配置文件
├── src/
│   ├── __init__.py
│   ├── config.py                    # 配置加载（dataclass 定义 + YAML 解析）
│   ├── model_manager.py             # 模型管理（vLLM 加载/卸载/批量推理）
│   ├── state_manager.py             # 状态管理（断点续传）
│   ├── dag_generator.py             # 正样本生成器（生成+验证迭代）
│   ├── neg_generator.py             # 负样本生成器（LoRA+图同构检测）
│   ├── sft_builder.py               # SFT 数据构建器
│   ├── dpo_builder.py               # DPO 数据构建器
│   ├── cleaner.py                   # 数据清洗（长度/格式过滤）
│   ├── prompt_loader.py             # Prompt/Fewshot 统一加载工具
│   ├── utils.py                     # 工具函数（答案提取/匹配/JSON 读写）
│   └── data_preview.py              # 数据预览（随机抽样）
├── prompts/
│   ├── pos_generate/                # 正样本生成阶段
│   │   ├── dag_generation.md        # DAG 生成提示词模板
│   │   ├── dag_validation.md        # DAG 验证提示词模板
│   │   └── fewshot/                 # 小样本示例（按数据集分类）
│   │       ├── default.json         # 默认兜底示例
│   │       ├── GSM8K.json
│   │       ├── MATH.json
│   │       ├── ARC.json
│   │       ├── CSQA.json
│   │       ├── SQA.json
│   │       ├── ANLI.json
│   │       └── Date.json
│   ├── sft_build/                   # SFT 数据构建阶段
│   │   ├── instruct_dag.md          # DAG 生成任务指令
│   │   └── instruct_reasoning.md    # 因果推理任务指令
│   ├── neg_generate/                # 负样本生成阶段
│   │   ├── negative_generation.md   # 负样本生成提示词模板
│   │   └── fewshot/                 # 小样本示例（按数据集分类）
│   │       ├── GSM8K.json
│   │       ├── MATH.json
│   │       ├── ARC.json
│   │       ├── CSQA.json
│   │       ├── SQA.json
│   │       ├── ANLI.json
│   │       └── Date.json
│   └── dpo_build/                   # DPO 数据构建阶段
│       └── instruct.md              # DPO 训练数据指令
├── data/
│   ├── input/                       # 输入数据目录
│   └── output/                      # 输出数据目录
│       ├── intermediate/            # 中间数据
│       ├── preview/                 # 数据预览
│       ├── sft/                     # SFT 训练数据
│       ├── dpo/                     # DPO 训练数据
│       └── state/                   # 断点续传状态
└── logs/                            # 运行日志
```

## 环境要求

- Python >= 3.8
- CUDA GPU（用于 vLLM 模型推理）
- 依赖库见 `requirements.txt`

## 安装

```bash
pip install -r requirements.txt
```

## 配置说明

所有配置集中在 `config.yaml` 中，主要包含三部分：

### 模型配置（model）

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `model_path` | `/workspace/models/Qwen` | 模型根目录 |
| `generator_model_name` | `Qwen3.5-4B` | DAG 生成模型名称 |
| `validator_model_name` | `Qwen3-1.7B` | DAG 验证模型名称 |
| `neg_generator_model_name` | `Qwen3.5-4B` | 负样本生成模型名称 |
| `lora_path` | `""` | LoRA 适配器路径（为空则不使用） |
| `temperature` | `0.7` | 生成温度 |
| `max_tokens` | `4096` | 最大生成 token 数 |
| `top_p` | `0.9` | Top-p 采样参数 |
| `max_model_len` | `4096` | 模型最大上下文长度 |

### 路径配置（paths）

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `input_dir` | `data/input` | 输入数据目录 |
| `output_dir` | `data/output` | 输出数据目录 |
| `intermediate_dir` | `data/output/intermediate` | 中间数据目录 |
| `preview_dir` | `data/output/preview` | 预览数据目录 |
| `sft_dir` | `data/output/sft` | SFT 数据目录 |
| `dpo_dir` | `data/output/dpo` | DPO 数据目录 |
| `logs_dir` | `logs` | 日志目录 |
| `state_dir` | `data/output/state` | 状态目录 |
| `prompts_dir` | `prompts` | 提示词目录 |

### 处理配置（processing）

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `batch_size` | `16` | 批处理大小 |
| `max_iterations` | `3` | 正样本生成最大迭代次数 |
| `save_frequency` | `16` | 保存频率（每 N 条保存一次） |
| `max_length` | `2000` | 数据清洗最大长度 |

## 输入数据格式

输入数据为 JSON 文件，放置在 `data/input/` 目录下，每条样本包含以下字段：

```json
[
  {
    "question": "问题文本",
    "forward_reasoning": "前向推理过程",
    "gold_answer": "标准答案"
  }
]
```

## 输出数据说明

### 正样本生成输出

- `data/output/<数据集名>/pos_generate/` — 每次迭代的生成/验证结果及最终合并数据集

### SFT 训练数据

- `sft_dag.json` — 因果图生成任务（instruction + question → dag）
- `sft_reasoning.json` — 因果推理任务（instruction + question + dag → reasoning）

### 负样本生成输出

- `data/output/<数据集名>/neg_generate/negative_samples.json` — 负样本列表

### DPO 训练数据

- `dpo_raw.json` — 原始 DPO 数据对
- `dpo_final.json` — 清洗后的 DPO 数据（prompt + chosen + rejected）

### 预览数据

- `data/output/preview/` — 每个阶段最终产物的随机抽样预览（最多 10 条）

## 特性

- **断点续传**：每个阶段自动保存处理状态，中断后可通过 `--mode resume` 继续
- **自适应 GPU 显存**：vLLM 启动时自动检测 GPU 空闲显存，动态调整 `gpu_memory_utilization`
- **模型自动切换**：不同阶段自动加载/卸载所需模型，释放 GPU 显存
- **批量推理**：使用 vLLM 离线批量推理模式，提升推理效率
- **数据清洗**：自动过滤超长和格式不符的样本
- **中间数据保留**：所有中间数据分类保存，便于调试和分析
