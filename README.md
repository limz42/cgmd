# ddst-dag-distill

基于因果图（DAG）的推理蒸馏实现：从教师模型生成 DAG 与推理数据，经验证/融合构建训练数据，用 LoRA 微调学生模型，并支持 DMASW（依赖缺失感知稀疏加权）续训与多条件评测。

本仓库是整理后的**代码与原始数据快照**：

- 仅包含实现源码、配置、提示词模板/语法文本与说明文件；
- 仅包含各数据集最原始的 train / test 划分，**不包含**任何图生成、融合、自蒸馏等增强数据，也**不包含**任何实验评测结果、模型适配器、检查点或生成中间产物；
- 代码中的模型/数据路径为通用占位路径，可通过配置文件或命令行参数覆盖。

## 目录结构

```text
.
├── run.py                      # 统一流水线启动器（data_generate → fusion → refine → train → dmasw → eval）
├── configs/                    # 统一配置
│   ├── pipeline.yaml           # 总编排配置：stages / venvs / 数据流 / 模型与数据集
│   ├── data_generate.yaml      # 数据生成配置
│   ├── fusion.yaml             # 图融合配置
│   ├── profiles/               # 超参覆盖层（如 paper.yaml）
│   ├── train/                  # 训练基础配置与模型/数据集注册表
│   └── eval/                   # 评估配置
├── data/
│   ├── train/                  # 原始训练集（仅 question、gold_answer）
│   ├── test/                   # 原始测试集（官方划分原样保留）
│   └── README.md               # 数据来源、字段与使用说明
├── data-generate/              # 数据生成子项目（vLLM 离线推理、提示词、融合模板）
├── train/                      # 训练子项目（LoRA / QLoRA、DMASW、LLaMA-Factory + TRL）
├── eval/                       # 评估子项目（vLLM + LoRA 推理、评测器、模板、语法）
├── scripts/                    # 实验、数据处理与辅助脚本
├── pyproject.toml              # Python 项目定义（基础 deps + infer/train extras）
├── uv.lock                     # 基础环境锁文件
└── .python-version             # Python 3.11
```

## 数据

原始划分位于 `data/`：

| 数据集 | train 条数 | test 条数 |
|---|---:|---:|
| ANLI | 883 | 1200 |
| ARC | 1405 | 1172 |
| CSQA | 6437 | 1221 |
| Date | 199 | 169 |
| GSM8K | 5948 | 1319 |
| MATH | 1268 | 5000 |
| SQA | 1678 | 229 |
| TabMWP | 15416 | 7686 |

- `data/train/<DS>.json`：仅保留原始字段 `question`、`gold_answer`；
- `data/test/<DS>_test.json`：保留官方测试划分的全部原始字段（如 `question`、`gold_answer`、`gold_explanation`、`level`、`type`）。

代码中的配置默认从子项目内读取数据，如需直接运行，可先复制到对应位置：

```bash
mkdir -p train/data/input eval/data
cp data/train/*.json train/data/input/
cp data/test/*_test.json eval/data/
```

详见 `data/README.md`。部分配置（如 `GSM8K_smoke`、`GSM8K_fused` 等）对应运行期派生数据，未随本仓库提供，需按流水线重新生成或调整配置。

## 环境

项目在 Python 3.11 下开发，使用 [uv](https://docs.astral.sh/uv/) 管理环境。推理与训练依赖的 PyTorch / vLLM / LLaMA-Factory 版本约束不同，建议使用独立虚拟环境：

```bash
# 基础环境（流水线编排、数据分析等）
uv sync

# 推理环境（data-generate + eval，vLLM）
uv venv .venv-infer --python 3.11
uv pip install --python .venv-infer/bin/python -e ".[infer]"

# 训练环境（train，LLaMA-Factory 训练栈）
uv venv .venv-train --python 3.11
uv pip install --python .venv-train/bin/python -e ".[train]"
```

依赖声明见 `pyproject.toml`（`[project.dependencies]` 与 `[project.optional-dependencies]` 的 `infer` / `train`）。如需 flash-attn，可在匹配的 CUDA 工具链下执行 `bash train/install_flash_attn.sh`。若使用较新的消费级 GPU（如 RTX 50 系列），需安装对应 CUDA 版本（如 cu128）的 PyTorch/vLLM wheel。

模型路径默认通过配置/命令行指定（如 `--model-path`、`--model-base-path`），本仓库不包含模型权重。

## 使用方式

### 统一启动器 `run.py`

```bash
# 查看命令但不执行
.venv/bin/python run.py --dry-run

# 运行指定阶段（可用阶段：data_generate, fusion, refine, train, dmasw, eval）
.venv/bin/python run.py --stages train eval --dataset GSM8K --model gemma-7b-it

# 使用超参覆盖层
.venv/bin/python run.py --profile configs/profiles/paper.yaml --dry-run

# 单独运行 DMASW 续训（需先有 stage-1 adapter 与训练数据）
.venv/bin/python run.py --stages dmasw --dataset GSM8K --model gemma-7b-it --gpu 0
```

`run.py` 主要参数：`--config`、`--profile`、`--stages`、`--gpu`、`--dataset`、`--model`、`--lora-path`、`--train-input`、`--dry-run`。

`configs/pipeline.yaml` 定义了：

- **`run.stages`** — 阶段顺序；
- **`run.venvs`** — 各阶段使用的 Python 解释器；
- **`dataset`** — 数据集名及数据生成/评测文件映射；
- **`model`** — 训练 registry 模型 key 与推理模型路径；
- **`stages.<name>`** — 各阶段的 `cwd` / `entry` / `config` / `args` / `overrides` / `env`；
- **`data_flow`** — 阶段间数据衔接（如 `prefer_fused_positive` 与 LoRA 路径模板）。

### 各子项目独立运行

```bash
# 数据生成（.venv-infer）
cd data-generate && ../.venv-infer/bin/python main.py --config ../configs/data_generate.yaml

# 训练（.venv-train）
cd train && ../.venv-train/bin/python train.py \
    --base_config ../configs/train/base.yaml \
    --registry ../configs/train/registry.yaml \
    --model gemma-7b-it --dataset GSM8K

# 评估（.venv-infer）
cd eval && ../.venv-infer/bin/python src/evaluate.py \
    --config ../configs/eval/config.yaml \
    --model-name google/gemma-7b-it --use-lora \
    --lora-path ../train/adapters/gemma-7b-it/GSM8K/multi_task/final \
    --datasets GSM8K_test.json --max-samples 10
```

## 主要流程

| 阶段 | 作用 | 主要产物（运行期生成，不随仓库提供） |
|---|---|---|
| `data_generate` | 多教师模型生成候选 DAG 与推理并验证 | 候选图、正/负样本数据 |
| `fusion` | 融合多教师 DAG 与推理 | `fused_dag` / `fused_dag_reasoning` |
| `refine` | 可选错误感知修订 | 修订后数据 |
| `train` | 构建多任务/多损失训练数据并 LoRA 微调 | `train/adapters/.../final` |
| `dmasw` | 学生采样图 → 判别模型检测缺失因果对 → 初始化自 stage-1 做稀疏加权续训 | `dmasw/final` |
| `eval` | LoRA 联合生成 DAG+推理并按数据集评测 | 评测结果 |

提示词模板位于 `data-generate/prompts/`、`train/prompts/`、`eval/prompts/`；语法约束位于 `eval/grammars/`；配置位于 `configs/` 与各子项目的 `config/` / `configs/`。

## 注意事项

- **数据注册**：新增训练数据集需在 `configs/train/registry.yaml` 注册，并在 `train/config/datasets/` 添加对应 yaml（registry 按文件名解析，目录结构不可随意移动）。
- **数据路径**：`train/config/datasets/*.yaml` 中的输入路径是相对 `train/` 的 `data/input/...`；`eval/src/evaluate.py` 默认读取 `eval/data/...`。如直接运行请按上节复制原始数据。
- **vLLM 注意力后端**：旧驱动或未匹配的 FlashAttention 轮子可能触发 PTX 不兼容，可在 `data-generate/src/config.py` 的 `attention_backend`、`configs/data_generate.yaml`、`configs/eval/config.yaml` 或环境变量 `DDST_VLLM_ATTENTION_BACKEND` 中指定 `TRITON_ATTN`；`pipeline.yaml` 已为生成/评测阶段注入 `VLLM_USE_FLASHINFER_SAMPLER=0`。
- **LoRA 外部依赖**：`data-generate` 的 `neg_generate` 阶段可选地依赖一个预训练 LoRA（`configs/data_generate.yaml` 的 `model.lora_path`），主 SFT 链路（`pos_generate + sft_build`）不需要。
- **GPU**：训练支持 OOM 跨卡回退（`train/src/gpu_manager.py`），可用 `--no_gpu_fallback` 固定单卡；`--gpu` 指定物理 GPU。
