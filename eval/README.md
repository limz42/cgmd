# vLLM 数据集评估工具

基于 vLLM API 的本地大模型评估工具，支持多种数据集的自动化测试与准确率统计。

## 项目结构

```
eval/
├── configs/
│   └── config.yaml          # 默认配置文件
├── data/                    # 数据集目录（已有）
├── src/
│   ├── evaluate.py          # 主评估脚本
│   ├── vllm_client.py       # vLLM API 客户端
│   └── evaluators/          # 各数据集的评估逻辑
│       ├── base.py          # 基类与通用工具
│       ├── anli.py          # ANLI（自然语言推理）
│       ├── arc.py           # ARC（科学选择题）
│       ├── csqa.py          # CSQA（常识问答）
│       ├── date.py          # Date（日期推理）
│       ├── gsm8k.py         # GSM8K（数学应用题）
│       ├── math.py          # MATH（高级数学）
│       └── sqa.py           # SQA（策略问答）
├── logs/                    # 日志输出目录
├── results/                 # 结果输出目录
├── requirements.txt         # Python 依赖
└── run.sh                   # 快捷启动脚本
```

## 环境要求

- Python 3.8+
- 本地部署的 vLLM 服务（兼容 OpenAI API 格式）

## 安装

```bash
pip install -r requirements.txt
```

## 配置

默认配置文件位于 `configs/config.yaml`，主要配置项如下：

```yaml
vllm:
  api_url: "http://localhost:8000/v1/completions"  # vLLM API 地址
  model_name: "gemma-7b"                            # 模型名称
  temperature: 0.0                                  # 采样温度
  max_tokens: 2048                                  # 最大生成 token 数

lora:
  use_lora: true                                    # 是否启用 LoRA
  lora_path: "/path/to/lora"                        # LoRA 适配器路径

eval:
  data_dir: "data"                                  # 数据集目录
  batch_size: 16                                    # 每处理多少个样本保存一次结果
  log_dir: "logs"                                   # 日志目录
  result_dir: "results"                             # 结果目录
  log_level: "INFO"                                 # 日志级别

datasets:                                           # 要评估的数据集列表
  - ANLI_test.json
  - ARC_test.json
  - CSQA_test.json
  - Date_test.json
  - GSM8K_test.json
  - MATH_test.json
  - SQA_test.json
```

## 使用方法

### 基本用法

使用默认配置运行全部数据集：

```bash
./run.sh
```

或直接运行：

```bash
python src/evaluate.py --config configs/config.yaml
```

### 命令行参数

所有命令行参数会覆盖配置文件中的对应值：

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--config` | 配置文件路径 | `configs/config.yaml` |
| `--api-url` | vLLM API 地址 | 配置文件中的值 |
| `--model-name` | 模型名称 | 配置文件中的值 |
| `--use-lora` | 启用 LoRA 适配器 | — |
| `--no-lora` | 禁用 LoRA 适配器 | 默认启用 |
| `--lora-path` | LoRA 适配器路径 | 配置文件中的值 |
| `--datasets` | 要评估的数据集列表 | 配置文件中的列表 |
| `--batch-size` | 保存检查点的间隔样本数 | 16 |
| `--temperature` | 采样温度 | 0.0 |
| `--max-tokens` | 最大生成 token 数 | 2048 |
| `--log-level` | 日志级别（DEBUG/INFO/WARNING/ERROR） | INFO |

### 常用示例

**仅评估 GSM8K 数据集，不使用 LoRA：**

```bash
./run.sh --no-lora --datasets GSM8K_test.json
```

**指定自定义 vLLM 地址：**

```bash
./run.sh --api-url http://192.168.1.100:8000/v1/completions
```

**评估多个数据集：**

```bash
./run.sh --datasets GSM8K_test.json MATH_test.json ARC_test.json
```

**调整保存间隔为 32 个样本：**

```bash
./run.sh --batch-size 32
```

## 输出说明

### 日志文件

日志保存在 `logs/` 目录，文件名格式为 `eval_YYYYMMDD_HHMMSS.log`，包含：
- 每个样本的处理进度
- 检查点保存信息（含当前准确率）
- 数据集评估完成统计

### 结果文件

结果保存在 `results/` 目录：

- **单个数据集结果**：`{数据集名}_results.json`
  ```json
  {
    "dataset": "GSM8K_test.json",
    "total_samples": 1319,
    "correct": 1050,
    "accuracy": 0.7961,
    "elapsed_seconds": 3245.67,
    "results": [ /* 每个样本的详细信息 */ ]
  }
  ```

- **总体汇总**：`overall_summary_YYYYMMDD_HHMMSS.json`

### 检查点文件

每处理 `batch_size` 个样本会自动保存检查点，文件名格式：
`{数据集名}_results_checkpoint_{样本数}.json`

## 支持的数据集

| 数据集 | 任务类型 | 答案格式 | 评估方式 |
|--------|----------|----------|----------|
| ANLI | 自然语言推理（3 分类） | A/B/C | 精确匹配 |
| ARC | 科学选择题（4 选 1） | A/B/C/D | 精确匹配 |
| CSQA | 常识问答（5 选 1） | A/B/C/D/E | 精确匹配 |
| Date | 日期推理（6 选 1） | A-F | 精确匹配 |
| GSM8K | 数学应用题 | 数值 | 数值比较（容差 0.01） |
| MATH | 高级数学 | LaTeX 表达式 | 标准化后比较 |
| SQA | 策略问答（是/否） | yes/no | 精确匹配 |

## 模型回答格式

模型回复的答案需要包含以下格式：

```
Final Answer: [答案内容]
```

评估器会自动提取 `Final Answer:` 后的内容并与标准答案进行比对。

## 添加自定义数据集评估

1. 在 `src/evaluators/` 下创建新的评估器文件，继承 `BaseEvaluator`
2. 实现三个抽象方法：
   - `build_prompt(sample)` — 构建提示词
   - `extract_answer(response, sample)` — 从模型输出提取答案
   - `evaluate_answer(predicted, gold)` — 判断答案是否正确
3. 在 `src/evaluators/__init__.py` 的 `EVALUATOR_MAP` 中注册

## 注意事项

- 确保 vLLM 服务在评估前已启动并可正常访问
- LoRA 适配器路径需要与实际文件路径一致
- 大数据集评估耗时较长，建议通过 `--datasets` 参数选择性评估
