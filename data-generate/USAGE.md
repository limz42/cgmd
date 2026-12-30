# 功能文档 — 命令与用法说明

## 命令行入口

```bash
python main.py [选项]
```

## 全部命令行参数

| 参数 | 缩写 | 类型 | 默认值 | 说明 |
|------|------|------|--------|------|
| `--config` | `-c` | str | `config.yaml` | 配置文件路径 |
| `--mode` | — | choice | `resume` | 运行模式：`restart`（从头开始）或 `resume`（从断点继续） |
| `--stage` | — | nargs+ | 全部阶段 | 指定运行阶段，可选值见下方 |
| `--status` | — | flag | False | 查看当前各阶段的断点续传状态摘要 |
| `--input` | — | str | 配置文件中的 `input_dir` | 覆盖输入目录（优先级高于配置文件） |
| `--output` | — | str | 配置文件中的 `output_dir` | 覆盖输出目录（优先级高于配置文件） |

## 阶段说明（--stage 可选值）

| 阶段名 | 说明 |
|--------|------|
| `pos_generate` | 正样本生成 — 使用生成模型构建 DAG，验证模型迭代验证，筛选与标准答案匹配的正样本 |
| `sft_build` | SFT 数据构建 — 将正样本转为 Alpaca 格式，生成 DAG 生成和因果推理两种 SFT 数据 |
| `neg_generate` | 负样本生成 — 使用 LoRA 微调模型重新生成 DAG，通过图同构检测筛选非同构负样本 |
| `dpo_build` | DPO 数据构建 — 将正负样本配对为 chosen/rejected 对，清洗后输出 DPO 训练数据 |

## 常用命令示例

### 1. 运行完整流水线

```bash
python main.py
```

默认以 `resume` 模式运行全部四个阶段（`pos_generate → sft_build → neg_generate → dpo_build`），从 `config.yaml` 读取配置。

### 2. 从头开始运行

```bash
python main.py --mode restart
```

清除所有已保存的断点状态，从头运行全部阶段。

### 3. 运行指定阶段

```bash
# 仅运行正样本生成
python main.py --stage pos_generate

# 运行正样本生成和负样本生成
python main.py --stage pos_generate neg_generate

# 仅构建 DPO 数据
python main.py --stage dpo_build
```

### 4. 从中断处继续

```bash
python main.py --mode resume
```

自动加载各阶段已保存的状态，从中断处继续处理。

### 5. 查看当前状态

```bash
python main.py --status
```

输出各阶段已保存的状态信息，包括时间戳、处理进度等。

### 6. 指定配置文件

```bash
python main.py --config /path/to/my_config.yaml
```

### 7. 覆盖输入/输出目录

```bash
python main.py --input /path/to/input --output /path/to/output
```

命令行指定的路径优先级高于配置文件中的设置。

### 8. 组合使用

```bash
# 使用自定义配置，从头运行指定阶段
python main.py -c my_config.yaml --mode restart --stage pos_generate sft_build

# 指定输入输出，继续运行负样本生成和DPO构建
python main.py --input data/new_input --output data/new_output --stage neg_generate dpo_build
```

## 流水线执行流程

```
输入数据 (JSON)
    │
    ▼
┌─────────────────┐
│  pos_generate   │  生成模型 → DAG → 验证模型 → 推理 → 答案匹配
│  (迭代最多3次)   │  匹配 → 正样本 | 不匹配 → 下一轮迭代
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│   sft_build     │  正样本 → Alpaca 格式 (sft_dag.json + sft_reasoning.json)
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  neg_generate   │  LoRA模型 → 生成新DAG → 图同构检测 → 非同构 = 负样本
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│   dpo_build     │  正样本(chosen) + 负样本(rejected) → DPO训练数据 → 清洗
└─────────────────┘
         │
         ▼
输出数据 (dpo_final.json)
```

## 输出文件说明

| 文件路径 | 所属阶段 | 说明 |
|----------|----------|------|
| `<output>/<数据集>/pos_generate/iteration_N.json` | pos_generate | 第 N 轮迭代的匹配/未匹配结果 |
| `<output>/<数据集>/pos_generate/final_dataset.json` | pos_generate | 最终合并的正负样本数据集 |
| `<output>/<数据集>/pos_generate/generate_iterN_batchM.json` | pos_generate | 生成阶段中间结果 |
| `<output>/<数据集>/pos_generate/validate_iterN_batchM.json` | pos_generate | 验证阶段中间结果 |
| `<output>/<数据集>/sft_build/sft_dag.json` | sft_build | DAG 生成任务 SFT 数据 |
| `<output>/<数据集>/sft_build/sft_reasoning.json` | sft_build | 因果推理任务 SFT 数据 |
| `<output>/<数据集>/neg_generate/filtered_dags.json` | neg_generate | 过滤后的有效 DAG |
| `<output>/<数据集>/neg_generate/negative_batch_N.json` | neg_generate | 负样本批次中间结果 |
| `<output>/<数据集>/neg_generate/negative_samples.json` | neg_generate | 最终负样本 |
| `<output>/<数据集>/dpo_build/dpo_raw.json` | dpo_build | 原始 DPO 数据对 |
| `<output>/<数据集>/dpo_build/dpo_final.json` | dpo_build | 清洗后的 DPO 训练数据 |
| `<output>/preview/*.json` | 全局 | 各阶段最终产物的随机抽样预览 |
| `<output>/state/*_state.json` | 全局 | 断点续传状态文件 |
| `logs/pipeline_*.log` | 全局 | 运行日志 |

## 异常处理

- **中断恢复**：流水线因异常或 `Ctrl+C` 中断时，状态自动保存。使用 `--mode resume` 即可从断点继续。
- **GPU 显存不足**：模型加载时自动检测 GPU 空闲显存，从 60% 开始逐步降低 `gpu_memory_utilization`，最低至 10%。若仍无法加载，程序挂起等待 20 分钟后重试。
- **模型加载失败**：自动重试，间隔 20 分钟。
