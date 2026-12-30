# 各阶段 Prompt 模板与 Fewshot 依赖关系

## 总览

所有 prompt 模板和 fewshot 均从外部文件加载，无硬编码指令。每个阶段的文件存放在各自目录中。

| 阶段 | Prompt 模板 | Fewshot 文件 | 加载方式 |
|------|-------------|-------------|---------|
| pos_generate | `prompts/pos_generate/dag_generation.md` + `dag_validation.md` | `prompts/pos_generate/fewshot/<数据集名>.json` | `prompt_loader.load_prompt` + `load_fewshot` + `format_prompt_with_fewshot` |
| sft_build | `prompts/sft_build/instruct_dag.md` + `instruct_reasoning.md` | 无 | `prompt_loader.load_prompt` |
| neg_generate | `prompts/neg_generate/negative_generation.md` | `prompts/neg_generate/fewshot/<数据集名>.json` | `prompt_loader.load_prompt` + `load_fewshot` + `format_prompt_with_fewshot` |
| dpo_build | `prompts/dpo_build/instruct.md` | 无 | `prompt_loader.load_prompt` |

---

## 共享加载工具：`src/prompt_loader.py`

所有阶段统一使用 `prompt_loader` 模块加载 prompt 和 fewshot：

| 函数 | 说明 |
|------|------|
| `load_prompt(prompts_dir, stage, filename)` | 从 `prompts_dir/<stage>/<filename>` 加载 prompt 模板 |
| `load_fewshot(prompts_dir, stage, dataset_name)` | 从 `prompts_dir/<stage>/fewshot/` 加载 fewshot，按数据集名匹配 |
| `format_prompt_with_fewshot(template, fewshot, **task_kwargs)` | 将 fewshot 和任务参数合并格式化到模板中 |

### Fewshot 加载优先级

1. 优先加载与输入文件同名的 fewshot（如输入 `GSM8K.json` → 加载 `fewshot/GSM8K.json`）
2. 其次加载 `default.json` 作为兜底
3. 再次加载目录下第一个 `.json` 文件
4. 若均不存在，返回空列表

---

## 阶段一：pos_generate（正样本生成）

### 依赖的 Prompt 模板

#### 1. `prompts/pos_generate/dag_generation.md`

- **加载位置**：`DAGGenerator.__init__()` → `self.gen_template = load_prompt(prompts_dir, "pos_generate", "dag_generation.md")`
- **使用位置**：`DAGGenerator._generate_dags()` → `format_prompt_with_fewshot(self.gen_template, fewshot, question=..., forward_reasoning=...)`
- **模板占位符**：
  - Fewshot 占位符：`{f_question}`、`{f_forward_reasoning}`、`{f_dag}`
  - 任务占位符：`{question}`、`{forward_reasoning}`
- **模板结构**：Role（角色声明）+ Instructions（指令）+ Few-Shot Example（动态注入）+ Your Task（任务）
- **调用模型**：`generator_model_name`（默认 Qwen3.5-4B），temperature=0.3

#### 2. `prompts/pos_generate/dag_validation.md`

- **加载位置**：`DAGGenerator.__init__()` → `self.val_template = load_prompt(prompts_dir, "pos_generate", "dag_validation.md")`
- **使用位置**：`DAGGenerator._validate_dags()` → `format_prompt_with_fewshot(self.val_template, fewshot, question=..., dag=...)`
- **模板占位符**：
  - Fewshot 占位符：`{f_question}`、`{f_dag}`、`{f_reasoning}`
  - 任务占位符：`{question}`、`{dag}`
- **模板结构**：Role（角色声明）+ Instructions（指令）+ Few-Shot Example（动态注入）+ Your Task（任务）
- **调用模型**：`validator_model_name`（默认 Qwen3-1.7B），temperature=0.1

### Fewshot 依赖

#### `prompts/pos_generate/fewshot/`

- **加载位置**：`DAGGenerator.run()` → `load_fewshot(prompts_dir, "pos_generate", dataset_name)`
- **可用 fewshot 文件**：

  | 文件名 | 适用数据集 |
  |--------|-----------|
  | `default.json` | 默认兜底（商店价格计算示例） |
  | `GSM8K.json` | GSM8K 数学推理 |
  | `MATH.json` | MATH 数学推理 |
  | `ARC.json` | ARC 科学推理 |
  | `CSQA.json` | CommonsenseQA 常识推理 |
  | `SQA.json` | StrategyQA 策略推理 |
  | `ANLI.json` | ANLI 自然语言推理 |
  | `Date.json` | 日期推理 |

- **Fewshot JSON 格式**：

  ```json
  [
    {
      "f_question": "示例问题",
      "f_forward_reasoning": "示例前向推理",
      "f_dag": "示例因果图",
      "f_reasoning": "示例推理过程"
    }
  ]
  ```

---

## 阶段二：sft_build（SFT 数据构建）

### 依赖的 Prompt 模板

#### 1. `prompts/sft_build/instruct_dag.md`

- **加载位置**：`SFTBuilder.__init__()` → `self.instruct_dag = load_prompt(prompts_dir, "sft_build", "instruct_dag.md").strip()`
- **用途**：DAG 生成任务的 instruction 字段
- **输出位置**：`sft_dag.json` 中的 `instruction` 字段

#### 2. `prompts/sft_build/instruct_reasoning.md`

- **加载位置**：`SFTBuilder.__init__()` → `self.instruct_reasoning = load_prompt(prompts_dir, "sft_build", "instruct_reasoning.md").strip()`
- **用途**：因果推理任务的 instruction 字段
- **输出位置**：`sft_reasoning.json` 中的 `instruction` 字段

### Fewshot 依赖

无。此阶段不调用大模型，仅做数据格式转换。

---

## 阶段三：neg_generate（负样本生成）

### 依赖的 Prompt 模板

#### `prompts/neg_generate/negative_generation.md`

- **加载位置**：`NegGenerator.__init__()` → `self.template = load_prompt(prompts_dir, "neg_generate", "negative_generation.md")`
- **使用位置**：`NegGenerator.run()` → `format_prompt_with_fewshot(self.template, fewshot, question=...)`
- **模板占位符**：
  - Fewshot 占位符：`{f_question}`、`{f_dag}`、`{f_reasoning}`
  - 任务占位符：`{question}`
- **模板结构**：Role（角色声明）+ Instructions（指令）+ Few-Shot Example（动态注入）+ Your Task（任务）
- **调用模型**：`neg_generator_model_name`（默认 Qwen3.5-4B），temperature=0.8，支持 LoRA

### Fewshot 依赖

#### `prompts/neg_generate/fewshot/`

- **加载位置**：`NegGenerator.run()` → `load_fewshot(prompts_dir, "neg_generate", dataset_name)`
- **可用 fewshot 文件**：

  | 文件名 | 适用数据集 |
  |--------|-----------|
  | `GSM8K.json` | GSM8K 数学推理 |
  | `MATH.json` | MATH 数学推理 |
  | `ARC.json` | ARC 科学推理 |
  | `CSQA.json` | CommonsenseQA 常识推理 |
  | `SQA.json` | StrategyQA 策略推理 |
  | `ANLI.json` | ANLI 自然语言推理 |
  | `Date.json` | 日期推理 |

- **Fewshot JSON 格式**：同 pos_generate

---

## 阶段四：dpo_build（DPO 数据构建）

### 依赖的 Prompt 模板

#### `prompts/dpo_build/instruct.md`

- **加载位置**：`DPOBuilder.__init__()` → `self.instruct = load_prompt(prompts_dir, "dpo_build", "instruct.md").strip()`
- **用途**：DPO 训练数据的 prompt 字段中的 Instruct 部分
- **输出位置**：`dpo_final.json` 中每条样本的 `prompt` 字段

### Fewshot 依赖

无。此阶段不调用大模型，仅做数据格式转换与清洗。

---

## 目录结构

```
prompts/
├── pos_generate/
│   ├── dag_generation.md          # DAG 生成提示词模板
│   ├── dag_validation.md          # DAG 验证提示词模板
│   └── fewshot/
│       ├── default.json           # 默认 fewshot（商店价格计算示例）
│       ├── GSM8K.json
│       ├── MATH.json
│       ├── ARC.json
│       ├── CSQA.json
│       ├── SQA.json
│       ├── ANLI.json
│       └── Date.json
├── sft_build/
│   ├── instruct_dag.md            # DAG 生成任务指令
│   └── instruct_reasoning.md      # 因果推理任务指令
├── neg_generate/
│   ├── negative_generation.md     # 负样本生成提示词模板
│   └── fewshot/
│       ├── GSM8K.json
│       ├── MATH.json
│       ├── ARC.json
│       ├── CSQA.json
│       ├── SQA.json
│       ├── ANLI.json
│       └── Date.json
└── dpo_build/
    └── instruct.md                # DPO 训练数据指令
```

## 依赖关系图

```
src/prompt_loader.py
  ├── load_prompt()       ──► prompts/<stage>/<filename>
  ├── load_fewshot()      ──► prompts/<stage>/fewshot/<dataset>.json
  └── format_prompt_with_fewshot() ──► 合并 fewshot + 任务参数 → 完整 prompt

prompts/
├── pos_generate/
│   ├── dag_generation.md ─────► DAGGenerator (生成子阶段)
│   ├── dag_validation.md ─────► DAGGenerator (验证子阶段)
│   └── fewshot/*.json ────────► DAGGenerator (动态注入)
├── sft_build/
│   ├── instruct_dag.md ───────► SFTBuilder (DAG 任务 instruction)
│   └── instruct_reasoning.md ─► SFTBuilder (推理任务 instruction)
├── neg_generate/
│   ├── negative_generation.md ► NegGenerator
│   └── fewshot/*.json ────────► NegGenerator (动态注入)
└── dpo_build/
    └── instruct.md ───────────► DPOBuilder (prompt 中的 Instruct)
```
