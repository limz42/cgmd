#!/usr/bin/env python3
"""CGMD 论文对齐自检：验证论文式 (7)(8)(11)(12)(13) 与三任务/融合实现。

无 GPU、无模型也能跑，用于改动后快速回归。

    cd train && ../.venv/bin/python scripts/verify_cgmd_paper_alignment.py
    # 或在仓库根目录：
    .venv/bin/python train/scripts/verify_cgmd_paper_alignment.py
"""
from __future__ import annotations

import json
import os
import re
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

# 四个子项目都用 `src` 作为包名，必须按包根隔离导入：每次只把目标子项目
# 放进 sys.path[0]，并清掉已缓存的 `src*` 模块，避免 A 的 src 命中 B。
_SRC_ROOTS = ("train", "eval", "data-generate", "data-generate/fusion")


def use_pkg(root: str) -> None:
    """把 `root` 作为 `src` 包根，清除其他子项目的 src 缓存。"""
    for name in [m for m in list(sys.modules) if m == "src" or m.startswith("src.")]:
        del sys.modules[name]
    for r in _SRC_ROOTS:
        p = str(REPO / r)
        while p in sys.path:
            sys.path.remove(p)
    sys.path.insert(0, str(REPO / root))


import torch
import yaml

FAILS: list[str] = []
PASSES: list[str] = []



def _stub_vllm_if_unavailable() -> None:
    """dag_generator 经 model_manager 依赖 vllm；本机 vllm/transformers 版本
    不匹配时用最小 stub 顶上，使结构校验逻辑仍可被测试（只影响本脚本）。"""
    try:
        from vllm import LLM  # noqa: F401
        from vllm.lora.request import LoRARequest  # noqa: F401
        return
    except Exception:
        pass
    import types
    for _m in [m for m in list(sys.modules) if m == "vllm" or m.startswith("vllm.")]:
        del sys.modules[_m]
    vllm = types.ModuleType("vllm")
    vllm.LLM = object
    vllm.SamplingParams = object
    lora = types.ModuleType("vllm.lora")
    lora_request = types.ModuleType("vllm.lora.request")
    lora_request.LoRARequest = object
    sys.modules["vllm"] = vllm
    sys.modules["vllm.lora"] = lora
    sys.modules["vllm.lora.request"] = lora_request


def check(name: str, cond: bool, detail: str = "") -> None:
    (PASSES if cond else FAILS).append(f"{name}{(': ' + detail) if detail else ''}")
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}{(' — ' + detail) if detail else ''}")


# --------------------------------------------------------------- 1. 配置与权重
def test_task_weights() -> None:
    print("\n[1] 任务损失权重 λ（论文式 (8)：Σ λ_τ = 1，0.35/0.35/0.30）")
    base = yaml.safe_load(open(REPO / "configs/train/base.yaml"))
    tasks = sorted(base["tasks"], key=lambda t: t.get("task_type", 0))
    enabled = [t for t in tasks if t.get("enabled", True)]
    weights = [t.get("weight", 0.0) for t in enabled]
    check("启用 3 个任务（dag/reasoning/combined）", len(enabled) == 3,
          f"{[t['name'] for t in enabled]}")
    check("λ = 0.35 / 0.35 / 0.30", weights == [0.35, 0.35, 0.30], str(weights))
    check("Σ λ = 1", abs(sum(weights) - 1.0) < 1e-9, f"{sum(weights)}")
    check("train_mode = multi_loss（论文 task 2 输入为 (q, G)）",
          base.get("train_mode") == "multi_loss", str(base.get("train_mode")))

    reasoning = next(t for t in enabled if t["name"] == "reasoning")
    user_tpl = reasoning["user_template"]["multi_loss"]
    user_fields = reasoning["user_fields"]["multi_loss"]
    check("reasoning 任务的 user 模板包含图字段", "dag" in user_fields, str(user_fields))
    tpl_text = (REPO / "train" / user_tpl).read_text(encoding="utf-8")
    check("reasoning 模板含 {dag} 占位符", "{dag}" in tpl_text,
          str(REPO / "train" / user_tpl))


# ------------------------------------------------- 2. 逐样本任务加权损失（式 8）
def _make_trainer(weights):
    use_pkg("train")
    from src.trainer import MultiLossTrainer

    t = object.__new__(MultiLossTrainer)
    t.task_weights = list(weights)
    t.ref_model = None
    t.kl_weight = 0.0
    t._kl_log_counter = 0
    t._task_loss_accumulator = {i: 0.0 for i in range(len(weights))}
    t._task_count_accumulator = {i: 0 for i in range(len(weights))}
    return t


class _DummyModel:
    """logits 由固定映射给出，使 CE 可控。"""

    def __init__(self, logits):
        self._logits = logits

    def __call__(self, **kwargs):
        return type("Out", (), {"logits": self._logits, "loss": torch.tensor(0.0)})()


def test_mixed_task_batch_loss() -> None:
    print("\n[2] batch 内混合任务时按任务分别归一化再加权（论文式 (8)）")
    use_pkg("train")
    from src.trainer import MultiLossTrainer  # noqa: F401

    # 2 条样本：样本0 任务0，样本1 任务1；每样本 3 个有效目标 token
    torch.manual_seed(0)
    vocab, seq = 7, 5
    logits = torch.randn(2, seq, vocab)
    labels = torch.full((2, seq), -100, dtype=torch.long)
    labels[0, 2:] = torch.tensor([1, 2, 3])
    labels[1, 2:] = torch.tensor([4, 5, 6])
    lw = (labels != -100).float()
    inputs = {
        "labels": labels,
        "label_weights": lw,
        "task_type": torch.tensor([0, 1]),
    }
    model = _DummyModel(logits)
    trainer = _make_trainer([0.35, 0.35, 0.30])

    loss = trainer.compute_loss(model, dict(inputs))

    # 参考实现：按样本求 CE 平均，再用各自 λ 加权求和
    ce = torch.nn.functional.cross_entropy(
        logits[:, :-1, :].reshape(-1, vocab),
        labels[:, 1:].reshape(-1).clamp(min=0),
        reduction="none",
    ).view(2, seq - 1)
    lw_s = lw[:, 1:]
    ref = 0.35 * (ce[0] * lw_s[0]).sum() / lw_s[0].sum() + \
          0.35 * (ce[1] * lw_s[1]).sum() / lw_s[1].sum()
    check("混合任务 batch 的损失 == Σ λ_t L_t", torch.allclose(loss, ref, atol=1e-6),
          f"{loss.item():.6f} vs {ref.item():.6f}")

    # 旧实现取 batch 首样本的任务权重（λ_0）——确认新实现不再如此
    wrong = 0.35 * ((ce * lw_s).sum() / lw_s.sum())
    check("不再退化为「用首样本权重加权整批」", not torch.allclose(loss, wrong, atol=1e-6),
          f"旧值 {wrong.item():.6f}")

    # 带权重的 token 归一化：Σ w_i 作分母（式 (11)）
    lw2 = lw.clone()
    lw2[0, 3] = 2.5
    inputs2 = {"labels": labels, "label_weights": lw2, "task_type": torch.tensor([0, 1])}
    loss2 = trainer.compute_loss(model, inputs2)
    lw2_s = lw2[:, 1:]
    ref2 = 0.35 * (ce[0] * lw2_s[0]).sum() / lw2_s[0].sum() + \
           0.35 * (ce[1] * lw2_s[1]).sum() / lw2_s[1].sum()
    check("加权 CE 以 Σw 归一（式 (11)）", torch.allclose(loss2, ref2, atol=1e-6),
          f"{loss2.item():.6f} vs {ref2.item():.6f}")

    # 梯度可回传
    logits3 = logits.clone().requires_grad_(True)
    loss3 = trainer.compute_loss(_DummyModel(logits3),
                                 {"labels": labels, "label_weights": lw,
                                  "task_type": torch.tensor([0, 1])})
    loss3.backward()
    check("损失对 logits 可回传梯度", logits3.grad is not None and
          torch.isfinite(logits3.grad).all(), "" if logits3.grad is None else "finite")


# ---------------------------------------------- 3. DMASW 稀疏加权（式 12)(13）
def test_dmasw_spans() -> None:
    print("\n[3] DMASW 稀疏加权：最早优先 + 25% 预算（论文式 (12)(13)）")
    use_pkg("train")
    from src.data_utils import _find_structure_spans, select_missing

    assistant = "\n".join([
        "# DAG",
        "[Causes]: a [Effect]: b",
        "[Causes]: b, c [Effect]: d",
        "[Causes]: d [Effect]: e",
        "[Causes]: e, f [Effect]: g",
        "# Reasoning",
        "Step 1: ...",
        "Final Answer: 42",
    ])
    high, mid = _find_structure_spans(assistant)
    check("因果对 span 数量 == [Causes] 行数", len(high) == 4, f"{len(high)}")
    check("识别出节标题/Step/Final Answer 中权 span", len(mid) >= 3, f"{len(mid)}")

    kept = select_missing(high, [0, 1, 2, 3], len(assistant), cap=0.25)
    total = sum(e - s for s, e in kept)
    check("boosted 字符占比 ≤ cap(0.25)", total <= 0.25 * len(assistant) or len(kept) == 1,
          f"{total}/{len(assistant)} = {total / len(assistant):.3f}")

    # 最早优先：被保留的一定是 missing 下标排序后的前缀
    kept_idx = [i for i in sorted([0, 1, 2, 3]) if high[i] in kept]
    check("按因果对原始顺序从早到晚选择",
          kept_idx == list(range(len(kept_idx))), str(kept_idx))

    # 只选 later 的下标时，应跳过更早的未选条目
    kept2 = select_missing(high, [3], len(assistant), cap=0.25)
    check("只加权指定 missing 对", kept2 == [high[3]], f"{len(kept2)}")


# ------------------------------------------- 4. 融合：R_fused 以 G_fused 为条件
def test_fusion_prompt() -> None:
    print("\n[4] 融合：R_fused 以 G_fused 为条件（论文式 (5)）")
    fusion_dir = REPO / "data-generate" / "fusion"
    tpl = fusion_dir / "templates" / "fusion_reasoning_conditioned.md"
    check("graph-guided 融合模板存在", tpl.exists(), str(tpl))
    text = tpl.read_text(encoding="utf-8")
    check("模板含 {fused_dag} 占位符", "{fused_dag}" in text)

    use_pkg("data-generate/fusion")
    try:
        from src.prompt_builder import FusionPromptBuilder
    except Exception as e:  # pragma: no cover
        check("可导入 FusionPromptBuilder", False, str(e))
        return
    pb = FusionPromptBuilder(str(fusion_dir / "templates"))
    sample = {"question": "Q?", "positive": [
        {"dag": "[Causes]: a [Effect]: b", "dag_reasoning": "r1"},
        {"dag": "[Causes]: a [Effect]: c", "dag_reasoning": "r2"},
    ]}
    plain = pb.build_reasoning_prompt(sample, [], 0)
    cond = pb.build_reasoning_prompt(sample, [], 0, fused_dag="[Causes]: a [Effect]: b")
    check("给定 fused_dag 时切换到 graph-guided 模板", cond != plain and
          "[Causes]: a [Effect]: b" in cond)
    check("未给 fused_dag 时保持向后兼容", "{fused_dag}" not in plain and "Q?" in plain)


# ------------------------------------------------ 5. SFT 三任务来自 D_fuse（式 6)
def test_sft_builder_fused() -> None:
    print("\n[5] SFT 三任务从融合样本 (q, G_fused, R_fused) 派生（论文式 (6)(7)）")
    dg = REPO / "data-generate"
    use_pkg("data-generate")
    try:
        from src.sft_builder import SFTBuilder
    except Exception as e:  # pragma: no cover
        check("可导入 SFTBuilder", False, str(e))
        return

    class _Cfg:
        class processing:
            validate_positive_dags = True

        class paths:
            prompts_dir = str(dg / "prompts")
            preview_dir = tempfile.mkdtemp()

    builder = SFTBuilder(_Cfg)
    fused_dag = "[Causes]: a [Effect]: b"
    item = {
        "question": "Q?",
        "gold_answer": "1",
        "fused_dag": fused_dag,
        "fused_dag_reasoning": "Step 1: ...\nFinal Answer: 1",
        "positive": [{"model": "m1", "dag": "[Causes]: x [Effect]: y",
                      "dag_reasoning": "other"}],
    }
    samples = builder.build_samples(item)
    check("一条 D_fuse 产出 3 个任务样本", len(samples) == 3, f"{len(samples)}")
    if len(samples) == 3:
        by_task = {s["task_type"]: s for s in samples}
        check("task dag: q -> G_fused", by_task["dag"]["output"] == fused_dag)
        check("task reasoning: input 含 (q, G_fused)",
              "Q?" in by_task["reasoning"]["input"] and fused_dag in by_task["reasoning"]["input"])
        check("task reasoning: 目标为 R_fused",
              by_task["reasoning"]["output"].startswith("Step 1"))
        check("task joint: 目标为 G_fused ∥ R_fused",
              fused_dag in by_task["dag_reasoning"]["output"] and
              "Step 1" in by_task["dag_reasoning"]["output"])
        check("三个任务都标记来源为 fused",
              all(s["source"] == "fused" for s in samples))

    # 无融合字段时回退到候选；非法 DAG 被过滤
    fallback = builder.build_samples({"question": "Q?", "positive": [
        {"dag": "[Causes]: a [Effect]: b", "dag_reasoning": "r"}]})
    check("无 fused 字段时回退 positive 候选", len(fallback) == 3 and
          fallback[0]["source"] == "positive")
    cyclic = builder.build_samples({"question": "Q?",
                                    "fused_dag": "[Causes]: a [Effect]: b\n[Causes]: b [Effect]: a",
                                    "fused_dag_reasoning": "r"})
    check("有环的 DAG 不作为 SFT 目标", cyclic == [], f"{len(cyclic)}")


# ----------------------------------------- 6. 答案可执行性匹配（式 3）
def test_answer_match() -> None:
    print("\n[6] 可执行性验证的答案匹配（论文式 (3)：数值容差 / 离散归一化）")
    use_pkg("data-generate")
    from src.utils import check_answer_match

    cases = [
        ("18", "18.0", True, "整数与浮点相等"),
        ("18.004", "18.0", True, "数值容差 < 0.01"),
        ("18.02", "18.0", False, "超出容差"),
        ("$255", "255", True, "货币符号"),
        ("60 miles", "60", True, "带单位"),
        ("1,250", "1250", True, "千分位"),
        ("Yes.", "yes", True, "离散答案大小写/标点"),
        ("no", "No", True, "yes/no 归一化"),
        ("C", "C", True, "选项字母"),
        ("C", "D", False, "选项字母不同"),
    ]
    for pred, gold, want, label in cases:
        got = check_answer_match(pred, gold)
        check(label, got == want, f"match({pred!r},{gold!r})={got}")


# ----------------------------------------- 7. DAG 结构指标
def test_dag_metrics() -> None:
    print("\n[7] DAG 结构指标（解析率 / 无环率 / 边级 P/R/F1 / 节点覆盖率）")
    use_pkg("eval")
    from src.metrics.dag_metrics import aggregate, parse_dag_text

    resp = ("# DAG\n[Causes]: cost of 5 phones [Effect]: total cost\n"
            "[Causes]: total cost, interest rate [Effect]: monthly payment\n"
            "# Reasoning\nStep 1: ...\nFinal Answer: 255")
    gold = ("[Causes]: cost_of_5_phones [Effect]: total_cost\n"
            "[Causes]: total_cost [Effect]: monthly_payment")
    m = aggregate([{"response": resp}], [gold])["metrics"]
    check("dag_parse_rate = 1", m["dag_parse_rate"] == 1.0, str(m["dag_parse_rate"]))
    check("dag_acyclic_rate = 1", m["dag_acyclic_rate"] == 1.0, str(m["dag_acyclic_rate"]))
    check("节点名归一化后能匹配 gold 边（edge_recall > 0）",
          m["dag_edge_recall"] > 0, f"{m['dag_edge_recall']:.3f}")
    check("边级 F1 在 [0,1]", 0.0 <= m["dag_edge_f1"] <= 1.0, f"{m['dag_edge_f1']:.3f}")
    check("节点覆盖率在 [0,1]", 0.0 <= m["dag_node_coverage"] <= 1.0,
          f"{m['dag_node_coverage']:.3f}")

    cyclic = aggregate([{"response": "# DAG\n[Causes]: a [Effect]: b\n[Causes]: b [Effect]: a"}])["metrics"]
    check("有环图 dag_acyclic_rate = 0", cyclic["dag_acyclic_rate"] == 0.0)
    check("解析出的图确实有环",
          not __import__("networkx").is_directed_acyclic_graph(
              parse_dag_text("[Causes]: a [Effect]: b\n[Causes]: b [Effect]: a")))


# ----------------------------------------- 8. 评测算子（MATH / ARC / SQA）
def test_evaluators() -> None:
    print("\n[8] 评测算子：MATH LaTeX / ARC 序号 gold / SQA 大小写")
    use_pkg("eval")
    from src.evaluators.arc import ARCEvaluator
    from src.evaluators.math import MATHEvaluator
    from src.evaluators.sqa import SQAEvaluator

    m = MATHEvaluator.__new__(MATHEvaluator)
    check(r"MATH: \boxed{\frac{1}{2}} 与 \frac{1}{2} 等价",
          m.evaluate_answer(r"\frac{1}{2}", r"\boxed{\frac{1}{2}}"))
    check(r"MATH: \sqrt{2} 不被括号剥离破坏",
          m.evaluate_answer(r"\sqrt{2}", r"\boxed{\sqrt{2}}"))
    check(r"MATH: \tfrac 支持", m.evaluate_answer("0.5", r"\tfrac{1}{2}"))

    a = ARCEvaluator.__new__(ARCEvaluator)
    check("ARC: 数字 gold(3) 与字母预测(C) 等价", a.evaluate_answer("C", "3"))
    check("ARC: 字母 gold(B) 与数字预测(2) 等价", a.evaluate_answer("2", "B"))
    check("ARC: 不同选项仍判错", not a.evaluate_answer("A", "3"))

    s = SQAEvaluator.__new__(SQAEvaluator)
    check("SQA: yes/no 大小写不敏感", s.evaluate_answer("Yes", "yes") and
          s.evaluate_answer("no", "NO"))




# ------------------------------ 9. pos_generate：非法 DAG 过滤 + 可执行性验证
def test_pos_generate_filtering() -> None:
    print("\n[9] pos_generate：非法候选过滤 + 可执行性验证（论文式 (1)(2)(3)）")
    use_pkg("data-generate")
    import tempfile as _tf
    _stub_vllm_if_unavailable()
    from src.config import PipelineConfig
    from src.dag_generator import DAGGenerator

    dg_root = REPO / "data-generate"

    class _StubModelMgr:
        """按 prompt 里的 DAG 返回固定答案，用于驱动可执行性判定。"""

        def __init__(self):
            self.calls = []

        def load_model(self, *a, **k):
            pass

        def unload_model(self, *a, **k):
            pass

        def format_chat_prompt(self, content):
            return content

        def count_tokens(self, text):
            return max(1, len(text) // 4)

        def check_prompt_length(self, prompt, max_tokens):
            return False, self.count_tokens(prompt), 4096

        def generate_batch(self, prompts, temperature=None, max_tokens=None, **kw):
            self.calls.append({"temperature": temperature, "n": len(prompts)})
            outs = []
            for p in prompts:
                # DAG 里出现 good_effect 时,答案正确（18）；否则给错答案
                outs.append("Step 1: compute\nFinal Answer: " +
                            ("18" if "good_effect" in p else "99"))
            return outs

    class _StubState:
        def load_state(self, *a, **k):
            return None

        def save_state(self, *a, **k):
            pass

        def clear_state(self, *a, **k):
            pass

    cfg = PipelineConfig()
    cfg.paths.prompts_dir = str(dg_root / "prompts")
    cfg.processing.batch_size = 8
    cfg.processing.fewshot_num = 0
    cfg.processing.validate_positive_dags = True
    cfg.model.generation_temperature = 0.3
    cfg.model.validation_temperature = 0.1

    gen = DAGGenerator(cfg, _StubModelMgr(), _StubState())
    samples = [
        # 合法且可执行
        {"question": "q1", "forward_reasoning": "f1", "gold_answer": "18",
         "model": "m", "dag": "[Causes]: a [Effect]: good_effect"},
        # 有环 -> 非法，直接 unmatched
        {"question": "q2", "forward_reasoning": "f2", "gold_answer": "18",
         "model": "m", "dag": "[Causes]: a [Effect]: b\n[Causes]: b [Effect]: a"},
        # 合法但答案对不上 -> unmatched
        {"question": "q3", "forward_reasoning": "f3", "gold_answer": "18",
         "model": "m", "dag": "[Causes]: a [Effect]: bad_effect"},
        # 空 DAG -> 非法
        {"question": "q4", "forward_reasoning": "f4", "gold_answer": "18",
         "model": "m", "dag": ""},
    ]
    out_dir = _tf.mkdtemp()
    matched, unmatched = gen._validate_dags(
        samples, iteration=1, fewshot_data=[], start_batch=0,
        batches_dir=out_dir, all_positive=[], all_negative=[], current_samples=samples)

    check("合法且可执行 → positive", [s["question"] for s in matched] == ["q1"],
          str([s["question"] for s in matched]))
    check("有环 DAG 被拒（不进验证）",
          any(s["question"] == "q2" and s.get("invalid_dag") for s in unmatched))
    check("空 DAG 被拒（不进验证）",
          any(s["question"] == "q4" and s.get("invalid_dag") for s in unmatched))
    check("合法但答案不匹配 → unmatched",
          any(s["question"] == "q3" and not s.get("is_match") for s in unmatched))
    check("验证阶段使用论文的 temperature=0.1",
          all(c["temperature"] == 0.1 for c in gen.model_mgr.calls),
          str([c["temperature"] for c in gen.model_mgr.calls]))
    check("只有合法候选被送去验证（2 条）",
          sum(c["n"] for c in gen.model_mgr.calls) == 2,
          str([c["n"] for c in gen.model_mgr.calls]))


# --------------------------- 10. 融合端到端：G_fused -> R_fused 且带质量标记
def test_fusion_end_to_end() -> None:
    print("\n[10] 融合端到端：先 G_fused 再以其为条件生成 R_fused（论文式 (5)(6)）")
    use_pkg("data-generate")
    _stub_vllm_if_unavailable()
    import tempfile as _tf
    from fusion.src.config import FusionConfig
    from fusion.src.fusion_engine import FusionEngine

    fusion_root = REPO / "data-generate" / "fusion"

    class _StubMgr:
        def load_model(self, *a, **k):
            pass

        def unload_model(self, *a, **k):
            pass

        def format_chat_prompt(self, c):
            return c

        def count_tokens(self, t):
            return max(1, len(t) // 4)

        def generate_batch(self, prompts, temperature=None, max_tokens=None, top_p=None):
            outs = []
            for p in prompts:
                if "Integrated Causal Graph" in p:
                    # R_fused 的 prompt 必须携带 G_fused
                    assert "[Causes]: a [Effect]: b" in p
                    outs.append("Step 1: use a->b\nFinal Answer: 42")
                else:
                    outs.append("[Causes]: a [Effect]: b")
            return outs

    base = _tf.mkdtemp()
    cfg = FusionConfig()
    cfg.paths.templates_dir = str(fusion_root / "templates")
    cfg.paths.fewshot_dir = str(fusion_root / "data" / "fewshot")
    cfg.paths.debug_dir = base + "/debug"
    cfg.paths.state_dir = base + "/state"
    cfg.paths.output_dir = base
    cfg.ensure_directories()

    engine = FusionEngine(cfg)
    engine.model_mgr = _StubMgr()
    sample = {
        "question": "Q?", "gold_answer": "42",
        "positive": [
            {"model": "m1", "dag": "[Causes]: a [Effect]: b", "dag_reasoning": "r1"},
            {"model": "m2", "dag": "[Causes]: a, c [Effect]: b", "dag_reasoning": "r2"},
        ],
    }
    out = engine.fuse_batch([sample], [], 0)[0]

    check("产出 fused_dag", bool(out.get("fused_dag")))
    check("R_fused 是在 G_fused 条件下生成的", out.get("fused_dag_reasoning", "").startswith("Step 1"))
    check("从 R_fused 抽出答案", out.get("fused_dag_answer") == "42")
    check("记录融合图无环", out.get("fused_dag_valid") is True)
    check("记录融合答案可执行（match(a,a*)）", out.get("fused_dag_answer_match") is True)


# ------------------ 11. 三任务格式化：fused 优先 + 候选回退（论文式 (6)(7)）
def test_task_formatting() -> None:
    print("\n[11] 三任务格式化：fused 优先、候选回退、任务 2 输入 (q, G)")
    use_pkg("train")
    from src.config import load_config_from_registry
    from src.data_utils import format_task_sample, resolve_tasks

    # 训练侧模板按 cwd 相对路径加载（train/prompts/...），这里临时切到 train/
    _prev_cwd = os.getcwd()
    os.chdir(REPO / "train")
    try:
        cfg = load_config_from_registry(
            "gemma-7b-it", "GSM8K",
            str(REPO / "configs/train/registry.yaml"),
            str(REPO / "configs/train/base.yaml"),
        )
        tasks = resolve_tasks(cfg)
    finally:
        os.chdir(_prev_cwd)
    by_name = {t["name"]: t for t in tasks}
    check("三任务均被解析", set(by_name) == {"dag", "reasoning", "combined"}, str(sorted(by_name)))
    check("任务权重与 λ 一致", [t["weight"] for t in tasks] == [0.35, 0.35, 0.30],
          str([t["weight"] for t in tasks]))

    fused = {
        "question": "Q: 3+4?", "gold_answer": "7",
        "fused_dag": "[Causes]: 3, 4 [Effect]: 7",
        "fused_dag_reasoning": "Step 1: add\nFinal Answer: 7",
    }
    user = {n: format_task_sample(fused, t)["conversations"][0]["content"]
            for n, t in by_name.items()}
    assist = {n: format_task_sample(fused, t)["conversations"][1]["content"]
              for n, t in by_name.items()}
    check("task dag: 输入只有题目", "Q: 3+4?" in user["dag"] and "[Causes]" not in user["dag"])
    check("task dag: 目标是 G_fused",
          "[Causes]: 3, 4 [Effect]: 7" in assist["dag"] and
          "Step 1" not in assist["dag"])
    check("task reasoning: 输入含 (q, G_fused)",
          "Q: 3+4?" in user["reasoning"] and "[Causes]: 3, 4 [Effect]: 7" in user["reasoning"])
    check("task reasoning: 目标是 R_fused",
          "Step 1" in assist["reasoning"] and "[Causes]" not in assist["reasoning"])
    check("task joint: 输入只有题目", "[Causes]" not in user["combined"])
    check("task joint: 目标是 G_fused ∥ R_fused",
          "[Causes]: 3, 4 [Effect]: 7" in assist["combined"] and
          "Step 1" in assist["combined"])

    # 未跑 fusion 时回退到候选，而不是抛 KeyError
    cand = {"question": "Q?", "gold_answer": "1",
            "positive": {"dag": "[Causes]: a [Effect]: b", "dag_reasoning": "r"}}
    try:
        fmt = format_task_sample(cand, by_name["reasoning"])
        check("无 fused_* 字段时回退到候选 dag", "[Causes]: a [Effect]: b" in
              fmt["conversations"][0]["content"])
    except Exception as e:
        check("无 fused_* 字段时回退到候选 dag", False, str(e))


# ---------------- 12. 训练加速改动不改变数学：快路径 == 分块 CE == HF fused
def test_loss_equivalence() -> None:
    print("\n[12] 损失等价性：快路径 / 分块 CE / HF fused loss 数值一致")
    use_pkg("train")
    import torch
    import torch.nn.functional as F
    from src.trainer import MultiLossTrainer

    torch.manual_seed(0)
    B, L, V = 2, 64, 5000
    logits = torch.randn(B, L, V)
    labels = torch.full((B, L), -100, dtype=torch.long)
    labels[:, 10:] = torch.randint(0, V, (B, L - 10))
    hf = F.cross_entropy(logits[:, :-1].reshape(-1, V), labels[:, 1:].reshape(-1),
                         reduction="mean", ignore_index=-100)
    w = (labels[:, 1:] != -100).float()
    for chunk in (64, 1024, 8192):
        ce = MultiLossTrainer._chunked_ce(logits, labels, chunk=chunk)
        loss = (ce * w).sum() / w.sum()
        check(f"分块 CE(chunk={chunk}) == HF fused loss",
              torch.allclose(loss, hf, atol=1e-6),
              f"{loss.item():.8f} vs {hf.item():.8f}")


def main() -> int:
    print("=" * 78)
    print("CGMD 论文对齐自检")
    print("=" * 78)
    for fn in (test_task_weights, test_mixed_task_batch_loss, test_dmasw_spans,
               test_fusion_prompt, test_sft_builder_fused, test_answer_match,
               test_dag_metrics, test_evaluators, test_pos_generate_filtering,
               test_fusion_end_to_end, test_task_formatting, test_loss_equivalence):
        try:
            fn()
        except Exception as e:  # pragma: no cover
            import traceback
            traceback.print_exc()
            FAILS.append(f"{fn.__name__} 抛异常: {e}")

    print("\n" + "=" * 78)
    print(f"结果: {len(PASSES)} passed, {len(FAILS)} failed")
    if FAILS:
        print("\n失败项:")
        for f in FAILS:
            print("  -", f)
        return 1
    print("全部通过 ✅")
    return 0


if __name__ == "__main__":
    sys.exit(main())
