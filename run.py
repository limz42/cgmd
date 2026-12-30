#!/usr/bin/env python3
"""
Unified pipeline launcher for ddst-dag-distill.

Orchestrates the three subprojects (data-generate -> train -> eval) as a single
pipeline driven by configs/pipeline.yaml. Each subproject is invoked as a
subprocess with its own venv + cwd + config, so original logic is untouched.

Usage:
  python run.py                                   # full pipeline (pipeline.yaml stages)
  python run.py --stages data_generate            # one stage only
  python run.py --stages train eval               # subset, in canonical order
  python run.py --stages data_generate fusion train eval
                                                  # enable optional fusion
  python run.py --stages eval --lora-path DIR     # independent stage w/ explicit input
  python run.py --dataset GSM8K_smoke             # override dataset
  python run.py --model gemma-7b-it               # override train registry model
  python run.py --dry-run                         # print commands, don't execute
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).parent.resolve()
CANONICAL_ORDER = ["data_generate", "fusion", "refine", "train", "dmasw", "eval"]
DEFAULT_MODEL_ROOT = "/workspace/models"
PAPER_TITLE = "CGMD"


# --------------------------------------------------------------------- config
def load_pipeline(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override into base (override wins). Returns new dict."""
    out = deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = deepcopy(v)
    return out


def resolve(path_str: str) -> Path:
    """Resolve a pipeline path string against repo root."""
    p = Path(path_str)
    return p if p.is_absolute() else (REPO_ROOT / p).resolve()


def venv_python(rel: str) -> str:
    """Absolute path to a venv python WITHOUT resolving symlinks.

    NB: must NOT call .resolve() here — .venv-*/bin/python is a symlink to the
    uv-managed base interpreter. Resolving it would invoke the base python
    directly (no venv site-packages), so vllm/llamafactory would not import.
    Passing the literal venv path lets Python detect the venv via pyvenv.cfg.
    """
    p = Path(rel)
    return str(p if p.is_absolute() else (REPO_ROOT / rel))


# --------------------------------------------------------------------- staging
def stage_data_generate_input(cfg: dict, dataset_name: str, dry: bool = False) -> tuple[Path, Path]:
    """
    Copy the source data file into an isolated staging dir named <dataset>.json,
    and return (staging_dir, expected_output_file).
    data-generate globs *.json in its --input dir, so the staging dir must
    contain ONLY the target file (avoids processing unrelated datasets).
    """
    src = resolve(cfg["dataset"]["data_generate_source"])
    if not src.exists():
        raise FileNotFoundError(f"Data-generate source not found: {src}")
    staging = REPO_ROOT / "workspace" / "data_gen_input"
    out_file = resolve("data-generate/data/output") / dataset_name / "pos_generate" / "final_dataset.json"
    if dry:
        return staging, out_file
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)
    dest = staging / f"{dataset_name}.json"
    shutil.copy2(src, dest)
    return staging, out_file


def stage_fusion_input(dataset_name: str, source: Path, dry: bool = False) -> tuple[Path, Path]:
    """Stage a generated positive dataset for the optional fusion module.

    fusion/main.py names output as <input_basename>_fused.json, so the staged
    input is named <dataset>.json to produce a stable output path.
    """
    staging = REPO_ROOT / "workspace" / "fusion_input"
    dest = staging / f"{dataset_name}.json"
    expected_out = resolve("data-generate/fusion/data/output") / f"{dataset_name}_fused.json"

    if dry and not source.exists():
        return dest, expected_out
    if not source.exists():
        raise FileNotFoundError(f"Fusion input source not found: {source}")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, dest)
    return dest, expected_out


# --------------------------------------------------------------------- wiring
def _as_positive_dict(item: dict, transform: str) -> tuple[dict, str]:
    """Return the positive dict to be consumed by train plus source label."""
    if transform == "prefer_fused_positive" and item.get("fused_dag") and item.get("fused_dag_reasoning"):
        return {
            "model": "fusion",
            "dag": item.get("fused_dag", ""),
            "dag_reasoning": item.get("fused_dag_reasoning", ""),
            "dag_answer": item.get("fused_dag_answer"),
        }, "fused"

    pos = item.get("positive")
    if isinstance(pos, list):
        return (pos[0] if pos else {}), "first_positive"
    if isinstance(pos, dict):
        return pos, "existing_dict"
    return {}, "empty"


def wire_data_to_train(cfg: dict, dataset_name: str, generated_output: Path | None) -> Path:
    """Transform data-generate pos_generate output -> train input.

    Raw data-generate/fusion/refinement outputs may have `positive` as a LIST,
    a DICT, or fused fields. train's validate_sample requires `positive` as a
    DICT. Transform is configurable and idempotent.
    """
    src_tmpl = cfg["data_flow"]["data_generate_to_train"]["source"]
    tgt_tmpl = cfg["data_flow"]["data_generate_to_train"]["target"]
    transform = cfg["data_flow"]["data_generate_to_train"].get("transform", "flatten_positive")
    src = resolve(src_tmpl.format(dataset=dataset_name))
    tgt = resolve(tgt_tmpl.format(dataset=dataset_name))

    if generated_output is not None and generated_output.exists():
        src = generated_output
    if not src.exists():
        raise FileNotFoundError(
            f"data_generate -> train wiring failed: source missing.\n  {src}\n"
            f"Run --stages data_generate first, or provide --train-input.")

    with open(src, "r", encoding="utf-8") as f:
        data = json.load(f)

    if transform in {"flatten_positive", "prefer_fused_positive"}:
        counts: dict[str, int] = {}
        for item in data:
            positive, source_label = _as_positive_dict(item, transform)
            item["positive"] = positive
            counts[source_label] = counts.get(source_label, 0) + 1
        print(f"[wire] transform={transform}: {counts}")
    else:
        print(f"[wire] transform={transform} (no-op, passthrough copy)")

    tgt.parent.mkdir(parents=True, exist_ok=True)
    with open(tgt, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"[wire] data_generate -> train: {src}\n       -> {tgt} ({len(data)} items)")
    return tgt


def compute_lora_path(cfg: dict, train_model: str, dataset_name: str, variant: str = "train") -> Path:
    """Path to the LoRA adapter that eval should load.

    variant="train"  -> stage-1 multi-task adapter (data_flow.train_to_eval.lora_path)
    variant="dmasw"  -> stage-2 sparse-weighted adapter (…dmasw_lora_path)
    """
    df = cfg["data_flow"]["train_to_eval"]
    if variant == "dmasw" and df.get("dmasw_lora_path"):
        tmpl = df["dmasw_lora_path"]
    else:
        tmpl = df["lora_path"]
    # 训练阶段的 train_mode 决定 adapter 子目录名；stage 配置优先于 data_flow 默认值。
    train_mode = (cfg["stages"].get("train", {}).get("args", {}).get("train_mode")
                  or df.get("train_mode", "multi_task"))
    return resolve(tmpl.format(
        train_model=train_model, dataset=dataset_name, train_mode=train_mode
    ))


def model_root() -> Path:
    """Root directory holding HF model snapshots (env-overridable)."""
    return Path(os.environ.get("DDST_MODEL_ROOT", DEFAULT_MODEL_ROOT))


def _model_path(name_or_path: str) -> str:
    """Resolve a model name relative to DDST_MODEL_ROOT (absolute paths pass through)."""
    p = Path(name_or_path)
    return str(p) if p.is_absolute() else str(model_root() / name_or_path)


# --------------------------------------------------------------------- dmasw
# Paper §"Dependency-Missing-Aware Sparse Weighting" (Eq. 9-14) is a two-stage
# procedure: (1) train an initial student θ0, (2) sample the student graph Ĝ
# greedily, judge every fused causal-pair clause against Ĝ, then continue
# training from θ0 with only the missing clauses up-weighted (+ optional KL
# anchoring to θ0).  The `dmasw` stage chains exactly those three steps so the
# full CGMD objective is reachable from the unified launcher.
def dmasw_paths(cfg: dict, dataset_name: str, train_model: str) -> dict[str, Path]:
    d = cfg["stages"].get("dmasw", {})
    out = d.get("output", {})
    fmt = {"dataset": dataset_name, "model": train_model}

    def _p(key: str, default: str) -> Path:
        return resolve(out.get(key, default).format(**fmt))

    return {
        "stage1_adapter": compute_lora_path(cfg, train_model, dataset_name, variant="train"),
        "sampled": _p("sampled", "workspace/dmasw/{dataset}/{model}/sampled.json"),
        "missing": _p("missing", "workspace/dmasw/{dataset}/{model}/missing_pairs.json"),
        "adapter": _p("adapter", "train/adapters/{model}/{dataset}/dmasw/final"),
        "log_dir": _p("log_dir", "workspace/dmasw/{dataset}/{model}"),
    }


def dmasw_train_input(cfg: dict, dataset_name: str) -> Path:
    """Gold-DAG source for the judge (train input produced by data_generate wiring)."""
    return resolve(cfg["data_flow"]["data_generate_to_train"]["target"].format(dataset=dataset_name))


def build_dmasw_sample_cmd(
    cfg: dict, dataset_name: str, train_model: str, paths: dict[str, Path]
) -> tuple[list[str], str]:
    """Step 1 of stage 2: greedy-decode the student graph Ĝ from θ0 (Eq. 10)."""
    d = cfg["stages"]["dmasw"]
    s = d.get("sample", {})
    py = venv_python(d.get("venv", cfg["run"].get("venvs", {}).get("dmasw", ".venv-infer/bin/python")))
    model_name = cfg["stages"]["dmasw"].get("model_name") or cfg["model"]["eval"]["model_name"]
    cmd = [
        py, s.get("entry", "scripts/jlight_sample.py"),
        "--base", _model_path(model_name),
        "--adapter", str(paths["stage1_adapter"]),
        "--data", str(dmasw_train_input(cfg, dataset_name)),
        "--template", str(resolve(s.get("template", "eval/prompts/eval_lora_template.txt"))),
        "--output", str(paths["sampled"]),
        "--keep_all",
    ]
    if s.get("nqs") is not None:
        cmd += ["--nqs", str(s["nqs"])]
    if s.get("gpu_mem") is not None:
        cmd += ["--gpu_mem", str(s["gpu_mem"])]
    return cmd, str(resolve(d.get("cwd", ".")))


def build_dmasw_judge_cmd(
    cfg: dict, dataset_name: str, paths: dict[str, Path]
) -> tuple[list[str], str]:
    """Step 2 of stage 2: judge each fused causal-pair clause against Ĝ (Eq. 9-10)."""
    d = cfg["stages"]["dmasw"]
    j = d.get("judge", {})
    py = venv_python(d.get("venv", cfg["run"].get("venvs", {}).get("dmasw", ".venv-infer/bin/python")))
    judge_model = j.get("model", "Qwen/Qwen3.5-4B")
    cmd = [
        py, j.get("entry", "scripts/schemeK_judge.py"),
        "--judge", _model_path(judge_model),
        "--generated", str(paths["sampled"]),
        "--gold", str(dmasw_train_input(cfg, dataset_name)),
        "--output", str(paths["missing"]),
    ]
    if j.get("gpu_mem") is not None:
        cmd += ["--gpu_mem", str(j["gpu_mem"])]
    if j.get("max_model_len") is not None:
        cmd += ["--max_model_len", str(j["max_model_len"])]
    if j.get("limit"):
        cmd += ["--limit", str(j["limit"])]
    return cmd, str(resolve(d.get("cwd", ".")))


def build_dmasw_train_cmd(
    cfg: dict, dataset_name: str, train_model: str, paths: dict[str, Path], gpu: int | None
) -> tuple[list[str], str]:
    """Step 3 of stage 2: continue training from θ0 with sparse weights + KL (Eq. 11-14)."""
    d = cfg["stages"]["dmasw"]
    t = d.get("train", {})
    tr = cfg["stages"]["train"]
    py = venv_python(cfg["run"]["venvs"]["train"])
    args = t.get("args", {})
    cmd = [
        py, t.get("entry", tr.get("entry", "train.py")),
        "--base_config", str(resolve(t.get("base_config", tr.get("base_config", "configs/train/base.yaml")))),
        "--registry", str(resolve(t.get("registry", tr.get("registry", "configs/train/registry.yaml")))),
        "--model", train_model,
        "--dataset", dataset_name,
        "--missing_pairs", str(paths["missing"]),
        "--init_adapter", str(paths["stage1_adapter"]),
        "--output_dir", str(paths["adapter"]),
    ]
    if args.get("cap") is not None:
        cmd += ["--cap", str(args["cap"])]
    if args.get("num_epochs") is not None:
        cmd += ["--num_epochs", str(args["num_epochs"])]
    if args.get("train_samples") is not None:
        cmd += ["--train_samples", str(args["train_samples"])]
    if args.get("no_gpu_fallback", True):
        cmd += ["--no_gpu_fallback"]
    if gpu is not None:
        cmd += ["--gpu", str(gpu)]
    # Stage-2 沿用 Stage-1 的任务/权重选择（论文式 (8) 的同一个多任务目标）。
    stage1_args = tr.get("args", {})
    if stage1_args.get("train_mode"):
        cmd += ["--train_mode", str(stage1_args["train_mode"])]
    if stage1_args.get("tasks"):
        cmd += ["--tasks"] + [str(x) for x in stage1_args["tasks"]]
    if stage1_args.get("task_weights"):
        cmd += ["--task_weights"] + [str(x) for x in stage1_args["task_weights"]]
    # Stage-2 specific hyper-parameters (paper: w_focus per model, β_KL = 0.06).
    sk = d.get("scheme_k", {})
    if sk.get("high_weight") is not None:
        cmd += ["--high_weight", str(sk["high_weight"])]
    if sk.get("lr") is not None:
        cmd += ["--learning_rate", str(sk["lr"])]
    if sk.get("kl_weight") is not None:
        cmd += ["--kl_weight", str(sk["kl_weight"])]
        if sk.get("kl_anchor", True):
            cmd += ["--kl_anchor", str(paths["stage1_adapter"])]
    return cmd, str(resolve(t.get("cwd", tr.get("cwd", "train"))))


# --------------------------------------------------------------------- stages
def build_data_generate_cmd(cfg: dict, dataset_name: str, staging_dir: Path) -> tuple[list[str], str]:
    st = cfg["stages"]["data_generate"]
    py = venv_python(cfg["run"]["venvs"]["data_generate"])

    # Apply overrides into a temp config (original config untouched).
    base_cfg_path = resolve(st["config"])
    with open(base_cfg_path, "r", encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f)
    merged = deep_merge(base_cfg, st.get("overrides", {}))
    tmp = REPO_ROOT / "workspace" / "data_generate_merged.yaml"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    with open(tmp, "w", encoding="utf-8") as f:
        yaml.safe_dump(merged, f, allow_unicode=True, sort_keys=False)

    args = st.get("args", {})
    cmd = [py, st["entry"], "--config", str(tmp), "--input", str(staging_dir)]
    if args.get("mode"):
        cmd += ["--mode", str(args["mode"])]
    if args.get("stage"):
        cmd += ["--stage"] + list(args["stage"])
    return cmd, str(resolve(st["cwd"]))


def build_fusion_cmd(cfg: dict, dataset_name: str, fusion_input: Path) -> tuple[list[str], str, Path]:
    st = cfg["stages"]["fusion"]
    py = venv_python(cfg["run"]["venvs"].get("fusion", cfg["run"]["venvs"]["data_generate"]))

    base_cfg_path = resolve(st["config"])
    with open(base_cfg_path, "r", encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f)
    merged = deep_merge(base_cfg, st.get("overrides", {}))
    tmp = REPO_ROOT / "workspace" / "fusion_merged.yaml"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    with open(tmp, "w", encoding="utf-8") as f:
        yaml.safe_dump(merged, f, allow_unicode=True, sort_keys=False)

    output_dir = resolve(st.get("output_dir", "data-generate/fusion/data/output"))
    expected_out = output_dir / f"{dataset_name}_fused.json"
    args = st.get("args", {})
    cmd = [
        py, st["entry"],
        "--config", str(tmp),
        "--input", str(fusion_input),
        "--output", str(output_dir),
    ]
    if args.get("mode"):
        cmd += ["--mode", str(args["mode"])]
    return cmd, str(resolve(st["cwd"])), expected_out


def build_refine_cmd(cfg: dict, dataset_name: str, source: Path) -> tuple[list[str], str, Path]:
    st = cfg["stages"]["refine"]
    py = venv_python(cfg["run"].get("venvs", {}).get("refine", sys.executable))
    args = st.get("args", {})
    output_tmpl = st.get("output", "workspace/refined/{dataset}.json")
    output = resolve(output_tmpl.format(dataset=dataset_name))
    cmd = [py, st["entry"], "--input", str(source), "--output", str(output)]

    eval_results = args.get("eval_results")
    if eval_results:
        cmd += ["--eval-results", str(resolve(eval_results.format(dataset=dataset_name)))]
    if args.get("mode"):
        cmd += ["--mode", str(args["mode"])]
    if args.get("on_missing"):
        cmd += ["--on-missing", str(args["on_missing"])]
    if args.get("max_refinements") is not None:
        cmd += ["--max-refinements", str(args["max_refinements"])]
    # Generative mode args (only passed when mode is generative)
    if args.get("mode") == "generative":
        if args.get("model_path"):
            cmd += ["--model-path", str(args["model_path"])]
        if args.get("gpu_memory_utilization") is not None:
            cmd += ["--gpu-memory-utilization", str(args["gpu_memory_utilization"])]
        if args.get("max_model_len") is not None:
            cmd += ["--max-model-len", str(args["max_model_len"])]
        if args.get("batch_size") is not None:
            cmd += ["--batch-size", str(args["batch_size"])]
    return cmd, str(REPO_ROOT), output


def build_train_cmd(cfg: dict, dataset_name: str, train_model: str) -> tuple[list[str], str]:
    st = cfg["stages"]["train"]
    py = venv_python(cfg["run"]["venvs"]["train"])
    args = st.get("args", {})
    cmd = [py, st["entry"]]
    if "base_config" in st:
        cmd += ["--base_config", str(resolve(st["base_config"]))]
    if "registry" in st:
        cmd += ["--registry", str(resolve(st["registry"]))]
    # dataset/model from args (model/dataset may be CLI-overridden by caller)
    cmd += ["--model", train_model, "--dataset", dataset_name]
    for flag in ("num_epochs", "train_samples", "learning_rate", "train_mode"):
        if args.get(flag) is not None:
            cmd += [f"--{flag}", str(args[flag])]
    if args.get("tasks"):
        cmd += ["--tasks"] + [str(t) for t in args["tasks"]]
    if args.get("task_weights"):
        cmd += ["--task_weights"] + [str(w) for w in args["task_weights"]]
    if args.get("structure_weighted"):
        cmd += ["--structure_weighted"]
    if args.get("no_gpu_fallback"):
        cmd += ["--no_gpu_fallback"]
    if args.get("force_rebuild_cache"):
        cmd += ["--force_rebuild_cache"]
    return cmd, str(resolve(st["cwd"]))


def build_eval_cmd(cfg: dict, dataset_name: str, lora_path: Path | None) -> tuple[list[str], str]:
    st = cfg["stages"]["eval"]
    py = venv_python(cfg["run"]["venvs"]["eval"])
    args = st.get("args", {})
    cmd = [py, st["entry"], "--config", str(resolve(st["config"]))]
    # model
    em = cfg["model"]["eval"]
    cmd += ["--model-base-path", str(em["model_base_path"]), "--model-name", str(em["model_name"])]
    # lora
    if args.get("use_lora"):
        cmd += ["--use-lora"]
        lp = lora_path if lora_path is not None else compute_lora_path(cfg, "", "")  # placeholder
        if lp is None:
            raise FileNotFoundError(
                "eval needs a lora_path. Run --stages train first, or pass --lora-path DIR.")
        cmd += ["--lora-path", str(lp)]
    else:
        cmd += ["--no-lora"]
    # datasets (支持单个文件名或列表；列表用于论文 Table 1 的 7 数据集一起评测)
    eval_files = cfg["stages"]["eval"].get("args", {}).get("datasets")
    if isinstance(eval_files, str):
        eval_files = [eval_files]
    if not eval_files:
        eval_files = [cfg["dataset"].get("eval_dataset_file") or f"{dataset_name}_test.json"]
    cmd += ["--datasets"] + [str(x) for x in eval_files]
    for flag in ("max_samples", "temperature", "max_tokens", "gpu_memory_utilization",
                 "max_model_len", "batch_size", "tensor_parallel_size"):
        if args.get(flag) is not None:
            # evaluate.py uses hyphenated CLI flags (--max-samples, --gpu-memory-utilization, ...)
            cmd += [f"--{flag.replace('_', '-')}", str(args[flag])]
    return cmd, str(resolve(st["cwd"]))


# --------------------------------------------------------------------- exec
def run_cmd(cmd: list[str], cwd: str, env_extra: dict, dry: bool, label: str) -> int:
    print(f"\n{'='*70}\n[{label}] cwd={cwd}\n{' '.join(cmd)}\n{'='*70}")
    if env_extra:
        print(f"[env] {env_extra}")
    if dry:
        print("(dry-run, skipped)")
        return 0
    env = os.environ.copy()
    env.update({k: str(v) for k, v in env_extra.items()})
    proc = subprocess.run(cmd, cwd=cwd, env=env)
    return proc.returncode


def _count_items(p: Path) -> int:
    try:
        with open(p, "r", encoding="utf-8") as f:
            d = json.load(f)
        return len(d) if isinstance(d, list) else -1
    except Exception:
        return -1


def _first_existing_nonempty(paths: list[Path | None]) -> Path | None:
    for p in paths:
        if p is not None and p.exists() and _count_items(p) > 0:
            return p
    return None


def _is_fresh(target: Path, *sources: Path) -> bool:
    """True when `target` exists, is non-empty and newer than every source."""
    if not target.exists() or _count_items(target) <= 0:
        return False
    t = target.stat().st_mtime
    return all((not s.exists()) or s.stat().st_mtime <= t for s in sources)


# --------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description="ddst-dag-distill unified launcher")
    ap.add_argument("--config", default="configs/pipeline.yaml", help="pipeline config path")
    ap.add_argument("--profile", help="optional profile overlay (deep-merged into --config), "
                                     "e.g. configs/profiles/paper.yaml")
    ap.add_argument("--stages", nargs="+", choices=CANONICAL_ORDER, help="run subset (canonical order)")
    ap.add_argument("--dataset", help="override dataset.name")
    ap.add_argument("--model", help="override train registry model key")
    ap.add_argument("--lora-path", help="explicit eval lora_path (independent eval run)")
    ap.add_argument("--train-input", help="explicit train input json (independent train run)")
    ap.add_argument("--gpu", type=int, default=None, help="physical GPU id for dmasw/train sub-steps")
    ap.add_argument("--dry-run", action="store_true", help="print commands, don't execute")
    args = ap.parse_args()

    cfg = load_pipeline(resolve(args.config))
    if args.profile:
        cfg = deep_merge(cfg, load_pipeline(resolve(args.profile)))
        print(f"profile: {resolve(args.profile)}")

    # Apply overrides.
    if args.dataset:
        cfg["dataset"]["name"] = args.dataset
    dataset_name = cfg["dataset"]["name"]
    train_model = args.model or cfg["stages"]["train"].get("args", {}).get("model") \
        or cfg["model"]["train_registry_model"]

    selected = args.stages or cfg["run"].get("stages") or CANONICAL_ORDER
    # Always execute in canonical order regardless of input order.
    stages = [s for s in CANONICAL_ORDER if s in selected]
    stop_on_error = cfg["run"].get("stop_on_error", True)

    print(f"pipeline: stages={stages} dataset={dataset_name} train_model={train_model}")

    generated_output: Path | None = None
    fusion_output: Path | None = None
    refined_output: Path | None = None
    lora_path: Path | None = Path(args.lora_path) if args.lora_path else None

    for stage in stages:
        if stage == "data_generate":
            staging, expected_out = stage_data_generate_input(cfg, dataset_name, args.dry_run)
            cmd, cwd = build_data_generate_cmd(cfg, dataset_name, staging)
            rc = run_cmd(cmd, cwd, cfg["stages"]["data_generate"].get("env", {}), args.dry_run, "data_generate")
            if rc != 0 and stop_on_error:
                return rc
            generated_output = expected_out
            # Auto-wire to train if train is also selected.
            if not args.dry_run and "train" in stages and generated_output.exists():
                wire_data_to_train(cfg, dataset_name, generated_output)
            elif not args.dry_run and args.train_input:
                wire_data_to_train(cfg, dataset_name, Path(args.train_input))

        elif stage == "fusion":
            source = generated_output or resolve(cfg["data_flow"].get("fusion", {}).get(
                "source", "data-generate/data/output/{dataset}/pos_generate/final_dataset.json"
            ).format(dataset=dataset_name))
            fusion_input, expected_out = stage_fusion_input(dataset_name, source, args.dry_run)
            cmd, cwd, expected_out = build_fusion_cmd(cfg, dataset_name, fusion_input)
            rc = run_cmd(cmd, cwd, cfg["stages"].get("fusion", {}).get("env", {}), args.dry_run, "fusion")
            if rc != 0 and stop_on_error:
                return rc
            fusion_output = expected_out

        elif stage == "refine":
            source = fusion_output or generated_output or resolve(cfg["data_flow"].get("refine", {}).get(
                "source", "data-generate/data/output/{dataset}/pos_generate/final_dataset.json"
            ).format(dataset=dataset_name))
            if not args.dry_run and not source.exists():
                raise FileNotFoundError(f"Refine input source not found: {source}")
            cmd, cwd, expected_out = build_refine_cmd(cfg, dataset_name, source)
            rc = run_cmd(cmd, cwd, cfg["stages"].get("refine", {}).get("env", {}), args.dry_run, "refine")
            if rc != 0 and stop_on_error:
                return rc
            refined_output = expected_out

        elif stage == "train":
            # Ensure train input exists and is up-to-date. Always (re)wire from
            # the latest data-generate output if present (idempotent transform),
            # so a stale/partial train input is corrected. Falls back to
            # explicit --train-input if no data-generate output exists.
            train_input = resolve(cfg["data_flow"]["data_generate_to_train"]["target"]
                                  .format(dataset=dataset_name))
            base_dg_out = resolve(cfg["data_flow"]["data_generate_to_train"]["source"]
                                  .format(dataset=dataset_name))
            dg_out = _first_existing_nonempty([refined_output, fusion_output, base_dg_out]) \
                or refined_output or fusion_output or base_dg_out
            if dg_out != refined_output and refined_output is not None:
                print(f"[wire] refined output unavailable/empty; fallback source: {dg_out}")
            if dg_out != fusion_output and fusion_output is not None and refined_output is None:
                print(f"[wire] fusion output unavailable/empty; fallback source: {dg_out}")
            if args.dry_run:
                src = Path(args.train_input) if args.train_input else dg_out
                print(f"[dry-run] would wire train input from: {src}")
            elif args.train_input:
                # --train-input takes priority (enables self-distillation pipeline
                # to inject custom merged training data).
                wire_data_to_train(cfg, dataset_name, Path(args.train_input))
            elif dg_out.exists():
                wire_data_to_train(cfg, dataset_name, dg_out)
            elif not train_input.exists():
                print(f"[warn] train input missing and no data-generate output found.\n"
                      f"  Run --stages data_generate first, or pass --train-input.")
            cmd, cwd = build_train_cmd(cfg, dataset_name, train_model)
            rc = run_cmd(cmd, cwd, cfg["stages"]["train"].get("env", {}), args.dry_run, "train")
            if rc != 0 and stop_on_error:
                return rc
            lora_path = compute_lora_path(cfg, train_model, dataset_name)

        elif stage == "dmasw":
            d = cfg["stages"]["dmasw"]
            paths = dmasw_paths(cfg, dataset_name, train_model)
            train_input = dmasw_train_input(cfg, dataset_name)
            env = dict(d.get("env", {}))
            if args.gpu is not None:
                env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
            if not args.dry_run:
                if not paths["stage1_adapter"].exists():
                    raise FileNotFoundError(
                        f"dmasw needs the stage-1 (θ0) adapter: {paths['stage1_adapter']}\n"
                        f"Run --stages train first (or pass --stages train dmasw).")
                if not train_input.exists():
                    raise FileNotFoundError(
                        f"dmasw needs the gold-DAG train input: {train_input}\n"
                        f"Run --stages data_generate (or wire it manually).")
                paths["log_dir"].mkdir(parents=True, exist_ok=True)

            resume = d.get("resume", True)
            if resume and _is_fresh(paths["sampled"], paths["stage1_adapter"]):
                print(f"[dmasw] reuse student samples: {paths['sampled']}")
            else:
                cmd, cwd = build_dmasw_sample_cmd(cfg, dataset_name, train_model, paths)
                rc = run_cmd(cmd, cwd, env, args.dry_run, "dmasw_sample")
                if rc != 0 and stop_on_error:
                    return rc

            if resume and _is_fresh(paths["missing"], paths["sampled"]):
                print(f"[dmasw] reuse missing-pair judgments: {paths['missing']}")
            else:
                cmd, cwd = build_dmasw_judge_cmd(cfg, dataset_name, paths)
                rc = run_cmd(cmd, cwd, env, args.dry_run, "dmasw_judge")
                if rc != 0 and stop_on_error:
                    return rc

            cmd, cwd = build_dmasw_train_cmd(cfg, dataset_name, train_model, paths, args.gpu)
            rc = run_cmd(cmd, cwd, env, args.dry_run, "dmasw_train")
            if rc != 0 and stop_on_error:
                return rc
            lora_path = paths["adapter"]

        elif stage == "eval":
            if lora_path is None:
                stage1 = compute_lora_path(cfg, train_model, dataset_name)
                stage2 = compute_lora_path(cfg, train_model, dataset_name, variant="dmasw")
                prefer = cfg["data_flow"]["train_to_eval"].get("prefer_dmasw", False)
                if prefer and stage2.exists():
                    lora_path = stage2
                    print(f"[eval] using dmasw (stage-2) adapter: {stage2}")
                else:
                    lora_path = stage1
            # Enforce existence only when actually running (not dry-run).
            if not args.dry_run and cfg["stages"]["eval"].get("args", {}).get("use_lora", True):
                if lora_path is None or not lora_path.exists():
                    raise FileNotFoundError(
                        f"eval needs a lora_path. Computed: {lora_path}\n"
                        f"Run --stages train first, or pass --lora-path DIR.")
            cmd, cwd = build_eval_cmd(cfg, dataset_name, lora_path)
            rc = run_cmd(cmd, cwd, cfg["stages"]["eval"].get("env", {}), args.dry_run, "eval")
            if rc != 0 and stop_on_error:
                return rc

    print("\n[pipeline] done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
