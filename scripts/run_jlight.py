#!/usr/bin/env python3
"""J-light 端到端：采样 → 合并 → SFT → eval → 离线指标 + 对比 A0。

支持 gemma-7b-it / mistral-7b-it，单 GPU 顺序执行。用法：
  nohup .venv/bin/python scripts/run_jlight.py --model gemma-7b-it --gpu 1 > workspace/jlight/run_gemma.log 2>&1 &
  nohup .venv/bin/python scripts/run_jlight.py --model mistral-7b-it --gpu 0 > workspace/jlight/run_mistral.log 2>&1 &
"""
import argparse, json, os, subprocess, time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
VENV_TRAIN = REPO / ".venv-train" / "bin" / "python"
VENV_INFER = REPO / ".venv-infer" / "bin" / "python"
VENV = REPO / ".venv" / "bin" / "python"
MODEL_BASE = "/workspace/models"
BASE_CFG = REPO / "configs/train/base.yaml"
REGISTRY = REPO / "configs/train/registry.yaml"
EVAL_CFG = REPO / "configs/eval/config.yaml"
TRAIN_CWD = REPO / "train"
EVAL_CWD = REPO / "eval"

MODELS = {
    "gemma-7b-it": {
        "hf": "google/gemma-7b-it",
        "base": f"{MODEL_BASE}/google/gemma-7b-it",
        "a0": REPO / "train/adapters/schemeA/gemma-7b-it/A0/final",
        "dataset": "MATH_jlight",
        "merged": TRAIN_CWD / "data/input/MATH_jlight.json",
        "rej_name": "rejection_chains_gemma.json",
        "adapter_dir": REPO / "train/adapters/schemeJ/gemma-7b-it",
        "a0_metrics": REPO / "eval/results/MATH_test/google/gemma-7b-it/eval_lora_template_A0/final/dag_metrics.json",
        "j_results": REPO / "eval/results/MATH_test/google/gemma-7b-it/eval_lora_template_J/final/results.json",
    },
    "mistral-7b-it": {
        "hf": "mistralai/Mistral-7B-Instruct-v0.3",
        "base": f"{MODEL_BASE}/mistralai/Mistral-7B-Instruct-v0.3",
        "a0": REPO / "train/adapters/schemeA/mistral-7b-it/A0/final",
        "dataset": "MATH_jlight_mistral",
        "merged": TRAIN_CWD / "data/input/MATH_jlight_mistral.json",
        "rej_name": "rejection_chains_mistral.json",
        "adapter_dir": REPO / "train/adapters/schemeJ/mistral-7b-it",
        "a0_metrics": REPO / "eval/results/MATH_test/mistralai/Mistral-7B-Instruct-v0.3/eval_lora_template_A0/final/dag_metrics.json",
        "j_results": REPO / "eval/results/MATH_test/mistralai/Mistral-7B-Instruct-v0.3/eval_lora_template_J/final/results.json",
    },
}


def run(cmd, log, cwd=None, env=None):
    log = Path(log); log.parent.mkdir(parents=True, exist_ok=True)
    print(f"\n[run] {' '.join(map(str, cmd))}\n     -> {log}", flush=True)
    with open(log, "w") as f:
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=cwd, env=env).returncode
    if rc != 0:
        print(f"[FAIL rc={rc}] {log}", flush=True); return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS.keys()))
    ap.add_argument("--gpu", required=True)
    ap.add_argument("--nqs", type=int, default=500)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--eval_samples", type=int, default=500)
    ap.add_argument("--gpu_mem", type=float, default=0.45)
    args = ap.parse_args()
    m = MODELS[args.model]

    L = REPO / "workspace/jlight"
    L.mkdir(parents=True, exist_ok=True)
    tag = args.model.replace("-7b-it", "")
    rej_json = L / m["rej_name"]
    common_env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpu, VLLM_USE_FLASHINFER_SAMPLER="0")
    t0 = time.time()

    # 1) 采样
    cmd = [str(VENV_INFER), str(REPO / "scripts/jlight_sample.py"),
           "--base", m["base"], "--adapter", str(m["a0"]),
           "--output", str(rej_json), "--gpu_mem", str(args.gpu_mem),
           "--nqs", str(args.nqs), "--n", str(args.n), "--temp", str(args.temp)]
    if not run(cmd, L / f"step1_sample_{tag}.log", cwd=str(REPO), env=common_env): return
    if not rej_json.exists(): print("采样无输出，终止"); return

    # 2) 合并
    cmd = [str(VENV), str(REPO / "scripts/jlight_merge.py"),
           "--rejection", str(rej_json), "--output", str(m["merged"]), "--n_teacher", str(args.nqs)]
    if not run(cmd, L / f"step2_merge_{tag}.log", cwd=str(REPO)): return

    # 3) SFT（从 base，均匀 CE——不传 --structure_weighted）
    cmd = [str(VENV_TRAIN), str(TRAIN_CWD / "train.py"),
           "--base_config", str(BASE_CFG), "--registry", str(REGISTRY),
           "--model", args.model, "--dataset", m["dataset"],
           "--num_epochs", str(args.epochs), "--no_gpu_fallback", "--gpu", args.gpu,
           "--output_dir", str(m["adapter_dir"])]
    if not run(cmd, L / f"step3_train_{tag}.log", cwd=str(TRAIN_CWD), env=common_env): return
    if not (m["adapter_dir"] / "final").exists(): print("训练无 adapter 输出，终止"); return

    # 4) eval（J 模板；不同 model-name 自然区分结果目录）
    cmd = [str(VENV_INFER), str(EVAL_CWD / "src/evaluate.py"),
           "--config", str(EVAL_CFG),
           "--model-base-path", MODEL_BASE, "--model-name", m["hf"],
           "--use-lora", "--lora-path", str(m["adapter_dir"] / "final"),
           "--datasets", "MATH_test.json",
           "--template", "eval_lora_template_J.txt",
           "--max-samples", str(args.eval_samples),
           "--temperature", "0.0", "--max-tokens", "2048",
           "--gpu-memory-utilization", str(args.gpu_mem), "--max-model-len", "4096"]
    if not run(cmd, L / f"step4_eval_{tag}.log", cwd=str(EVAL_CWD), env=common_env): return

    # 5) 离线 DAG 指标
    run([str(VENV), str(REPO / "eval/script/analyze_schemeA_dag.py"),
         "--results", str(m["j_results"]), "--tag", f"{tag}-J-light"],
        L / f"step5_metrics_{tag}.log", cwd=str(REPO))

    # 6) 对比 A0
    jmet = Path(m["j_results"]).parent / "dag_metrics.json"
    jm = json.load(open(jmet)) if jmet.exists() else {}
    am = json.load(open(m["a0_metrics"])) if m["a0_metrics"].exists() else {}
    print("\n" + "=" * 64, flush=True)
    print(f"[{args.model}] J-light 完成，总耗时 {(time.time()-t0)/60:.1f} min", flush=True)
    print("=" * 64)
    print(f"{'variant':<16}{'accuracy':>10}{'acyclic':>10}{'avg_edges':>11}")
    print("-" * 64)
    for t2, x in [(f"{args.model} A0", am), (f"{args.model} J-light", jm)]:
        a, ac, ae = x.get("accuracy"), x.get("dag_acyclic_rate"), x.get("dag_avg_edges")
        print(f"{t2:<16}{(f'{a:.4f}' if a is not None else 'N/A'):>10}"
              f"{(f'{ac:.4f}' if ac is not None else 'N/A'):>10}"
              f"{(f'{ae:.2f}' if ae is not None else 'N/A'):>11}")
    print("=" * 64, flush=True)


if __name__ == "__main__":
    main()
