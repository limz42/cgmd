#!/usr/bin/env python3
"""方案K 全流水线：Step A(greedy采样) → Step B(judge) → Stage-2(训练) → eval → 对比表。
镜像 run_jlight_v2.py 结构，单模型单卡串行执行。
  nohup .venv/bin/python scripts/run_schemeK.py --model gemma-7b-it --gpu 1 > workspace/schemeK/run_K_gemma.log 2>&1 &
  nohup .venv/bin/python scripts/run_schemeK.py --model mistral-7b-it --gpu 0 > workspace/schemeK/run_K_mistral.log 2>&1 &
"""
import argparse, json, os, subprocess, time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
VT, VI, V = REPO/".venv-train"/"bin"/"python", REPO/".venv-infer"/"bin"/"python", REPO/".venv"/"bin"/"python"
MB = "/workspace/models"
BC, RG, EC = REPO/"configs/train/base.yaml", REPO/"configs/train/registry.yaml", REPO/"configs/eval/config.yaml"
TC, ECc = REPO/"train", REPO/"eval"

M = {
 "gemma-7b-it": dict(hf="google/gemma-7b-it", base=f"{MB}/google/gemma-7b-it",
    a0=TC/"adapters/schemeA/gemma-7b-it/A0/final",
    adapt=TC/"adapters/schemeK/gemma-7b-it",
    a0m=REPO/"eval/results/MATH_test/google/gemma-7b-it/eval_lora_template_A0/final/dag_metrics.json",
    kres=REPO/"eval/results/MATH_test/google/gemma-7b-it/eval_lora_template_K/final/results.json"),
 "mistral-7b-it": dict(hf="mistralai/Mistral-7B-Instruct-v0.3", base=f"{MB}/mistralai/Mistral-7B-Instruct-v0.3",
    a0=TC/"adapters/schemeA/mistral-7b-it/A0/final",
    adapt=TC/"adapters/schemeK/mistral-7b-it",
    a0m=REPO/"eval/results/MATH_test/mistralai/Mistral-7B-Instruct-v0.3/eval_lora_template_A0/final/dag_metrics.json",
    kres=REPO/"eval/results/MATH_test/mistralai/Mistral-7B-Instruct-v0.3/eval_lora_template_K/final/results.json"),
}

def run(cmd, log, cwd=None, env=None):
    log=Path(log); log.parent.mkdir(parents=True, exist_ok=True)
    print(f"\n[run] {' '.join(map(str,cmd))}\n    -> {log}", flush=True)
    with open(log,"w") as f:
        rc=subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=cwd, env=env).returncode
    if rc: print(f"[FAIL rc={rc}] {log}", flush=True); return False
    return True

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(M))
    ap.add_argument("--gpu", required=True)
    ap.add_argument("--eval_samples", type=int, default=500)
    ap.add_argument("--gpu_mem", type=float, default=0.45)
    args=ap.parse_args(); m=M[args.model]; tag=args.model.replace("-7b-it","")
    L=REPO/"workspace/schemeK"; L.mkdir(parents=True, exist_ok=True)
    env=dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpu, VLLM_USE_FLASHINFER_SAMPLER="0")
    t0=time.time()

    # Step A: greedy 采样（keep_all）
    gen_out = L/f"gen_dag_{tag}.json"
    if not run([str(VI), str(REPO/"scripts/jlight_sample.py"),
                "--base", m["base"], "--adapter", str(m["a0"]),
                "--n", "1", "--temp", "0", "--keep_all",
                "--output", str(gen_out), "--gpu_mem", str(args.gpu_mem)],
               L/f"stepA_sample_{tag}.log", cwd=str(REPO), env=env):
        return
    print(f"[Step A] 生成完成: {gen_out}", flush=True)

    # Step B: judge
    judge_model = "/workspace/models/Qwen/Qwen3.5-9B"
    miss_out = L/f"missing_pairs_{tag}.json"
    if not run([str(VI), str(REPO/"scripts/schemeK_judge.py"),
                "--judge", judge_model,
                "--generated", str(gen_out),
                "--gold", str(REPO/"train/data/input/MATH.json"),
                "--output", str(miss_out),
                "--gpu_mem", str(args.gpu_mem)],
               L/f"stepB_judge_{tag}.log", cwd=str(REPO), env=env):
        return
    print(f"[Step B] Judge 完成: {miss_out}", flush=True)

    # Stage-2: 训练（从 A0 续训）
    if not run([str(VT), str(TC/"train.py"), "--base_config", str(BC), "--registry", str(RG),
                "--model", args.model, "--dataset", "MATH",
                "--missing_pairs", str(miss_out),
                "--high_weight", "2.5", "--cap", "0.25",
                "--init_adapter", str(m["a0"]),
                "--num_epochs", "1", "--learning_rate", "2.5e-05",
                "--no_gpu_fallback", "--gpu", args.gpu,
                "--output_dir", str(m["adapt"])],
               L/f"stepC_train_{tag}.log", cwd=str(TC), env=env):
        return
    k_final = m["adapt"]/"final"
    if not k_final.exists(): print(f"无 adapter: {k_final}"); return
    print(f"[Stage-2] 训练完成: {k_final}", flush=True)

    # Eval
    if not run([str(VI), str(ECc/"src/evaluate.py"), "--config", str(EC), "--model-base-path", MB,
                "--model-name", m["hf"], "--use-lora", "--lora-path", str(k_final),
                "--datasets", "MATH_test.json", "--template", "eval_lora_template_K.txt",
                "--max-samples", str(args.eval_samples), "--temperature", "0.0", "--max-tokens", "2048",
                "--gpu-memory-utilization", str(args.gpu_mem), "--max-model-len", "4096"],
               L/f"stepD_eval_{tag}.log", cwd=str(ECc), env=env):
        return

    # 指标分析
    run([str(V), str(REPO/"eval/script/analyze_schemeA_dag.py"), "--results", str(m["kres"]), "--tag", f"{tag}-K"],
        L/f"stepE_metrics_{tag}.log", cwd=str(REPO))

    # A0 vs K 对比表
    jm_path = Path(m["kres"]).parent / "dag_metrics.json"
    jm = json.load(open(jm_path))
    def lod(p):
        try: return json.load(open(p))
        except: return {}
    print("\n"+"="*68, flush=True)
    print(f"[{args.model}] 方案K 全流水线完成，耗时 {(time.time()-t0)/60:.1f} min", flush=True)
    print("="*68)
    print(f"{'variant':<20}{'accuracy':>10}{'acyclic':>10}{'avg_edges':>11}")
    print("-"*68)
    for t2,x in [(f"{args.model} A0", lod(m["a0m"])), (f"{args.model} K", jm)]:
        a,ac,ae=x.get("accuracy"),x.get("dag_acyclic_rate"),x.get("dag_avg_edges")
        print(f"{t2:<20}{(f'{a:.4f}' if a is not None else 'N/A'):>10}"
              f"{(f'{ac:.4f}' if ac is not None else 'N/A'):>10}{(f'{ae:.2f}' if ae is not None else 'N/A'):>11}")
    print("="*68, flush=True)

if __name__=="__main__":
    main()
