#!/usr/bin/env python3
"""J-light v2 验证：合并预过滤链 → SFT → eval → 指标，对比 A0 与 v1。
复用 v1 基建，跳过采样（用 jlight_filter.py 已产出的 *_v2.json）。单模型单卡：
  nohup .venv/bin/python scripts/run_jlight_v2.py --model gemma-7b-it --gpu 1 > workspace/jlight/run_v2_gemma.log 2>&1 &
  nohup .venv/bin/python scripts/run_jlight_v2.py --model mistral-7b-it --gpu 0 > workspace/jlight/run_v2_mistral.log 2>&1 &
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
   rej=REPO/"workspace/jlight"/"rejection_chains_gemma_v2.json", ds="MATH_jlight_v2",
   merged=TC/"data/input/MATH_jlight_v2.json", adapt=REPO/"train/adapters/schemeJ_v2/gemma-7b-it",
   a0m=REPO/"eval/results/MATH_test/google/gemma-7b-it/eval_lora_template_A0/final/dag_metrics.json",
   v1m=REPO/"eval/results/MATH_test/google/gemma-7b-it/eval_lora_template_J/final/dag_metrics.json",
   jres=REPO/"eval/results/MATH_test/google/gemma-7b-it/eval_lora_template_Jv2/final/results.json"),
 "mistral-7b-it": dict(hf="mistralai/Mistral-7B-Instruct-v0.3", base=f"{MB}/mistralai/Mistral-7B-Instruct-v0.3",
   rej=REPO/"workspace/jlight"/"rejection_chains_mistral_v2.json", ds="MATH_jlight_v2_mistral",
   merged=TC/"data/input/MATH_jlight_v2_mistral.json", adapt=REPO/"train/adapters/schemeJ_v2/mistral-7b-it",
   a0m=REPO/"eval/results/MATH_test/mistralai/Mistral-7B-Instruct-v0.3/eval_lora_template_A0/final/dag_metrics.json",
   v1m=REPO/"eval/results/MATH_test/mistralai/Mistral-7B-Instruct-v0.3/eval_lora_template_J/final/dag_metrics.json",
   jres=REPO/"eval/results/MATH_test/mistralai/Mistral-7B-Instruct-v0.3/eval_lora_template_Jv2/final/results.json"),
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
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--eval_samples", type=int, default=500)
    ap.add_argument("--gpu_mem", type=float, default=0.45)
    args=ap.parse_args(); m=M[args.model]; tag=args.model.replace("-7b-it","")
    L=REPO/"workspace/jlight"; env=dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpu, VLLM_USE_FLASHINFER_SAMPLER="0")
    t0=time.time()
    # 1) 合并预过滤链
    if not run([str(V), str(REPO/"scripts/jlight_merge.py"), "--rejection", str(m["rej"]),
                "--output", str(m["merged"]), "--n_teacher", "500"], L/f"v2_step1_merge_{tag}.log", cwd=str(REPO)): return
    # 2) SFT 从 base
    if not run([str(VT), str(TC/"train.py"), "--base_config", str(BC), "--registry", str(RG),
                "--model", args.model, "--dataset", m["ds"], "--num_epochs", str(args.epochs),
                "--no_gpu_fallback", "--gpu", args.gpu, "--output_dir", str(m["adapt"])],
               L/f"v2_step2_train_{tag}.log", cwd=str(TC), env=env): return
    if not (Path(m["adapt"])/"final").exists(): print("无 adapter"); return
    # 3) eval（Jv2 模板）
    if not run([str(VI), str(ECc/"src/evaluate.py"), "--config", str(EC), "--model-base-path", MB,
                "--model-name", m["hf"], "--use-lora", "--lora-path", str(Path(m["adapt"])/"final"),
                "--datasets", "MATH_test.json", "--template", "eval_lora_template_Jv2.txt",
                "--max-samples", str(args.eval_samples), "--temperature", "0.0", "--max-tokens", "2048",
                "--gpu-memory-utilization", str(args.gpu_mem), "--max-model-len", "4096"],
               L/f"v2_step3_eval_{tag}.log", cwd=str(ECc), env=env): return
    # 4) 指标
    run([str(V), str(REPO/"eval/script/analyze_schemeA_dag.py"), "--results", str(m["jres"]), "--tag", f"{tag}-Jv2"],
        L/f"v2_step4_metrics_{tag}.log", cwd=str(REPO))
    # 5) 三方对比 A0 / v1 / v2
    jm=json.load(open(Path(m["jres"]).parent/"dag_metrics.json"))
    def lod(p):
        try: return json.load(open(p))
        except: return {}
    print("\n"+"="*68, flush=True)
    print(f"[{args.model}] J-light v2 完成，耗时 {(time.time()-t0)/60:.1f} min", flush=True)
    print("="*68)
    print(f"{'variant':<20}{'accuracy':>10}{'acyclic':>10}{'avg_edges':>11}")
    print("-"*68)
    for t2,x in [(f"{args.model} A0",lod(m["a0m"])),(f"{args.model} J-v1",lod(m["v1m"])),(f"{args.model} J-v2",jm)]:
        a,ac,ae=x.get("accuracy"),x.get("dag_acyclic_rate"),x.get("dag_avg_edges")
        print(f"{t2:<20}{(f'{a:.4f}' if a is not None else 'N/A'):>10}"
              f"{(f'{ac:.4f}' if ac is not None else 'N/A'):>10}{(f'{ae:.2f}' if ae is not None else 'N/A'):>11}")
    print("="*68, flush=True)

if __name__=="__main__":
    main()
