#!/usr/bin/env bash
# =====================================================================
# rebuild_env.sh — 在新环境中重建本项目运行环境
# ---------------------------------------------------------------------
# 做两件事:
#   1) 用 uv 创建并安装三套虚拟环境（与 pipeline.yaml 的 venv 映射一致）
#        .venv        基础环境   (pyproject 基础依赖；refine 阶段用)
#        .venv-infer  推理环境   (vllm；data_generate / fusion / eval)
#        .venv-train  训练环境   (llamafactory；train)
#   2) 用 huggingface-cli 下载依赖的基础模型到指定目录
#
# 使用前提:
#   - 已解压 package_project.sh 产生的归档，并 cd 进项目根目录
#   - 联网（能访问 PyPI 与 HuggingFace）
#   - 可选: 受限模型需要设置 HF_TOKEN（gemma / mistral / llama）
#
# 闪存注意力 (flash-attn) 默认不装（需要 CUDA 工具链编译），
# 可用 --flash-attn 触发 train/install_flash_attn.sh，或手动安装。
# =====================================================================
set -euo pipefail

# 必须在项目根目录运行（检测 pyproject.toml）
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_DIR"

if [[ ! -f pyproject.toml ]]; then
  echo "错误: 未在项目根目录找到 pyproject.toml (当前: $PROJECT_DIR)" >&2
  echo "请先解压归档并 cd 进项目根目录再运行本脚本。" >&2
  exit 1
fi

# ---- 可配置参数 -----------------------------------------------------
PYTHON_VERSION="3.11"          # 与 .python-version / pyproject 一致
VENVS_TO_BUILD="all"           # all | 逗号分隔: base,infer,train
DOWNLOAD_MODELS=0              # 是否下载基础模型
MODEL_DIR="${MODEL_DIR:-$(pwd)/models}"  # 模型下载目录
FLASH_ATTN=0                   # 是否编译安装 flash-attn
ONLY_MODELS=0                  # 仅下载模型，不建环境

# 依赖模型清单（来自 configs/*.yaml）。可按需增删 / 用 --models 覆盖。
# 受限模型 (gated) 需要设置 HF_TOKEN 环境变量。
DEFAULT_MODELS=(
  "google/gemma-7b-it"
  "mistralai/Mistral-7B-Instruct-v0.3"
  "Qwen/Qwen2.5-7B-Instruct"
)

usage() {
  cat <<'EOF'
Usage: scripts/rebuild_env.sh [选项]

在新环境中重建本项目运行环境：创建虚拟环境 + 下载依赖模型。
默认创建全部三套环境，但不下载模型（用 --models 开启）。

选项:
      --venvs LIST          要创建的环境，逗号分隔 (默认: all)
                            可选: all | base | infer | train
      --models              下载依赖的基础模型到 --model-dir
      --model-dir PATH      模型下载目录 (默认: ./models)
      --model-id ID         额外下载该模型（可重复）
      --flash-attn          额外编译安装 flash-attn（需 CUDA 工具链）
      --only-models         仅下载模型，跳过环境创建
      --python VER          指定 Python 版本 (默认: 3.11)
  -h, --help                显示本帮助

环境变量:
  HF_TOKEN          下载受限模型 (gemma / mistral / llama) 时需要
  UV_PYTHON         uv 使用的 Python 解释器路径（可选）

示例:
  scripts/rebuild_env.sh                         # 仅创建全部环境
  scripts/rebuild_env.sh --venvs base,infer      # 只建 base + infer
  scripts/rebuild_env.sh --models                # 建环境并下载默认模型
  scripts/rebuild_env.sh --only-models --models  # 仅下载模型
  scripts/rebuild_env.sh --models --model-id Qwen/Qwen3-4B

完成后用以下命令验证:
  .venv-infer/bin/python -c "import vllm; print(vllm.__version__)"
  .venv-train/bin/python -c "import llamafactory; print('ok')"
EOF
}

MODELS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --venvs)        VENVS_TO_BUILD="${2:?--venvs 需要一个列表}"; shift 2 ;;
    --models)       DOWNLOAD_MODELS=1; shift ;;
    --model-dir)    MODEL_DIR="${2:?--model-dir 需要一个路径}"; shift 2 ;;
    --model-id)     DOWNLOAD_MODELS=1; MODELS+=("${2:?--model-id 需要一个模型 ID}"); shift 2 ;;
    --flash-attn)   FLASH_ATTN=1; shift ;;
    --only-models)  ONLY_MODELS=1; shift ;;
    --python)       PYTHON_VERSION="${2:?--python 需要一个版本}"; shift 2 ;;
    -h|--help)      usage; exit 0 ;;
    *) echo "未知参数: $1" >&2; usage >&2; exit 2 ;;
  esac
done

# ---- 工具：确保 uv 已安装 ------------------------------------------
ensure_uv() {
  if command -v uv >/dev/null 2>&1; then
    echo "[uv] 已安装: $(command -v uv)"
    return
  fi
  echo "[uv] 未检测到，尝试自动安装..."
  if command -v curl >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
  elif command -v wget >/dev/null 2>&1; then
    wget -qO- https://astral.sh/uv/install.sh | sh
  else
    echo "错误: 需要 curl 或 wget 来安装 uv，请手动安装 uv 后重试。" >&2
    exit 1
  fi
  # 加入 PATH（标准安装位置）
  for candidate in "$HOME/.local/bin" "$HOME/.cargo/bin"; do
    case ":$PATH:" in
      *":$candidate:"*) ;;
      *) [[ -d "$candidate" ]] && export PATH="$candidate:$PATH" ;;
    esac
  done
  command -v uv >/dev/null 2>&1 || { echo "错误: uv 安装后仍不可用，请手动安装。" >&2; exit 1; }
  echo "[uv] 安装完成: $(command -v uv)"
}

# ---- 1) 创建虚拟环境 -----------------------------------------------
build_venvs() {
  echo "=============================================="
  echo " 1) 创建虚拟环境 (uv, Python $PYTHON_VERSION)"
  echo "=============================================="

  if [[ "$ONLY_MODELS" -eq 1 ]]; then
    echo "跳过环境创建 (--only-models)"
    return
  fi

  ensure_uv

  wants() { [[ "$VENVS_TO_BUILD" == "all" || ",$VENVS_TO_BUILD," == *",$1,"* ]]; }

  # --- base: 基础依赖 (pyproject 顶层 deps；refine / 杂项用) ----------
  if wants base; then
    echo
    echo "[base] 创建 .venv"
    uv venv --python "$PYTHON_VERSION" .venv
    uv pip install --python .venv -e .
    echo "[base] 完成。"
  fi

  # --- infer: vLLM 推理 (data_generate / fusion / eval) -------------
  # pyproject 的 [project.optional-dependencies.infer] 含 vllm
  if wants infer; then
    echo
    echo "[infer] 创建 .venv-infer (vllm)"
    uv venv --python "$PYTHON_VERSION" .venv-infer
    uv pip install --python .venv-infer -e ".[infer]"
    echo "[infer] 完成。"
  fi

  # --- train: LLaMA-Factory 训练 ----------------------------------
  # pyproject 的 [project.optional-dependencies.train] 含 llamafactory
  if wants train; then
    echo
    echo "[train] 创建 .venv-train (llamafactory)"
    uv venv --python "$PYTHON_VERSION" .venv-train
    uv pip install --python .venv-train -e ".[train]"
    echo "[train] 完成。"
  fi

  # --- flash-attn（可选，需 CUDA 编译）------------------------------
  if [[ "$FLASH_ATTN" -eq 1 ]]; then
    echo
    echo "[flash-attn] 编译安装 flash-attn（可能耗时较长）..."
    if [[ -x train/install_flash_attn.sh ]]; then
      bash train/install_flash_attn.sh || echo "[flash-attn] 警告: 安装失败，请手动处理。" >&2
    else
      echo "[flash-attn] 未找到 train/install_flash_attn.sh，尝试 uv 安装..."
      uv pip install --python .venv-train flash-attn --no-build-isolation || \
        echo "[flash-attn] 警告: 安装失败。请确认 CUDA 工具链后手动安装。" >&2
    fi
  fi

  echo
  echo "虚拟环境创建完成。"
}

# ---- 2) 下载依赖模型 -----------------------------------------------
download_models() {
  if [[ "$DOWNLOAD_MODELS" -eq 0 ]]; then
    echo
    echo "=============================================="
    echo " 2) 跳过模型下载 (未指定 --models)"
    echo "=============================================="
    return
  fi

  echo
  echo "=============================================="
  echo " 2) 下载依赖模型到 $MODEL_DIR"
  echo "=============================================="

  # 合并默认模型 + --model-id 追加项，去重
  ALL_MODELS=("${DEFAULT_MODELS[@]}" "${MODELS[@]}")
  if [[ ${#ALL_MODELS[@]} -eq 0 ]]; then
    echo "没有需要下载的模型。" >&2
    return
  fi

  mkdir -p "$MODEL_DIR"

  # 用基础环境（或 venv）里的 huggingface-cli 下载；
  # 若环境未创建/无 hf，则装到临时 venv。
  HF_BIN=""
  if [[ -x .venv/bin/huggingface-cli ]]; then
    HF_BIN=".venv/bin/huggingface-cli"
  elif [[ -x .venv-infer/bin/huggingface-cli ]]; then
    HF_BIN=".venv-infer/bin/huggingface-cli"
  fi
  if [[ -z "$HF_BIN" ]]; then
    echo "[hf] 未找到 huggingface-cli，创建临时环境安装 huggingface_hub..."
    ensure_uv
    uv venv --python "$PYTHON_VERSION" .venv-hf
    uv pip install --python .venv-hf "huggingface_hub[cli,hf_transfer]"
    HF_BIN=".venv-hf/bin/huggingface-cli"
  fi

  # 启用 hf_transfer 加速大文件下载（若可用）
  export HF_HUB_ENABLE_HF_TRANSFER=1
  # 受限模型需要 token
  if [[ -n "${HF_TOKEN:-}" ]]; then
    echo "[hf] 检测到 HF_TOKEN，将用于受限模型。"
    "$HF_BIN" login --token "$HF_TOKEN" --add-to-git-credential 2>/dev/null || true
  else
    echo "[hf] 未设置 HF_TOKEN：受限模型 (gemma/mistral/llama) 会失败。"
    echo "     请在 https://huggingface.co/settings/tokens 申请后设置 HF_TOKEN。"
  fi

  FAILED=()
  for mid in "${ALL_MODELS[@]}"; do
    echo
    echo "[hf] 下载 $mid -> $MODEL_DIR/$mid"
    if "$HF_BIN" download "$mid" \
        --local-dir "$MODEL_DIR/$mid" \
        --max-workers 4; then
      echo "[hf] 完成: $mid"
    else
      echo "[hf] 失败: $mid（受限模型请检查 HF_TOKEN；网络请检查代理）" >&2
      FAILED+=("$mid")
    fi
  done

  echo
  echo "----------------------------------------------"
  echo "模型下载结束。成功目录:"
  for mid in "${ALL_MODELS[@]}"; do
    [[ -d "$MODEL_DIR/$mid" ]] && echo "  $MODEL_DIR/$mid"
  done
  if [[ ${#FAILED[@]} -gt 0 ]]; then
    echo "失败: ${FAILED[*]}"
  fi

  cat <<EOF

注意: configs/*.yaml 里的 model_base_path 默认指向打包主机的绝对路径
      (/workspace/models)。在新环境中，请把各配置的
      model_base_path / model_name 指向:
        $MODEL_DIR
      或设置软链:  ln -s "$MODEL_DIR" /workspace/models
EOF
}

# ---- 汇总 ----------------------------------------------------------
print_summary() {
  echo
  echo "=============================================="
  echo " 重建完成"
  echo "=============================================="
  echo "项目目录: $PROJECT_DIR"
  [[ -x .venv/bin/python ]]       && echo "  .venv       OK ($(./.venv/bin/python -V 2>&1))"
  [[ -x .venv-infer/bin/python ]] && echo "  .venv-infer OK ($(./.venv-infer/bin/python -V 2>&1))"
  [[ -x .venv-train/bin/python ]] && echo "  .venv-train OK ($(./.venv-train/bin/python -V 2>&1))"
  [[ "$DOWNLOAD_MODELS" -eq 1 ]]  && echo "  模型目录:   $MODEL_DIR"
  echo
  echo "下一步: 编辑 configs/*.yaml 把模型路径指向本地，然后运行 pipeline:"
  echo "  python run.py --stages eval --dataset GSM8K_smoke"
}

build_venvs
download_models
print_summary
