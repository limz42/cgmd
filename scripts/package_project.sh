#!/usr/bin/env bash
# =====================================================================
# package_project.sh — 打包本项目
# ---------------------------------------------------------------------
# 打包内容（包含）:
#   - 代码               所有 .py / .sh / configs 等
#   - 依赖的输入数据集   data-generate/data/{all,input,test,format}
#                        data-generate/fusion/data/{all,input,format,fewshot}
#                        train/data/input   eval/data   eval/context_test/{data,format}
#                        eval/grammars
#   - 文档               README / docs/ / meta/ / .journal/ 及所有 *.md
#   - 隐藏文件           .git(含子项目 .git) .gitignore .ignore .python-version
#                        .open-mem .slim 等（.venv* 除外）
#
# 明确排除项（按目录名在任意深度匹配，自动覆盖嵌套情况）:
#   - LoRA 适配器        train/adapters/  train/lora/  workspace/backup_adapters_3task/
#   - 生成 / 中间 / batch 数据  任何名为 output/ results/ recalculated/
#                              batches/ checkpoints/ cache/ bak/ bugbak/ 的目录
#   - 临时工作数据       workspace/  各级 logs/  test_results/
#   - 运行环境（重建）   .venv*  （由 rebuild_env.sh 重建）
#   - Python 缓存        __pycache__ *.pyc .pytest_cache .mypy_cache .ruff_cache
#
# 排除策略说明: 用「目录名」而非「完整路径」匹配，这样嵌套的生成目录
#   (如 data-generate/fusion/data/output/、eval/context_test/results/)
#   都会被自动捕获，无需逐个罗列。输入类目录名 (all/input/format/data/test)
#   不会被触及。
#
# 流程: rsync(按排除规则) 暂存目录 -> 写入 PACKAGE_MANIFEST.md -> tar.gz 归档
# 默认 dry-run 预览，加 --execute 才真正打包。
# =====================================================================
set -euo pipefail

SOURCE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROJECT_NAME="$(basename "$SOURCE_DIR")"

# ---- 可配置参数 -----------------------------------------------------
OUTPUT=""          # 归档输出路径；默认 pkg/${PROJECT_NAME}-<时间戳>.tar.gz
STAGING=""         # 暂存目录；默认 $(mktemp -d)
CLEAN_STAGING=1    # 打包后是否删除暂存目录
EXECUTE=0          # 0=dry-run 预览, 1=真正打包
WITH_ADAPTERS=0    # 1=额外打包 train/adapters/{model}/{dataset}/multi_task/final

# ---- rsync 排除规则 ------------------------------------------------
EXCLUDES=(
  # Python / 编辑器缓存（任意深度）
  --exclude='__pycache__/'
  --exclude='*.pyc'
  --exclude='.pytest_cache/'
  --exclude='.mypy_cache/'
  --exclude='.ruff_cache/'
  --exclude='.DS_Store'

  # 运行环境：由 rebuild_env.sh 重建，一律不打包（.venv / .venv-infer / .venv-train / .venv-hf ...）
  --exclude='.venv*/'

  # LoRA 适配器（训练产物 / 外部适配器）
  --exclude='train/adapters/'
  --exclude='train/lora/'
  --exclude='workspace/backup_adapters_3task/'

  # 生成 / 中间 / batch 数据：按目录名在任意深度匹配
  --exclude='output/'          # data-generate/data/output, fusion/data/output, train/data/output ...
  --exclude='results/'         # eval/results, eval/context_test/results, 顶层 results ...
  --exclude='recalculated/'    # eval/context_test/recalculated
  --exclude='batches/'         # data-generate 的中间 batch
  --exclude='checkpoints/'     # 各 results 下的 checkpoints
  --exclude='cache/'           # train/data/cache (HF arrow 缓存)
  --exclude='bak/'
  --exclude='bugbak/'

  # 临时工作数据
  --exclude='workspace/'       # 临时工作 / 备份 / 临时配置
  --exclude='logs/'            # 各级 logs/（含 fusion/logs, context_test/logs）
  --exclude='test_results/'

  # 归档输出目录（默认 pkg/，避免把生成的 tar.gz 递归打进包里）
  --exclude='pkg/'
)

usage() {
  cat <<'EOF'
Usage: scripts/package_project.sh [--execute] [选项]

把本项目打包成一个 tar.gz 归档。默认 dry-run 预览，加 --execute 真正打包。

包含: 代码、依赖输入数据集、文档、隐藏文件(.git/.open-mem/.journal 等)。
排除: LoRA 适配器、生成/中间/batch 数据(output/results/recalculated/batches/
      checkpoints/cache)、临时工作数据(workspace/logs)、运行环境(.venv*)。

选项:
  -e, --execute          真正执行打包（默认仅 dry-run 预览）
  -o, --output PATH      归档输出路径 (默认: pkg/<项目名>-<时间戳>.tar.gz)
  -s, --staging PATH     自定义暂存目录 (默认: 自动 mktemp -d)
      --with-adapters    额外打包训练好的 LoRA 适配器
                         train/adapters/{model}/{dataset}/multi_task/final
                         (其余适配器如 scheme*/、其它 train_mode 仍排除；文件名加 -adapters)
      --no-clean         打包后保留暂存目录（便于检查）
  -h, --help             显示本帮助

示例:
  scripts/package_project.sh                        # 预览将要打包的内容
  scripts/package_project.sh --execute              # 真正打包到 pkg/
  scripts/package_project.sh -e --with-adapters     # 打包含适配器版本
  scripts/package_project.sh -e -o /tmp/pkg.tgz     # 指定输出路径
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -e|--execute)      EXECUTE=1; shift ;;
    -o|--output)       OUTPUT="${2:?--output 需要一个路径}"; shift 2 ;;
    -s|--staging)      STAGING="${2:?--staging 需要一个目录}"; shift 2 ;;
    --with-adapters)   WITH_ADAPTERS=1; shift ;;
    --no-clean)        CLEAN_STAGING=0; shift ;;
    -h|--help)         usage; exit 0 ;;
    *) echo "未知参数: $1" >&2; usage >&2; exit 2 ;;
  esac
done

command -v rsync >/dev/null || { echo "需要 rsync，请先安装。" >&2; exit 1; }
command -v tar    >/dev/null || { echo "需要 tar，请先安装。" >&2; exit 1; }

if [[ "$EXECUTE" -eq 1 ]]; then
  # ---- 真正打包 ----
  STAGING="${STAGING:-$(mktemp -d -t "${PROJECT_NAME}-pkg-XXXXXX")}"
  mkdir -p "$STAGING"
  case "$STAGING" in
    "$SOURCE_DIR"|"$SOURCE_DIR"/*) echo "拒绝：暂存目录位于源项目树内: $STAGING" >&2; exit 1 ;;
  esac

  TS="$(date +%Y%m%d-%H%M%S)"
  SUFFIX=""
  [[ "$WITH_ADAPTERS" -eq 1 ]] && SUFFIX="-adapters"
  OUTPUT="${OUTPUT:-$SOURCE_DIR/pkg/${PROJECT_NAME}-${TS}${SUFFIX}.tar.gz}"
  OUTPUT_ABS="$(cd "$(dirname "$OUTPUT")" 2>/dev/null && pwd)/$(basename "$OUTPUT")"
  case "$OUTPUT_ABS" in
    "$SOURCE_DIR"/pkg/*) : ;;                       # 允许输出到项目内 pkg/ 目录
    "$SOURCE_DIR"|"$SOURCE_DIR"/*) echo "拒绝：归档输出位于源项目树内(仅 pkg/ 例外): $OUTPUT" >&2; exit 1 ;;
  esac
  mkdir -p "$(dirname "$OUTPUT_ABS")"

  echo "==> rsync 源 -> 暂存目录 (应用排除规则)"
  echo "    源:   $SOURCE_DIR/"
  echo "    暂存: $STAGING/"
  rsync -a --info=stats2,name0 "${EXCLUDES[@]}" "$SOURCE_DIR/" "$STAGING/"

  # 可选: 追加训练好的 LoRA 适配器 (主 rsync 已排除 train/adapters/，这里按需放回 final)
  ADAPTER_COUNT=0
  if [[ "$WITH_ADAPTERS" -eq 1 ]]; then
    echo
    echo "==> 追加 multi_task/final 适配器 (train/adapters/{model}/{dataset}/multi_task/final)"
    shopt -s nullglob
    FINAL_DIRS=( "$SOURCE_DIR"/train/adapters/*/*/multi_task/final )
    shopt -u nullglob
    if [[ ${#FINAL_DIRS[@]} -eq 0 ]]; then
      echo "    警告: 未找到任何 multi_task/final 适配器目录" >&2
    else
      for fd in "${FINAL_DIRS[@]}"; do
        rel="${fd#$SOURCE_DIR/}"
        mkdir -p "$STAGING/$rel"
        rsync -a "$fd/" "$STAGING/$rel/"
      done
      ADAPTER_COUNT=${#FINAL_DIRS[@]}
      echo "    已加入 ${ADAPTER_COUNT} 个适配器"
    fi
  fi

  # 写入清单文件，记录打包策略与时间，方便接收方核对
  MANIFEST="$STAGING/PACKAGE_MANIFEST.md"
  {
    echo "# Package manifest — $PROJECT_NAME"
    echo
    echo "- 打包时间: $(date '+%Y-%m-%d %H:%M:%S')"
    echo "- 打包主机: $(hostname)"
    GEN_CMD="scripts/package_project.sh --execute"
    [[ "$WITH_ADAPTERS" -eq 1 ]] && GEN_CMD="$GEN_CMD --with-adapters"
    echo "- 生成命令: \`$GEN_CMD\`"
    if [[ "$WITH_ADAPTERS" -eq 1 ]]; then
      echo "- 变体: 含 LoRA 适配器 (multi_task/final, ${ADAPTER_COUNT} 个)"
    fi
    echo
    echo "## 包含"
    echo "- 代码、配置、文档 (README / docs/ / meta/ / *.md)"
    echo "- 依赖的输入数据集: data-generate/data/{all,input,test,format},"
    echo "  data-generate/fusion/data/{all,input,format,fewshot}, train/data/input,"
    echo "  eval/data, eval/context_test/{data,format}, eval/grammars"
    echo "- 隐藏文件: .git(含子项目 .git) .gitignore .ignore .python-version .open-mem .slim .journal"
    echo
    echo "## 排除"
    if [[ "$WITH_ADAPTERS" -eq 1 ]]; then
      echo "- LoRA 适配器(部分保留): 仅 train/adapters/{model}/{dataset}/multi_task/final 被打包"
      echo "  仍排除: train/lora, workspace/backup_adapters, train/adapters 下的 scheme*/ 与其它 train_mode"
    else
      echo "- LoRA 适配器: train/adapters, train/lora, workspace/backup_adapters_3task"
    fi
    echo "- 生成/中间/batch 数据: 任何名为 output/ results/ recalculated/ batches/"
    echo "  checkpoints/ cache/ bak/ bugbak/ 的目录（含嵌套）"
    echo "- 临时工作数据: workspace, 各级 logs/, test_results"
    echo "- 运行环境 (.venv*) —— 用 scripts/rebuild_env.sh 重建"
    echo "- Python 缓存 (__pycache__, *.pyc, .*_cache)"
    echo
    echo "## 重建环境"
    echo "在新环境中解压后执行:"
    echo "\`\`\`bash"
    echo "tar xzf ${PROJECT_NAME}-*.tar.gz"
    echo "cd ${PROJECT_NAME}-*/"
    echo "bash scripts/rebuild_env.sh --venvs all --models"
    echo "\`\`\`"
  } > "$MANIFEST"

  echo
  echo "==> 生成 tar.gz 归档"
  echo "    输出: $OUTPUT"
  mkdir -p "$(dirname "$OUTPUT")"
  tar -czf "$OUTPUT" -C "$STAGING" .

  ARCHIVE_SIZE="$(du -h "$OUTPUT" | cut -f1)"
  if [[ "$CLEAN_STAGING" -eq 1 ]]; then
    echo "==> 清理暂存目录"
    rm -rf "$STAGING"
  else
    echo "==> 保留暂存目录 (--no-clean): $STAGING"
  fi

  echo
  echo "打包完成。"
  echo "  归档: $OUTPUT"
  echo "  大小: $ARCHIVE_SIZE"
  echo "  清单: PACKAGE_MANIFEST.md (位于归档内)"
else
  # ---- dry-run 预览 ----
  STAGING="${STAGING:-$(mktemp -d -t "${PROJECT_NAME}-dry-XXXXXX")}"
  echo "==> dry-run 预览（不会写入任何文件）"
  echo "    源:   $SOURCE_DIR/"
  echo "    目标: $STAGING/  (仅预览，结束后自动删除)"
  echo
  echo "排除规则 (按目录名在任意深度匹配):"
  printf '  %s\n' "${EXCLUDES[@]}"
  echo
  echo "预计打包文件数与体积:"
  echo "----------------------------------------------------------------"
  rsync -a --dry-run --stats "${EXCLUDES[@]}" "$SOURCE_DIR/" "$STAGING/" \
    | awk '/^Number of regular files transferred/ {f=$NF}
           /^Total file size:/            {s=$4}
           /^Total transferred file size:/{t=$5}
           END{ gsub(/,/,"",f); gsub(/,/,"",s); gsub(/,/,"",t);
                if(f+0)printf "  文件数: %\047d\n", f;
                if(s+0)printf "  原始大小: %.1f MB\n", s/1048576;
                if(t+0)printf "  打包大小: %.1f MB\n", t/1048576 }'
  if [[ "$WITH_ADAPTERS" -eq 1 ]]; then
    shopt -s nullglob
    FINAL_DIRS=( "$SOURCE_DIR"/train/adapters/*/*/multi_task/final )
    shopt -u nullglob
    n=${#FINAL_DIRS[@]}
    if [[ $n -gt 0 ]]; then
      asize=$(du -sb "${FINAL_DIRS[@]}" 2>/dev/null | awk '{s+=$1} END{printf "%.0f", s}')
      printf "  + 适配器: %d 个 multi_task/final (%s)\n" "$n" \
        "$(numfmt --to=iec --suffix=B "$asize" 2>/dev/null || echo "${asize}B")"
    else
      echo "  + 适配器: 未找到 multi_task/final 目录"
    fi
  fi
  echo "----------------------------------------------------------------"
  rm -rf "$STAGING"
  echo
  echo "这是预览。确认无误后执行:"
  [[ "$WITH_ADAPTERS" -eq 1 ]] && echo "  scripts/package_project.sh --execute --with-adapters" \
                              || echo "  scripts/package_project.sh --execute"
fi
