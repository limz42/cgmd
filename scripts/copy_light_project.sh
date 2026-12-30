#!/usr/bin/env bash
set -euo pipefail

SOURCE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET_DIR="/workspace/gpt-ddst"

DRY_RUN=1
DELETE_EXTRA=0

usage() {
  cat <<'EOF'
Usage: scripts/copy_light_project.sh [--execute] [--delete] [--target DIR]

Copy this project to /workspace/gpt-ddst while excluding
large generated batches and adapter/checkpoint artifacts.

Options:
  --execute     Perform the copy. Without this flag, rsync runs in dry-run mode.
  --delete      Delete files in the target that are not present in the filtered source.
                This only takes effect with --execute.
  --target DIR  Override the default target directory.
  -h, --help    Show this help message.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --execute)
      DRY_RUN=0
      shift
      ;;
    --delete)
      DELETE_EXTRA=1
      shift
      ;;
    --target)
      TARGET_DIR="${2:?--target requires a directory}"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ "$TARGET_DIR" == "$SOURCE_DIR" || "$TARGET_DIR" == "$SOURCE_DIR"/* ]]; then
  echo "Refusing to copy into the source tree: $TARGET_DIR" >&2
  exit 1
fi

RSYNC_ARGS=(
  -a
  --human-readable
  --stats
  --info=stats2,name0
  --exclude='**/__pycache__/'
  --exclude='**/.pytest_cache/'
  --exclude='**/.mypy_cache/'
  --exclude='**/.ruff_cache/'
  --exclude='**/*.pyc'

  # Generated batch outputs are the largest data-generate artifacts.
  --exclude='data-generate/data/output/**/batches/'
  --exclude='data-generate/data/output/**/bak/'
  --exclude='data-generate/fusion/logs/'

  # Adapter and checkpoint artifacts dominate train/workspace/eval size.
  --exclude='train/adapters/'
  --exclude='train/lora/'
  --exclude='workspace/backup_adapters_3task/'
  --exclude='eval/context_test/results/**/checkpoints/'
  --exclude='eval/results/**/checkpoints/'
)

if [[ "$DRY_RUN" -eq 1 ]]; then
  RSYNC_ARGS+=(--dry-run)
fi

if [[ "$DELETE_EXTRA" -eq 1 ]]; then
  RSYNC_ARGS+=(--delete)
fi

mkdir -p "$TARGET_DIR"

echo "Source: $SOURCE_DIR/"
echo "Target: $TARGET_DIR/"
if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "Mode: dry-run preview. Re-run with --execute to copy."
else
  echo "Mode: execute copy."
fi
if [[ "$DELETE_EXTRA" -eq 1 ]]; then
  echo "Delete extra target files: enabled"
else
  echo "Delete extra target files: disabled"
fi
echo

rsync "${RSYNC_ARGS[@]}" "$SOURCE_DIR/" "$TARGET_DIR/"
