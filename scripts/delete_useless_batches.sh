#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BATCH_ROOT="$REPO_DIR/data-generate/data/output"
DRY_RUN=1

usage() {
  cat <<'EOF'
Usage: scripts/delete_useless_batches.sh [--execute]

Delete large generated batch directories under:
  data-generate/data/output/**/batches

Default mode is dry-run: it prints the directories and estimated space without
deleting anything. Pass --execute to remove them.

Options:
  --execute   Actually delete the matched batch directories.
  -h, --help  Show this help message.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --execute)
      DRY_RUN=0
      shift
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

if [[ ! -d "$BATCH_ROOT" ]]; then
  echo "Batch root does not exist: $BATCH_ROOT" >&2
  exit 1
fi

mapfile -d '' BATCH_DIRS < <(find "$BATCH_ROOT" -type d -name batches -print0 | sort -z)

if [[ "${#BATCH_DIRS[@]}" -eq 0 ]]; then
  echo "No batch directories found under: $BATCH_ROOT"
  exit 0
fi

echo "Batch root: $BATCH_ROOT"
if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "Mode: dry-run preview. Re-run with --execute to delete."
else
  echo "Mode: execute delete."
fi
echo

echo "Matched batch directories:"
du -sh "${BATCH_DIRS[@]}" | sort -hr
echo
du -sch "${BATCH_DIRS[@]}" | tail -n 1

if [[ "$DRY_RUN" -eq 1 ]]; then
  exit 0
fi

for dir in "${BATCH_DIRS[@]}"; do
  if [[ "$dir" != "$BATCH_ROOT"/*/batches ]]; then
    echo "Refusing unexpected path: $dir" >&2
    exit 1
  fi
done

echo
echo "Deleting ${#BATCH_DIRS[@]} batch directories..."
for dir in "${BATCH_DIRS[@]}"; do
  rm -rf -- "$dir"
done

echo "Done."
