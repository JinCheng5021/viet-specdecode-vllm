#!/usr/bin/env bash
set -euo pipefail

: "${CUDA_VISIBLE_DEVICES:?Phai dat CUDA_VISIBLE_DEVICES=<0|1|2|3> truoc khi chay!}"

case "${CUDA_VISIBLE_DEVICES}" in
  0)
    CPU_MASK="0-23"
    ;;
  1|2|3)
    CPU_MASK="24-47"
    ;;
  *)
    echo "ERROR: Chi chap nhan dung 1 GPU id trong {0,1,2,3}, nhan duoc: '${CUDA_VISIBLE_DEVICES}'" >&2
    exit 1
    ;;
esac

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

source "${REPO_ROOT}/.venv/bin/activate"
source "${SCRIPT_DIR}/env.sh"

echo "[serve_wrapper] GPU=${CUDA_VISIBLE_DEVICES} | CPU_MASK=${CPU_MASK} | HF_HOME=${HF_HOME}"
exec taskset -c "${CPU_MASK}" "$@"
