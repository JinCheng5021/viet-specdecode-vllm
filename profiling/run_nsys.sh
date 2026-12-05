#!/usr/bin/env bash
# Wrapper to capture NVIDIA Nsight Systems traces for vllm serve on MV-DZ-A100-01.
# Usage:
#   CUDA_VISIBLE_DEVICES=0 bash profiling/run_nsys.sh <output_name> <model_id> [vllm_serve_flags...]
# Optional environment overrides:
#   GRAPH_MODE=node|graph (default: node — locked after Lượt 0 Mục 5 +0.51% delta)
#   DELAY_ITERS=10        (default: 10)
#   MAX_ITERS=40          (default: 40)
#   GPU_METRICS_SET=ga100 (default: ga100)
#   OUT_DIR=...           (default: profiling/raw_traces)

set -euo pipefail

if [ "$#" -lt 2 ]; then
  echo "Usage: CUDA_VISIBLE_DEVICES=<0|1|2|3> $0 <output_name> <model_id> [vllm_serve_flags...]" >&2
  exit 2
fi

OUTPUT_NAME="$1"
shift

case "${CUDA_VISIBLE_DEVICES:-}" in
  0)
    CPU_MASK="0-23"
    ;;
  1|2|3)
    CPU_MASK="24-47"
    ;;
  *)
    echo "ERROR: CUDA_VISIBLE_DEVICES must be a single GPU ID (0, 1, 2, or 3); got '${CUDA_VISIBLE_DEVICES:-unset}'." >&2
    exit 1
    ;;
esac

GRAPH_MODE="${GRAPH_MODE:-node}"
case "${GRAPH_MODE}" in
  node|graph) ;;
  *)
    echo "ERROR: GRAPH_MODE must be 'node' or 'graph'; got '${GRAPH_MODE}'." >&2
    exit 1
    ;;
esac

DELAY_ITERS="${DELAY_ITERS:-10}"
MAX_ITERS="${MAX_ITERS:-40}"
GPU_METRICS_SET="${GPU_METRICS_SET:-ga100}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/profiling/raw_traces}"

if [ -f "${REPO_ROOT}/configs/serving/env.sh" ]; then
  # shellcheck disable=SC1091
  source "${REPO_ROOT}/configs/serving/env.sh"
fi

export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_NVTX_SCOPES_FOR_PROFILING=1

mkdir -p "${OUT_DIR}"

PROFILER_CFG="{\"profiler\": \"cuda\", \"delay_iterations\": ${DELAY_ITERS}, \"max_iterations\": ${MAX_ITERS}}"

echo "[run_nsys] GPU=${CUDA_VISIBLE_DEVICES} CPU_MASK=${CPU_MASK} GRAPH_MODE=${GRAPH_MODE} OUT=${OUT_DIR}/${OUTPUT_NAME}.nsys-rep"

exec taskset -c "${CPU_MASK}" nsys profile \
  --trace=cuda,nvtx,osrt \
  --trace-fork-before-exec=true \
  --cuda-graph-trace="${GRAPH_MODE}" \
  --sample=none \
  --cpuctxsw=none \
  --gpu-metrics-devices=cuda-visible \
  --gpu-metrics-set="${GPU_METRICS_SET}" \
  --capture-range=cudaProfilerApi \
  --capture-range-end=stop \
  --force-overwrite=true \
  -o "${OUT_DIR}/${OUTPUT_NAME}" \
  -- \
  vllm serve "$@" \
    --profiler-config "${PROFILER_CFG}"
