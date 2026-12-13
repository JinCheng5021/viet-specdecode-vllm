#!/usr/bin/env bash
# Turn 1 GPU runner (Pilot Thinking + Step 1) for viet-specdecode-vllm on MV-DZ-A100-01.
# Usage examples:
#   CUDA_VISIBLE_DEVICES=0 bash configs/serving/run_turn1.sh --phase pilot
#   CUDA_VISIBLE_DEVICES=0 bash configs/serving/run_turn1.sh --phase step1 --math-thinking false
#   CUDA_VISIBLE_DEVICES=0 bash configs/serving/run_turn1.sh --phase step1 --math-thinking false --configs "eagle3 dspark"

set -euo pipefail

usage() {
  cat >&2 <<'EOF'
Usage:
  CUDA_VISIBLE_DEVICES=<0|1|2|3> bash configs/serving/run_turn1.sh \
    --phase <pilot|step1> \
    [--math-thinking <true|false>] \
    [--configs "base small06b eagle3 dflash dspark"] \
    [--port 8000] \
    [--force]
EOF
}

PHASE=""
MATH_THINKING=""
CONFIGS_STR="base small06b eagle3 dflash dspark"
PORT="8000"
FORCE="false"

while [ "$#" -gt 0 ]; do
  case "$1" in
    --phase)
      PHASE="${2:-}"
      shift 2
      ;;
    --math-thinking)
      MATH_THINKING="${2:-}"
      shift 2
      ;;
    --configs)
      CONFIGS_STR="${2:-}"
      shift 2
      ;;
    --port)
      PORT="${2:-}"
      shift 2
      ;;
    --force)
      FORCE="true"
      shift 1
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "ERROR: Unknown argument: $1" >&2
      usage
      exit 2
      ;;
  esac
done

case "${PHASE}" in
  pilot|step1) ;;
  *)
    echo "ERROR: --phase must be 'pilot' or 'step1', got '${PHASE}'." >&2
    usage
    exit 2
    ;;
esac

if [ "${PHASE}" = "step1" ]; then
  case "${MATH_THINKING}" in
    true|false) ;;
    *)
      echo "ERROR: --math-thinking <true|false> is required when --phase step1." >&2
      usage
      exit 2
      ;;
  esac
fi

: "${CUDA_VISIBLE_DEVICES:?Must set CUDA_VISIBLE_DEVICES=<0|1|2|3> before running!}"
case "${CUDA_VISIBLE_DEVICES}" in
  0) CPU_MASK="0-23" ;;
  1|2|3) CPU_MASK="24-47" ;;
  *)
    echo "ERROR: CUDA_VISIBLE_DEVICES must be a single GPU ID in {0,1,2,3}; got '${CUDA_VISIBLE_DEVICES}'." >&2
    exit 1
    ;;
esac

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

if [ ! -x "${REPO_ROOT}/.venv/bin/python" ]; then
  echo "ERROR: Missing .venv/bin/python at ${REPO_ROOT}/.venv/bin/python" >&2
  exit 1
fi

# shellcheck disable=SC1091
source "${REPO_ROOT}/.venv/bin/activate"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/env.sh"

PYTHON_BIN="${REPO_ROOT}/.venv/bin/python"
TARGET_MODEL="Qwen/Qwen3-8B"
BASE_URL="http://127.0.0.1:${PORT}"
MANIFEST_CSV="${REPO_ROOT}/results/run_manifest.csv"
VLLM_VERSION="$("${PYTHON_BIN}" -c "import vllm; print(vllm.__version__)")"

SERVER_PID=""
cleanup() {
  if [ -n "${SERVER_PID}" ] && kill -0 "${SERVER_PID}" 2>/dev/null; then
    echo "[run_turn1] Stopping vLLM server (PID=${SERVER_PID})..."
    kill -TERM "${SERVER_PID}" 2>/dev/null || true
    for _ in $(seq 1 20); do
      if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
        break
      fi
      sleep 1
    done
    if kill -0 "${SERVER_PID}" 2>/dev/null; then
      pkill -KILL -P "${SERVER_PID}" 2>/dev/null || true
      kill -KILL "${SERVER_PID}" 2>/dev/null || true
    fi
    wait "${SERVER_PID}" 2>/dev/null || true
    SERVER_PID=""
    sleep 2
  fi
}
trap cleanup EXIT INT TERM

get_drafter_meta() {
  local drafter="$1"
  case "${drafter}" in
    base)
      DRAFTER_K_MODE="k0"
      DRAFTER_NUM_SPEC="0"
      DRAFTER_MODEL_ID=""
      DRAFTER_SPEC_JSON=""
      ;;
    small06b)
      DRAFTER_K_MODE="k5"
      DRAFTER_NUM_SPEC="5"
      DRAFTER_MODEL_ID="Qwen/Qwen3-0.6B"
      DRAFTER_SPEC_JSON='{"method": "draft_model", "model": "Qwen/Qwen3-0.6B", "num_speculative_tokens": 5}'
      ;;
    eagle3)
      DRAFTER_K_MODE="k5"
      DRAFTER_NUM_SPEC="5"
      DRAFTER_MODEL_ID="deepseek-ai/eagle3_qwen3_8b_ttt7"
      DRAFTER_SPEC_JSON='{"method": "deepspec_eagle3", "model": "deepseek-ai/eagle3_qwen3_8b_ttt7", "num_speculative_tokens": 5}'
      ;;
    dflash)
      DRAFTER_K_MODE="k7"
      DRAFTER_NUM_SPEC="7"
      DRAFTER_MODEL_ID="deepseek-ai/dflash_qwen3_8b_block7"
      DRAFTER_SPEC_JSON='{"method": "dspark", "model": "deepseek-ai/dflash_qwen3_8b_block7", "num_speculative_tokens": 7}'
      ;;
    dspark)
      DRAFTER_K_MODE="k7"
      DRAFTER_NUM_SPEC="7"
      DRAFTER_MODEL_ID="deepseek-ai/dspark_qwen3_8b_block7"
      DRAFTER_SPEC_JSON='{"method": "dspark", "model": "deepseek-ai/dspark_qwen3_8b_block7", "num_speculative_tokens": 7}'
      ;;
    *)
      echo "ERROR: Unsupported drafter '${drafter}'. Expected one of: base small06b eagle3 dflash dspark." >&2
      exit 2
      ;;
  esac
}

wait_for_health() {
  local log_file="$1"
  local timeout_s=300
  local elapsed=0
  while [ "${elapsed}" -lt "${timeout_s}" ]; do
    if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
      echo "ERROR: vLLM server exited early. Last 40 log lines (${log_file}):" >&2
      tail -n 40 "${log_file}" >&2 || true
      return 1
    fi
    if "${PYTHON_BIN}" -c "import sys, httpx; r = httpx.get('${BASE_URL}/health', timeout=2.0, trust_env=False); sys.exit(0 if r.status_code == 200 else 1)" 2>/dev/null; then
      echo "[run_turn1] Server healthy after ${elapsed}s."
      return 0
    fi
    sleep 2
    elapsed=$((elapsed + 2))
  done
  echo "ERROR: Timed out (${timeout_s}s) waiting for ${BASE_URL}/health. Tail (${log_file}):" >&2
  tail -n 40 "${log_file}" >&2 || true
  return 1
}

start_server() {
  local drafter="$1"
  get_drafter_meta "${drafter}"
  local log_file="/tmp/vllm_turn1_${drafter}_p${PORT}.log"

  local cmd=(
    bash "${SCRIPT_DIR}/serve_wrapper.sh"
    vllm serve "${TARGET_MODEL}"
    --host 127.0.0.1
    --port "${PORT}"
    --generation-config vllm
    --disable-prefix-caching
    --gpu-memory-utilization 0.9
    --kv-cache-dtype auto
    --enable-per-request-metrics
  )
  if [ "${drafter}" != "base" ]; then
    cmd+=(
      --per-request-spec-decode-metrics summary
      --speculative-config "${DRAFTER_SPEC_JSON}"
    )
  fi

  echo "[run_turn1] Starting server for drafter=${drafter} (k=${DRAFTER_K_MODE}) | log=${log_file}"
  "${cmd[@]}" > "${log_file}" 2>&1 &
  SERVER_PID=$!
  wait_for_health "${log_file}"
}

build_phase_jobs() {
  local drafter="$1"
  get_drafter_meta "${drafter}"
  PHASE_JOBS=()
  if [ "${PHASE}" = "pilot" ]; then
    PHASE_JOBS+=(
      "bf16__${drafter}__${DRAFTER_K_MODE}__b1__ctxstd__cg__t0__pilot_math_think|pilot|data/frozen/pilot_vigsm8k_50.jsonl|pilot50|configs/prompts/math_thinking.yaml|2048|true|50|1"
      "bf16__${drafter}__${DRAFTER_K_MODE}__b1__ctxstd__cg__t0__pilot_math_nothink|pilot|data/frozen/pilot_vigsm8k_50.jsonl|pilot50|configs/prompts/math_cot.yaml|1024|false|50|1"
    )
  else
    local math_prompt="configs/prompts/math_cot.yaml"
    local math_max_tok="1024"
    if [ "${MATH_THINKING}" = "true" ]; then
      math_prompt="configs/prompts/math_thinking.yaml"
      math_max_tok="2048"
    fi
    PHASE_JOBS+=(
      "bf16__${drafter}__${DRAFTER_K_MODE}__b1__ctxstd__cg__t0__sum|step1|data/frozen/xlsum_vi_300.jsonl|full|configs/prompts/summarization.yaml|384|false|300|1"
      "bf16__${drafter}__${DRAFTER_K_MODE}__b1__ctxstd__cg__t0__math|step1|data/frozen/global_mgsm_vi_250.jsonl|full|${math_prompt}|${math_max_tok}|${MATH_THINKING}|250|1"
      "bf16__${drafter}__${DRAFTER_K_MODE}__b8__ctxstd__cg__t0__sum|step1|data/frozen/xlsum_vi_sweep64.jsonl|sweep64|configs/prompts/summarization.yaml|384|false|64|8"
      "bf16__${drafter}__${DRAFTER_K_MODE}__b8__ctxstd__cg__t0__math|step1|data/frozen/global_mgsm_vi_sweep64.jsonl|sweep64|${math_prompt}|${math_max_tok}|${MATH_THINKING}|64|8"
      "bf16__${drafter}__${DRAFTER_K_MODE}__b1__ctxstd__cg__t06__sum|step1|data/frozen/xlsum_vi_sweep64.jsonl|sweep64|configs/prompts/summarization.yaml|384|false|64|1"
      "bf16__${drafter}__${DRAFTER_K_MODE}__b1__ctxstd__cg__t06__math|step1|data/frozen/global_mgsm_vi_sweep64.jsonl|sweep64|${math_prompt}|${math_max_tok}|${MATH_THINKING}|64|1"
    )
  fi
}

pending_jobs_for_drafter() {
  local drafter="$1"
  build_phase_jobs "${drafter}"
  local pending=0
  local spec cid
  for spec in "${PHASE_JOBS[@]}"; do
    IFS='|' read -r cid _ <<< "${spec}"
    if [ "${FORCE}" = "true" ] || ! "${PYTHON_BIN}" -m benchmarks.manifest is-ok --config-id "${cid}" --manifest-csv "${MANIFEST_CSV}" --repo-root "${REPO_ROOT}"; then
      pending=$((pending + 1))
    fi
  done
  echo "${pending}"
}

run_single_job() {
  local drafter="$1"
  local spec="$2"
  get_drafter_meta "${drafter}"

  local cid step dataset_path dataset_scope prompt_cfg max_tokens enable_thinking expected_n batch_size
  IFS='|' read -r cid step dataset_path dataset_scope prompt_cfg max_tokens enable_thinking expected_n batch_size <<< "${spec}"
  local raw_rel="results/raw/${cid}.jsonl.gz"

  if [ "${FORCE}" != "true" ] && "${PYTHON_BIN}" -m benchmarks.manifest is-ok --config-id "${cid}" --manifest-csv "${MANIFEST_CSV}" --repo-root "${REPO_ROOT}"; then
    echo "[SKIP] ${cid} (already status=ok in ${MANIFEST_CSV})"
    return 0
  fi

  # For clean steady-state windows at B>=2 (or forced reruns), drop any stale partial raw output.
  if [ -f "${raw_rel}" ] && { [ "${FORCE}" = "true" ] || [ "${batch_size}" -ge 2 ]; }; then
    echo "[run_turn1] Removing stale ${raw_rel} before clean run..."
    rm -f "${raw_rel}"
  fi

  echo "======================================================================"
  echo "[RUN] ${cid} | scope=${dataset_scope} | max_tokens=${max_tokens} | think=${enable_thinking}"
  echo "======================================================================"

  set +e
  "${PYTHON_BIN}" -m benchmarks.run_bench \
    --config-id "${cid}" \
    --base-url "${BASE_URL}" \
    --model "${TARGET_MODEL}" \
    --dataset-path "${dataset_path}" \
    --dataset-scope "${dataset_scope}" \
    --prompt-config "${prompt_cfg}" \
    --max-tokens "${max_tokens}"
  local bench_rc=$?
  set -e

  local status_arg="auto"
  if [ "${bench_rc}" -ne 0 ]; then
    status_arg="failed"
  fi

  set +e
  "${PYTHON_BIN}" -m benchmarks.manifest upsert \
    --config-id "${cid}" \
    --step "${step}" \
    --dataset-scope "${dataset_scope}" \
    --target-model-id "${TARGET_MODEL}" \
    --draft-model-id "${DRAFTER_MODEL_ID}" \
    --num-spec-tokens "${DRAFTER_NUM_SPEC}" \
    --enable-thinking "${enable_thinking}" \
    --max-tokens "${max_tokens}" \
    --ignore-eos false \
    --per-req-metrics-enabled true \
    --gpu-id "${CUDA_VISIBLE_DEVICES}" \
    --cpu-mask "${CPU_MASK}" \
    --vllm-version "${VLLM_VERSION}" \
    --raw-path "${raw_rel}" \
    --expected-requests "${expected_n}" \
    --status "${status_arg}" \
    --manifest-csv "${MANIFEST_CSV}"
  local manifest_rc=$?
  set -e

  if [ "${bench_rc}" -ne 0 ] || [ "${manifest_rc}" -ne 0 ]; then
    echo "ERROR: Job failed for ${cid} (bench_rc=${bench_rc}, manifest_rc=${manifest_rc})." >&2
    return 1
  fi
}

read -r -a DRAFTERS <<< "${CONFIGS_STR}"
if [ "${#DRAFTERS[@]}" -eq 0 ]; then
  echo "ERROR: --configs list is empty." >&2
  exit 2
fi

# Validate all drafter names upfront before touching GPU
for d in "${DRAFTERS[@]}"; do
  get_drafter_meta "${d}"
done

echo "[run_turn1] Phase=${PHASE} | GPU=${CUDA_VISIBLE_DEVICES} (${CPU_MASK}) | vLLM=${VLLM_VERSION} | Configs=${DRAFTERS[*]}"

for drafter in "${DRAFTERS[@]}"; do
  pending="$(pending_jobs_for_drafter "${drafter}")"
  if [ "${pending}" -eq 0 ]; then
    echo "[SKIP] All ${PHASE} runs for drafter=${drafter} are already status=ok."
    continue
  fi

  start_server "${drafter}"
  build_phase_jobs "${drafter}"
  for job_spec in "${PHASE_JOBS[@]}"; do
    run_single_job "${drafter}" "${job_spec}"
  done
  cleanup
done

echo "[run_turn1] Validating manifest and raw outputs..."
"${PYTHON_BIN}" -m benchmarks.manifest validate \
  --manifest-csv "${MANIFEST_CSV}" \
  --summary-csv "${REPO_ROOT}/results/system_summary.csv" \
  --repo-root "${REPO_ROOT}"

echo "[run_turn1] Completed phase=${PHASE} cleanly."
