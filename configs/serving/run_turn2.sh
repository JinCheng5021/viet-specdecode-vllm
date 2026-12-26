#!/usr/bin/env bash
# Turn 2 GPU runner (Step 2 Optimization + EN Control) for viet-specdecode-vllm on MV-DZ-A100-01.
# Locked decisions:
#   - 2 drafters carried from Step 1: dspark (k7, parallel/block) + small06b (k5, AR)
#   - eagle3 included ONLY in session2_en_ctrl (paired EN vs VI control)
#   - All drafters stay BF16 (no quantized drafter)
#   - Math always uses enable_thinking=true, max_tokens=2048 (math_thinking.yaml / math_thinking_en.yaml)
#   - Sum always uses enable_thinking=false, max_tokens=384 (summarization.yaml)
#   - DSpark k7triton & adapt both pass --attention-backend TRITON_ATTN for paired comparison
#
# Usage examples:
#   bash configs/serving/run_turn2.sh --phase session1_quant --dry-run
#   CUDA_VISIBLE_DEVICES=0 bash configs/serving/run_turn2.sh --phase session1_quant
#   CUDA_VISIBLE_DEVICES=0 bash configs/serving/run_turn2.sh --phase session2_batch_k --groups "bf16__dspark__k7triton bf16__dspark__adapt"
#   CUDA_VISIBLE_DEVICES=0 bash configs/serving/run_turn2.sh --phase session2_cg_ctx
#   CUDA_VISIBLE_DEVICES=0 bash configs/serving/run_turn2.sh --phase session2_en_ctrl

set -euo pipefail

usage() {
  cat >&2 <<'EOF'
Usage:
  [CUDA_VISIBLE_DEVICES=<0|1|2|3>] bash configs/serving/run_turn2.sh \
    --phase <session1_quant|session2_batch_k|session2_cg_ctx|session2_en_ctrl> \
    [--groups "group1 group2"] \
    [--port 8000] \
    [--force] \
    [--dry-run]
EOF
}

PHASE=""
GROUPS_STR=""
PORT="8000"
FORCE="false"
DRY_RUN="false"

while [ "$#" -gt 0 ]; do
  case "$1" in
    --phase)
      PHASE="${2:-}"
      shift 2
      ;;
    --groups)
      GROUPS_STR="${2:-}"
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
    --dry-run)
      DRY_RUN="true"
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
  session1_quant|session2_batch_k|session2_cg_ctx|session2_en_ctrl) ;;
  *)
    echo "ERROR: --phase must be one of session1_quant|session2_batch_k|session2_cg_ctx|session2_en_ctrl; got '${PHASE}'." >&2
    usage
    exit 2
    ;;
esac

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

resolve_target_model() {
  local quant="$1"
  case "${quant}" in
    bf16) TARGET_MODEL_ID="Qwen/Qwen3-8B" ;;
    w4a16) TARGET_MODEL_ID="RedHatAI/Qwen3-8B-quantized.w4a16" ;;
    w8a8) TARGET_MODEL_ID="nytopop/Qwen3-8B.w8a8" ;;
    *)
      echo "ERROR: Unsupported target_quant '${quant}'." >&2
      exit 2
      ;;
  esac
}

resolve_group_meta() {
  local group="$1"
  GRP_QUANT=""
  GRP_DRAFTER=""
  GRP_K_MODE=""
  GRP_CG="cg"
  GRP_ATTN_BACKEND=""
  GRP_NUM_SPEC="0"
  GRP_DRAFT_MODEL_ID=""
  GRP_SPEC_JSON=""

  case "${group}" in
    w4a16__base__k0)
      GRP_QUANT="w4a16"; GRP_DRAFTER="base"; GRP_K_MODE="k0" ;;
    w4a16__dspark__k7)
      GRP_QUANT="w4a16"; GRP_DRAFTER="dspark"; GRP_K_MODE="k7" ;;
    w4a16__small06b__k5)
      GRP_QUANT="w4a16"; GRP_DRAFTER="small06b"; GRP_K_MODE="k5" ;;
    w8a8__base__k0)
      GRP_QUANT="w8a8"; GRP_DRAFTER="base"; GRP_K_MODE="k0" ;;
    w8a8__dspark__k7)
      GRP_QUANT="w8a8"; GRP_DRAFTER="dspark"; GRP_K_MODE="k7" ;;
    w8a8__small06b__k5)
      GRP_QUANT="w8a8"; GRP_DRAFTER="small06b"; GRP_K_MODE="k5" ;;
    bf16__base__k0|bf16__base__k0__ctx|bf16__base__k0__en)
      GRP_QUANT="bf16"; GRP_DRAFTER="base"; GRP_K_MODE="k0" ;;
    bf16__small06b__k5|bf16__small06b__k5__ctx|bf16__small06b__k5__en)
      GRP_QUANT="bf16"; GRP_DRAFTER="small06b"; GRP_K_MODE="k5" ;;
    bf16__small06b__k3)
      GRP_QUANT="bf16"; GRP_DRAFTER="small06b"; GRP_K_MODE="k3" ;;
    bf16__small06b__k7)
      GRP_QUANT="bf16"; GRP_DRAFTER="small06b"; GRP_K_MODE="k7" ;;
    bf16__dspark__k7|bf16__dspark__k7__ctx|bf16__dspark__k7__en)
      GRP_QUANT="bf16"; GRP_DRAFTER="dspark"; GRP_K_MODE="k7" ;;
    bf16__dspark__k3)
      GRP_QUANT="bf16"; GRP_DRAFTER="dspark"; GRP_K_MODE="k3" ;;
    bf16__dspark__k5)
      GRP_QUANT="bf16"; GRP_DRAFTER="dspark"; GRP_K_MODE="k5" ;;
    bf16__dspark__k7triton)
      GRP_QUANT="bf16"; GRP_DRAFTER="dspark"; GRP_K_MODE="k7triton"; GRP_ATTN_BACKEND="TRITON_ATTN" ;;
    bf16__dspark__adapt)
      GRP_QUANT="bf16"; GRP_DRAFTER="dspark"; GRP_K_MODE="adapt"; GRP_ATTN_BACKEND="TRITON_ATTN" ;;
    bf16__base__k0__eager)
      GRP_QUANT="bf16"; GRP_DRAFTER="base"; GRP_K_MODE="k0"; GRP_CG="eager" ;;
    bf16__small06b__k5__eager)
      GRP_QUANT="bf16"; GRP_DRAFTER="small06b"; GRP_K_MODE="k5"; GRP_CG="eager" ;;
    bf16__dspark__k7__eager)
      GRP_QUANT="bf16"; GRP_DRAFTER="dspark"; GRP_K_MODE="k7"; GRP_CG="eager" ;;
    bf16__eagle3__k5__en)
      GRP_QUANT="bf16"; GRP_DRAFTER="eagle3"; GRP_K_MODE="k5" ;;
    *)
      echo "ERROR: Unsupported server group '${group}'." >&2
      exit 2
      ;;
  esac

  resolve_target_model "${GRP_QUANT}"

  case "${GRP_DRAFTER}" in
    base)
      GRP_NUM_SPEC="0"
      GRP_DRAFT_MODEL_ID=""
      GRP_SPEC_JSON=""
      ;;
    small06b)
      GRP_DRAFT_MODEL_ID="Qwen/Qwen3-0.6B"
      case "${GRP_K_MODE}" in
        k3) GRP_NUM_SPEC="3" ;;
        k5) GRP_NUM_SPEC="5" ;;
        k7) GRP_NUM_SPEC="7" ;;
        *)
          echo "ERROR: Unsupported k_mode '${GRP_K_MODE}' for small06b." >&2
          exit 2
          ;;
      esac
      GRP_SPEC_JSON="{\"method\": \"draft_model\", \"model\": \"${GRP_DRAFT_MODEL_ID}\", \"num_speculative_tokens\": ${GRP_NUM_SPEC}}"
      ;;
    dspark)
      GRP_DRAFT_MODEL_ID="deepseek-ai/dspark_qwen3_8b_block7"
      case "${GRP_K_MODE}" in
        k3) GRP_NUM_SPEC="3" ;;
        k5) GRP_NUM_SPEC="5" ;;
        k7|k7triton) GRP_NUM_SPEC="7" ;;
        adapt) GRP_NUM_SPEC="7" ;;
        *)
          echo "ERROR: Unsupported k_mode '${GRP_K_MODE}' for dspark." >&2
          exit 2
          ;;
      esac
      if [ "${GRP_K_MODE}" = "adapt" ]; then
        GRP_SPEC_JSON="{\"method\": \"dspark\", \"model\": \"${GRP_DRAFT_MODEL_ID}\", \"num_speculative_tokens\": ${GRP_NUM_SPEC}, \"enable_adaptive_verification\": true}"
      else
        GRP_SPEC_JSON="{\"method\": \"dspark\", \"model\": \"${GRP_DRAFT_MODEL_ID}\", \"num_speculative_tokens\": ${GRP_NUM_SPEC}}"
      fi
      ;;
    eagle3)
      GRP_DRAFT_MODEL_ID="deepseek-ai/eagle3_qwen3_8b_ttt7"
      GRP_NUM_SPEC="5"
      GRP_SPEC_JSON="{\"method\": \"deepspec_eagle3\", \"model\": \"${GRP_DRAFT_MODEL_ID}\", \"num_speculative_tokens\": 5}"
      ;;
    *)
      echo "ERROR: Unsupported drafter '${GRP_DRAFTER}'." >&2
      exit 2
      ;;
  esac
}

default_groups_for_phase() {
  case "${PHASE}" in
    session1_quant)
      DEFAULT_GROUPS=(
        w4a16__base__k0
        w4a16__dspark__k7
        w4a16__small06b__k5
        w8a8__base__k0
        w8a8__dspark__k7
        w8a8__small06b__k5
      )
      ;;
    session2_batch_k)
      DEFAULT_GROUPS=(
        bf16__base__k0
        bf16__small06b__k5
        bf16__small06b__k3
        bf16__small06b__k7
        bf16__dspark__k7
        bf16__dspark__k3
        bf16__dspark__k5
        bf16__dspark__k7triton
        bf16__dspark__adapt
      )
      ;;
    session2_cg_ctx)
      DEFAULT_GROUPS=(
        bf16__base__k0__eager
        bf16__small06b__k5__eager
        bf16__dspark__k7__eager
        bf16__base__k0__ctx
        bf16__small06b__k5__ctx
        bf16__dspark__k7__ctx
      )
      ;;
    session2_en_ctrl)
      DEFAULT_GROUPS=(
        bf16__base__k0__en
        bf16__small06b__k5__en
        bf16__eagle3__k5__en
        bf16__dspark__k7__en
      )
      ;;
  esac
}

append_sweep64_pair() {
  local step="$1"
  local b="$2"
  local expected_n=64
  if [ "${b}" -eq 32 ]; then
    expected_n=128
  fi
  GROUP_JOBS+=(
    "${GRP_QUANT}__${GRP_DRAFTER}__${GRP_K_MODE}__b${b}__ctxstd__${GRP_CG}__t0__sum|${step}|data/frozen/xlsum_vi_sweep64.jsonl|sweep64|configs/prompts/summarization.yaml|384|false|false|${expected_n}|${b}"
    "${GRP_QUANT}__${GRP_DRAFTER}__${GRP_K_MODE}__b${b}__ctxstd__${GRP_CG}__t0__math|${step}|data/frozen/global_mgsm_vi_sweep64.jsonl|sweep64|configs/prompts/math_thinking.yaml|2048|true|false|${expected_n}|${b}"
  )
}

build_group_jobs() {
  local group="$1"
  resolve_group_meta "${group}"
  GROUP_JOBS=()

  case "${PHASE}" in
    session1_quant)
      if [ "${GRP_DRAFTER}" = "dspark" ]; then
        GROUP_JOBS+=(
          "${GRP_QUANT}__${GRP_DRAFTER}__${GRP_K_MODE}__b1__ctxstd__cg__t0__sum|step2_quant|data/frozen/xlsum_vi_300.jsonl|full|configs/prompts/summarization.yaml|384|false|false|300|1"
          "${GRP_QUANT}__${GRP_DRAFTER}__${GRP_K_MODE}__b1__ctxstd__cg__t0__math|step2_quant|data/frozen/global_mgsm_vi_250.jsonl|full|configs/prompts/math_thinking.yaml|2048|true|false|250|1"
        )
        for b in 8 32; do
          append_sweep64_pair "step2_quant" "${b}"
        done
      else
        for b in 1 8 32; do
          append_sweep64_pair "step2_quant" "${b}"
        done
      fi
      ;;
    session2_batch_k)
      case "${group}" in
        bf16__base__k0|bf16__small06b__k5|bf16__dspark__k7)
          for b in 2 4 16 32; do
            append_sweep64_pair "step2_batch_k" "${b}"
          done
          ;;
        bf16__small06b__k3|bf16__small06b__k7)
          for b in 1 8 32; do
            append_sweep64_pair "step2_batch_k" "${b}"
          done
          ;;
        bf16__dspark__k3|bf16__dspark__k5)
          for b in 16 32; do
            append_sweep64_pair "step2_batch_k" "${b}"
          done
          ;;
        bf16__dspark__k7triton|bf16__dspark__adapt)
          for b in 1 2 4 8 16 32; do
            append_sweep64_pair "step2_batch_k" "${b}"
          done
          ;;
        *)
          echo "ERROR: Group '${group}' does not belong to phase 'session2_batch_k'." >&2
          exit 2
          ;;
      esac
      ;;
    session2_cg_ctx)
      case "${group}" in
        bf16__base__k0__eager|bf16__small06b__k5__eager|bf16__dspark__k7__eager)
          for b in 1 8; do
            append_sweep64_pair "step2_cg" "${b}"
          done
          ;;
        bf16__base__k0__ctx|bf16__small06b__k5__ctx|bf16__dspark__k7__ctx)
          for ctx in 1k 4k 8k 16k; do
            local exp_n=24
            if [ "${ctx}" = "16k" ]; then
              exp_n=16
            fi
            for b in 1 4; do
              GROUP_JOBS+=(
                "${GRP_QUANT}__${GRP_DRAFTER}__${GRP_K_MODE}__b${b}__ctx${ctx}__cg__t0__longctx|step2_ctx|data/frozen/longctx_xlsum_${ctx}.jsonl|longctx|configs/prompts/longctx_summarization.yaml|128|false|true|${exp_n}|${b}"
              )
            done
          done
          ;;
        *)
          echo "ERROR: Group '${group}' does not belong to phase 'session2_cg_ctx'." >&2
          exit 2
          ;;
      esac
      ;;
    session2_en_ctrl)
      case "${group}" in
        bf16__base__k0__en|bf16__small06b__k5__en|bf16__eagle3__k5__en|bf16__dspark__k7__en)
          GROUP_JOBS+=(
            "${GRP_QUANT}__${GRP_DRAFTER}__${GRP_K_MODE}__b1__ctxstd__cg__t0__math_en|step2_en_ctrl|data/frozen/global_mgsm_en_sweep64.jsonl|sweep64|configs/prompts/math_thinking_en.yaml|2048|true|false|64|1"
          )
          ;;
        *)
          echo "ERROR: Group '${group}' does not belong to phase 'session2_en_ctrl'." >&2
          exit 2
          ;;
      esac
      ;;
  esac
}

default_groups_for_phase
if [ -n "${GROUPS_STR}" ]; then
  read -r -a ACTIVE_GROUPS <<< "${GROUPS_STR}"
else
  ACTIVE_GROUPS=("${DEFAULT_GROUPS[@]}")
fi

if [ "${#ACTIVE_GROUPS[@]}" -eq 0 ]; then
  echo "ERROR: Group list is empty." >&2
  exit 2
fi

# Validate all groups and jobs upfront (also powers --dry-run without GPU)
total_jobs=0
for grp in "${ACTIVE_GROUPS[@]}"; do
  build_group_jobs "${grp}"
  total_jobs=$((total_jobs + ${#GROUP_JOBS[@]}))
done

if [ "${DRY_RUN}" = "true" ]; then
  echo "[run_turn2 --dry-run] Phase=${PHASE} | Groups=${#ACTIVE_GROUPS[@]} | Total jobs=${total_jobs}"
  for grp in "${ACTIVE_GROUPS[@]}"; do
    build_group_jobs "${grp}"
    extra=""
    if [ -n "${GRP_ATTN_BACKEND}" ]; then
      extra="${extra} attn=${GRP_ATTN_BACKEND}"
    fi
    if [ "${GRP_CG}" = "eager" ]; then
      extra="${extra} enforce_eager=true"
    fi
    echo "GROUP ${grp} | target=${TARGET_MODEL_ID} | drafter=${GRP_DRAFTER} | k=${GRP_K_MODE} (n=${GRP_NUM_SPEC})${extra}"
    for job_spec in "${GROUP_JOBS[@]}"; do
      IFS='|' read -r cid step dataset_path dataset_scope prompt_cfg max_tokens enable_thinking ignore_eos expected_n batch_size <<< "${job_spec}"
      echo "  ${cid} | step=${step} | scope=${dataset_scope} | n=${expected_n} | B=${batch_size} | max_tok=${max_tokens} | think=${enable_thinking} | ignore_eos=${ignore_eos} | data=${dataset_path}"
    done
  done
  exit 0
fi

# Live execution checks
if [ "${PHASE}" = "session2_en_ctrl" ] && [ ! -f "${REPO_ROOT}/data/frozen/global_mgsm_en_sweep64.jsonl" ]; then
  echo "ERROR: Missing data/frozen/global_mgsm_en_sweep64.jsonl." >&2
  echo "Generate it first with: python data/scripts/build_mgsm_en_sweep64.py" >&2
  exit 1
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

if [ ! -x "${REPO_ROOT}/.venv/bin/python" ]; then
  echo "ERROR: Missing .venv/bin/python at ${REPO_ROOT}/.venv/bin/python" >&2
  exit 1
fi

# shellcheck disable=SC1091
source "${REPO_ROOT}/.venv/bin/activate"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/env.sh"

PYTHON_BIN="${REPO_ROOT}/.venv/bin/python"
BASE_URL="http://127.0.0.1:${PORT}"
MANIFEST_CSV="${REPO_ROOT}/results/run_manifest.csv"
VLLM_VERSION="$("${PYTHON_BIN}" -c "import vllm; print(vllm.__version__)")"

SERVER_PID=""
cleanup() {
  if [ -n "${SERVER_PID}" ] && kill -0 "${SERVER_PID}" 2>/dev/null; then
    echo "[run_turn2] Stopping vLLM server (PID=${SERVER_PID})..."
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
      echo "[run_turn2] Server healthy after ${elapsed}s."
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
  local group="$1"
  resolve_group_meta "${group}"
  local log_file="/tmp/vllm_turn2_${group}_p${PORT}.log"

  local cmd=(
    bash "${SCRIPT_DIR}/serve_wrapper.sh"
    vllm serve "${TARGET_MODEL_ID}"
    --host 127.0.0.1
    --port "${PORT}"
    --generation-config vllm
    --disable-prefix-caching
    --gpu-memory-utilization 0.9
    --kv-cache-dtype auto
    --enable-per-request-metrics
  )
  if [ "${GRP_DRAFTER}" != "base" ]; then
    cmd+=(
      --per-request-spec-decode-metrics summary
      --speculative-config "${GRP_SPEC_JSON}"
    )
  fi
  if [ -n "${GRP_ATTN_BACKEND}" ]; then
    cmd+=(--attention-backend "${GRP_ATTN_BACKEND}")
  fi
  if [ "${GRP_CG}" = "eager" ]; then
    cmd+=(--enforce-eager)
  fi

  echo "[run_turn2] Starting server for group=${group} (target=${TARGET_MODEL_ID}, drafter=${GRP_DRAFTER}, k=${GRP_K_MODE}, attn=${GRP_ATTN_BACKEND:-default}, cg=${GRP_CG}) | log=${log_file}"
  "${cmd[@]}" > "${log_file}" 2>&1 &
  SERVER_PID=$!
  wait_for_health "${log_file}"
}

pending_jobs_for_group() {
  local group="$1"
  build_group_jobs "${group}"
  local pending=0
  local spec cid
  for spec in "${GROUP_JOBS[@]}"; do
    IFS='|' read -r cid _ <<< "${spec}"
    if [ "${FORCE}" = "true" ] || ! "${PYTHON_BIN}" -m benchmarks.manifest is-ok --config-id "${cid}" --manifest-csv "${MANIFEST_CSV}" --repo-root "${REPO_ROOT}"; then
      pending=$((pending + 1))
    fi
  done
  echo "${pending}"
}

run_single_job() {
  local group="$1"
  local spec="$2"
  resolve_group_meta "${group}"

  local cid step dataset_path dataset_scope prompt_cfg max_tokens enable_thinking ignore_eos expected_n batch_size
  IFS='|' read -r cid step dataset_path dataset_scope prompt_cfg max_tokens enable_thinking ignore_eos expected_n batch_size <<< "${spec}"
  local raw_rel="results/raw/${cid}.jsonl.gz"

  if [ "${FORCE}" != "true" ] && "${PYTHON_BIN}" -m benchmarks.manifest is-ok --config-id "${cid}" --manifest-csv "${MANIFEST_CSV}" --repo-root "${REPO_ROOT}"; then
    echo "[SKIP] ${cid} (already status=ok in ${MANIFEST_CSV})"
    return 0
  fi

  if [ -f "${raw_rel}" ] && { [ "${FORCE}" = "true" ] || [ "${batch_size}" -ge 2 ]; }; then
    echo "[run_turn2] Removing stale ${raw_rel} before clean run..."
    rm -f "${raw_rel}"
  fi

  echo "======================================================================"
  echo "[RUN] ${cid} | step=${step} | scope=${dataset_scope} | max_tokens=${max_tokens} | think=${enable_thinking} | ignore_eos=${ignore_eos}"
  echo "======================================================================"

  local bench_cmd=(
    "${PYTHON_BIN}" -m benchmarks.run_bench
    --config-id "${cid}"
    --base-url "${BASE_URL}"
    --model "${TARGET_MODEL_ID}"
    --dataset-path "${dataset_path}"
    --dataset-scope "${dataset_scope}"
    --prompt-config "${prompt_cfg}"
    --max-tokens "${max_tokens}"
  )
  if [ "${ignore_eos}" = "true" ]; then
    bench_cmd+=(--ignore-eos)
    if [ "${GRP_DRAFTER}" = "base" ] && [ "${batch_size}" -ge 2 ]; then
      bench_cmd+=(--stagger-s 0.35)
    fi
  fi

  set +e
  "${bench_cmd[@]}"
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
    --target-model-id "${TARGET_MODEL_ID}" \
    --draft-model-id "${GRP_DRAFT_MODEL_ID}" \
    --num-spec-tokens "${GRP_NUM_SPEC}" \
    --enable-thinking "${enable_thinking}" \
    --max-tokens "${max_tokens}" \
    --ignore-eos "${ignore_eos}" \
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

echo "[run_turn2] Phase=${PHASE} | GPU=${CUDA_VISIBLE_DEVICES} (${CPU_MASK}) | vLLM=${VLLM_VERSION} | Groups=${ACTIVE_GROUPS[*]} | TotalJobs=${total_jobs}"

for grp in "${ACTIVE_GROUPS[@]}"; do
  pending="$(pending_jobs_for_group "${grp}")"
  if [ "${pending}" -eq 0 ]; then
    echo "[SKIP] All ${PHASE} runs for group=${grp} are already status=ok."
    continue
  fi

  start_server "${grp}"
  build_group_jobs "${grp}"
  for job_spec in "${GROUP_JOBS[@]}"; do
    run_single_job "${grp}" "${job_spec}"
  done
  cleanup
done

echo "[run_turn2] Validating manifest and raw outputs..."
"${PYTHON_BIN}" -m benchmarks.manifest validate \
  --manifest-csv "${MANIFEST_CSV}" \
  --summary-csv "${REPO_ROOT}/results/system_summary.csv" \
  --repo-root "${REPO_ROOT}"

echo "[run_turn2] Completed phase=${PHASE} cleanly."
