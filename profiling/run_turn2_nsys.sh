#!/usr/bin/env bash
# Turn 2 Nsight Systems profiling runner (Step 2) for viet-specdecode-vllm on MV-DZ-A100-01.
# Captures 8 representative node_only traces (+ 1 optional eager point via --points),
# exports each .nsys-rep to SQLite, and upserts:
#   - profiling/step_breakdown.csv
#   - profiling/hw_bottleneck.csv
#
# Usage examples:
#   bash profiling/run_turn2_nsys.sh --dry-run
#   CUDA_VISIBLE_DEVICES=0 bash profiling/run_turn2_nsys.sh
#   CUDA_VISIBLE_DEVICES=0 bash profiling/run_turn2_nsys.sh --points "bf16__base__k0__b1__ctxstd__cg__t0__prof bf16__dspark__k7__b1__ctxstd__cg__t0__prof"
#   CUDA_VISIBLE_DEVICES=0 BASELINE_VERIFY_MS=13.0 bash profiling/run_turn2_nsys.sh --points "bf16__dspark__k7__b1__ctxstd__eager__t0__prof"

set -euo pipefail

usage() {
  cat >&2 <<'EOF'
Usage:
  [CUDA_VISIBLE_DEVICES=<0|1|2|3>] bash profiling/run_turn2_nsys.sh \
    [--points "config_id_1 config_id_2 ..."] \
    [--port 8000] \
    [--out-dir profiling/raw_traces] \
    [--skip-existing] \
    [--dry-run]
EOF
}

POINTS_STR=""
PORT="8000"
OUT_DIR=""
SKIP_EXISTING="false"
DRY_RUN="false"

while [ "$#" -gt 0 ]; do
  case "$1" in
    --points)
      POINTS_STR="${2:-}"
      shift 2
      ;;
    --port)
      PORT="${2:-}"
      shift 2
      ;;
    --out-dir)
      OUT_DIR="${2:-}"
      shift 2
      ;;
    --skip-existing)
      SKIP_EXISTING="true"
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

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

OUT_DIR="${OUT_DIR:-${REPO_ROOT}/profiling/raw_traces}"
STEP_CSV="${REPO_ROOT}/profiling/step_breakdown.csv"
HW_CSV="${REPO_ROOT}/profiling/hw_bottleneck.csv"

DELAY_ITERS="${DELAY_ITERS:-10}"
MAX_ITERS="${MAX_ITERS:-40}"
GPU_METRICS_SET="${GPU_METRICS_SET:-ga100}"
GRAPH_MODE="${GRAPH_MODE:-node}"

DEFAULT_POINTS=(
  bf16__base__k0__b1__ctxstd__cg__t0__prof
  bf16__small06b__k5__b1__ctxstd__cg__t0__prof
  bf16__dspark__k7__b1__ctxstd__cg__t0__prof
  bf16__base__k0__b16__ctxstd__cg__t0__prof
  bf16__dspark__k7__b16__ctxstd__cg__t0__prof
  w4a16__dspark__k7__b1__ctxstd__cg__t0__prof
  w8a8__dspark__k7__b16__ctxstd__cg__t0__prof
  bf16__dspark__k7__b1__ctx16k__cg__t0__prof
)

if [ -n "${POINTS_STR}" ]; then
  read -r -a ACTIVE_POINTS <<< "${POINTS_STR}"
else
  ACTIVE_POINTS=("${DEFAULT_POINTS[@]}")
fi

if [ "${#ACTIVE_POINTS[@]}" -eq 0 ]; then
  echo "ERROR: --points list is empty." >&2
  exit 2
fi

resolve_point_meta() {
  local cid="$1"
  PT_QUANT=""
  PT_DRAFTER=""
  PT_K_MODE=""
  PT_BATCH=""
  PT_CTX=""
  PT_CG=""
  PT_TARGET_MODEL=""
  PT_SPEC_JSON=""
  PT_DATASET=""
  PT_PROMPT=""
  PT_QUEUE_N=""

  case "${cid}" in
    bf16__base__k0__b1__ctxstd__cg__t0__prof)
      PT_QUANT="bf16"; PT_DRAFTER="base"; PT_K_MODE="k0"; PT_BATCH=1; PT_CTX="std"; PT_CG="cg" ;;
    bf16__small06b__k5__b1__ctxstd__cg__t0__prof)
      PT_QUANT="bf16"; PT_DRAFTER="small06b"; PT_K_MODE="k5"; PT_BATCH=1; PT_CTX="std"; PT_CG="cg" ;;
    bf16__dspark__k7__b1__ctxstd__cg__t0__prof)
      PT_QUANT="bf16"; PT_DRAFTER="dspark"; PT_K_MODE="k7"; PT_BATCH=1; PT_CTX="std"; PT_CG="cg" ;;
    bf16__base__k0__b16__ctxstd__cg__t0__prof)
      PT_QUANT="bf16"; PT_DRAFTER="base"; PT_K_MODE="k0"; PT_BATCH=16; PT_CTX="std"; PT_CG="cg" ;;
    bf16__dspark__k7__b16__ctxstd__cg__t0__prof)
      PT_QUANT="bf16"; PT_DRAFTER="dspark"; PT_K_MODE="k7"; PT_BATCH=16; PT_CTX="std"; PT_CG="cg" ;;
    w4a16__dspark__k7__b1__ctxstd__cg__t0__prof)
      PT_QUANT="w4a16"; PT_DRAFTER="dspark"; PT_K_MODE="k7"; PT_BATCH=1; PT_CTX="std"; PT_CG="cg" ;;
    w8a8__dspark__k7__b16__ctxstd__cg__t0__prof)
      PT_QUANT="w8a8"; PT_DRAFTER="dspark"; PT_K_MODE="k7"; PT_BATCH=16; PT_CTX="std"; PT_CG="cg" ;;
    bf16__dspark__k7__b1__ctx16k__cg__t0__prof)
      PT_QUANT="bf16"; PT_DRAFTER="dspark"; PT_K_MODE="k7"; PT_BATCH=1; PT_CTX="16k"; PT_CG="cg" ;;
    bf16__dspark__k7__b1__ctxstd__eager__t0__prof)
      PT_QUANT="bf16"; PT_DRAFTER="dspark"; PT_K_MODE="k7"; PT_BATCH=1; PT_CTX="std"; PT_CG="eager" ;;
    *)
      echo "ERROR: Unsupported profiling point '${cid}'." >&2
      exit 2
      ;;
  esac

  case "${PT_QUANT}" in
    bf16) PT_TARGET_MODEL="Qwen/Qwen3-8B" ;;
    w4a16) PT_TARGET_MODEL="RedHatAI/Qwen3-8B-quantized.w4a16" ;;
    w8a8) PT_TARGET_MODEL="nytopop/Qwen3-8B.w8a8" ;;
  esac

  case "${PT_DRAFTER}" in
    base)
      PT_SPEC_JSON="" ;;
    small06b)
      PT_SPEC_JSON='{"method": "draft_model", "model": "Qwen/Qwen3-0.6B", "num_speculative_tokens": 5}' ;;
    dspark)
      PT_SPEC_JSON='{"method": "dspark", "model": "deepseek-ai/dspark_qwen3_8b_block7", "num_speculative_tokens": 7}' ;;
  esac

  if [ "${PT_CTX}" = "16k" ]; then
    PT_DATASET="data/frozen/longctx_xlsum_16k.jsonl"
    PT_PROMPT="configs/prompts/longctx_summarization.yaml"
  else
    PT_DATASET="data/frozen/xlsum_vi_sweep64.jsonl"
    PT_PROMPT="configs/prompts/summarization.yaml"
  fi

  # Guarantee >= max(4, 3*B) requests and enough steps for DELAY_ITERS + MAX_ITERS even at tau=8.
  PT_QUEUE_N=$((PT_BATCH * 4))
  if [ "${PT_QUEUE_N}" -lt 4 ]; then
    PT_QUEUE_N=4
  fi
}

# Validate all selected points upfront
for cid in "${ACTIVE_POINTS[@]}"; do
  resolve_point_meta "${cid}"
done

if [ "${DRY_RUN}" = "true" ]; then
  echo "[run_turn2_nsys --dry-run] Points=${#ACTIVE_POINTS[@]} | GRAPH_MODE=${GRAPH_MODE} | DELAY=${DELAY_ITERS} | MAX=${MAX_ITERS} | METRICS=${GPU_METRICS_SET}"
  for cid in "${ACTIVE_POINTS[@]}"; do
    resolve_point_meta "${cid}"
    echo "  ${cid} | target=${PT_TARGET_MODEL} | drafter=${PT_DRAFTER} (${PT_K_MODE}) | B=${PT_BATCH} | ctx=${PT_CTX} | cg=${PT_CG} | queue_n=${PT_QUEUE_N} | data=${PT_DATASET}"
  done
  exit 0
fi

: "${CUDA_VISIBLE_DEVICES:?Must set CUDA_VISIBLE_DEVICES=<0|1|2|3> before running!}"
case "${CUDA_VISIBLE_DEVICES}" in
  0|1|2|3) ;;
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
source "${REPO_ROOT}/configs/serving/env.sh"

PYTHON_BIN="${REPO_ROOT}/.venv/bin/python"
BASE_URL="http://127.0.0.1:${PORT}"
mkdir -p "${OUT_DIR}"

SERVER_PID=""
cleanup_server() {
  if [ -n "${SERVER_PID}" ] && kill -0 "${SERVER_PID}" 2>/dev/null; then
    echo "[run_turn2_nsys] Stopping nsys/vLLM server (PID=${SERVER_PID})..."
    kill -TERM "${SERVER_PID}" 2>/dev/null || true
    for _ in $(seq 1 60); do
      if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
        break
      fi
      sleep 1
    done
    if kill -0 "${SERVER_PID}" 2>/dev/null; then
      echo "[run_turn2_nsys] WARNING: server still alive after 60s, sending SIGINT/SIGKILL..." >&2
      pkill -TERM -P "${SERVER_PID}" 2>/dev/null || true
      sleep 5
      pkill -KILL -P "${SERVER_PID}" 2>/dev/null || true
      kill -KILL "${SERVER_PID}" 2>/dev/null || true
    fi
    wait "${SERVER_PID}" 2>/dev/null || true
    SERVER_PID=""
    sleep 2
  fi
}
trap cleanup_server EXIT INT TERM

wait_for_health() {
  local log_file="$1"
  local timeout_s=300
  local elapsed=0
  while [ "${elapsed}" -lt "${timeout_s}" ]; do
    if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
      echo "ERROR: nsys/vLLM exited early. Last 40 lines (${log_file}):" >&2
      tail -n 40 "${log_file}" >&2 || true
      return 1
    fi
    if "${PYTHON_BIN}" -c "import sys, httpx; r = httpx.get('${BASE_URL}/health', timeout=2.0, trust_env=False); sys.exit(0 if r.status_code == 200 else 1)" 2>/dev/null; then
      echo "[run_turn2_nsys] Server healthy after ${elapsed}s."
      return 0
    fi
    sleep 2
    elapsed=$((elapsed + 2))
  done
  echo "ERROR: Timed out (${timeout_s}s) waiting for ${BASE_URL}/health. Tail (${log_file}):" >&2
  tail -n 40 "${log_file}" >&2 || true
  return 1
}

drive_profile_window() {
  local model_id="$1"
  local batch_size="$2"
  local queue_n="$3"
  local dataset_path="$4"
  local prompt_path="$5"
  local target_steps="$((DELAY_ITERS + MAX_ITERS + 10))"

  "${PYTHON_BIN}" - "${BASE_URL}" "${model_id}" "${batch_size}" "${queue_n}" "${dataset_path}" "${prompt_path}" "${target_steps}" <<'PY'
import asyncio
import json
import sys
import time
from pathlib import Path

import httpx
import yaml

base_url, model_id, batch_s, queue_s, dataset_s, prompt_s, target_steps_s = sys.argv[1:8]
batch_size = int(batch_s)
queue_n = int(queue_s)
target_steps = int(target_steps_s)

prompt_cfg = yaml.safe_load(Path(prompt_s).read_text(encoding="utf-8"))
samples = [
    json.loads(line)
    for line in Path(dataset_s).read_text(encoding="utf-8").splitlines()
    if line.strip()
]
if not samples:
    raise RuntimeError(f"No samples in {dataset_s}")

def build_payload(sample: dict, max_tokens: int) -> dict:
    user_content = prompt_cfg["user_template"].format(
        title=sample.get("title", ""),
        source_text=sample.get("source_text", ""),
        question=sample.get("question", ""),
    )
    return {
        "model": model_id,
        "messages": [
            {"role": "system", "content": prompt_cfg["system"]},
            {"role": "user", "content": user_content},
        ],
        "stream": False,
        "n": 1,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "top_p": 1.0,
        "ignore_eos": True,
        "chat_template_kwargs": {"enable_thinking": bool(prompt_cfg.get("enable_thinking", False))},
    }

def parse_metric(text: str, name: str) -> float:
    total = 0.0
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        tok = line.split()
        if len(tok) < 2:
            continue
        metric = tok[0].split("{", 1)[0]
        if metric == name:
            total += float(tok[1])
    return total

async def main() -> None:
    limits = httpx.Limits(max_connections=max(batch_size * 2, 16), max_keepalive_connections=batch_size)
    async with httpx.AsyncClient(timeout=300.0, limits=limits, trust_env=False) as client:
        # 1. Warm-up at target concurrency
        warm_sem = asyncio.Semaphore(batch_size)
        warm_n = max(4, batch_size)

        async def _warm(i: int) -> None:
            async with warm_sem:
                r = await client.post(
                    f"{base_url}/v1/chat/completions",
                    json=build_payload(samples[i % len(samples)], 32),
                )
                r.raise_for_status()

        await asyncio.gather(*(_warm(i) for i in range(warm_n)))
        print(f"[drive] Warm-up done ({warm_n} reqs, B={batch_size}).", flush=True)

        # 2. Launch steady-state queue (ignore_eos=True, max_tokens=128)
        sem = asyncio.Semaphore(batch_size)
        done_event = asyncio.Event()

        async def _worker(i: int) -> None:
            async with sem:
                try:
                    r = await client.post(
                        f"{base_url}/v1/chat/completions",
                        json=build_payload(samples[i % len(samples)], 128),
                    )
                    r.raise_for_status()
                except Exception as exc:
                    print(f"[drive] Worker {i} warning: {exc}", flush=True)

        tasks = [asyncio.create_task(_worker(i)) for i in range(queue_n)]
        queue_future = asyncio.gather(*tasks)
        queue_future.add_done_callback(lambda _: done_event.set())

        # 3. Wait until vllm:num_requests_running >= batch_size
        deadline = time.monotonic() + 60.0
        running = 0.0
        itl_start = 0.0
        while not done_event.is_set() and time.monotonic() < deadline:
            m = (await client.get(f"{base_url}/metrics", timeout=10.0)).text
            running = parse_metric(m, "vllm:num_requests_running")
            itl_start = parse_metric(m, "vllm:inter_token_latency_seconds_count")
            if running >= batch_size:
                break
            await asyncio.sleep(0.05)
        print(f"[drive] Starting profile (running={running:.0f}/{batch_size}, itl_start={itl_start:.0f}).", flush=True)

        r_start = await client.post(f"{base_url}/start_profile", timeout=30.0)
        r_start.raise_for_status()

        # 4. Wait until >= DELAY_ITERS + MAX_ITERS + 10 engine decode steps elapse (or queue finishes).
        # Note: vllm:inter_token_latency_seconds_count increments per running request per step (~B per engine step).
        step_deadline = time.monotonic() + 180.0
        itl_delta = 0.0
        steps_elapsed = 0.0
        while not done_event.is_set() and time.monotonic() < step_deadline:
            m = (await client.get(f"{base_url}/metrics", timeout=10.0)).text
            itl_now = parse_metric(m, "vllm:inter_token_latency_seconds_count")
            itl_delta = itl_now - itl_start
            steps_elapsed = itl_delta / max(1, batch_size)
            if steps_elapsed >= target_steps:
                break
            await asyncio.sleep(0.1)

        print(
            f"[drive] Stopping profile (engine_steps={steps_elapsed:.1f}, target={target_steps}, "
            f"itl_delta={itl_delta:.0f}, B={batch_size}).",
            flush=True,
        )
        r_stop = await client.post(f"{base_url}/stop_profile", timeout=120.0)
        r_stop.raise_for_status()

        if not done_event.is_set():
            try:
                await asyncio.wait_for(queue_future, timeout=60.0)
            except asyncio.TimeoutError:
                for t in tasks:
                    t.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)

asyncio.run(main())
PY
}

is_in_step_csv() {
  local cid="$1"
  local min_steps="${2:-${MAX_ITERS}}"
  if [ ! -f "${STEP_CSV}" ]; then
    return 1
  fi
  "${PYTHON_BIN}" - "${STEP_CSV}" "${cid}" "${min_steps}" <<'PY'
import csv, sys
path, target, min_steps = sys.argv[1], sys.argv[2], int(sys.argv[3])
with open(path, "r", encoding="utf-8", newline="") as fh:
    for row in csv.DictReader(fh):
        if row.get("config_id") == target:
            n_steps = int(float(row.get("n_steps_measured", "0") or 0))
            sys.exit(0 if n_steps >= min_steps else 1)
sys.exit(1)
PY
}

echo "[run_turn2_nsys] GPU=${CUDA_VISIBLE_DEVICES} | Points=${#ACTIVE_POINTS[@]} | GRAPH_MODE=${GRAPH_MODE} | OUT_DIR=${OUT_DIR}"

for cid in "${ACTIVE_POINTS[@]}"; do
  resolve_point_meta "${cid}"
  if [ "${SKIP_EXISTING}" = "true" ] && is_in_step_csv "${cid}" "${MAX_ITERS}"; then
    echo "[SKIP] ${cid} (already in ${STEP_CSV} with n_steps_measured>=${MAX_ITERS})"
    continue
  fi

  log_file="/tmp/vllm_nsys_${cid}_p${PORT}.log"
  rep_path="${OUT_DIR}/${cid}.nsys-rep"
  sqlite_path="${OUT_DIR}/${cid}.sqlite"

  serve_flags=(
    --host 127.0.0.1
    --port "${PORT}"
    --generation-config vllm
    --disable-prefix-caching
    --gpu-memory-utilization 0.9
    --kv-cache-dtype auto
    --enable-per-request-metrics
  )
  if [ "${PT_DRAFTER}" != "base" ]; then
    serve_flags+=(
      --per-request-spec-decode-metrics summary
      --speculative-config "${PT_SPEC_JSON}"
    )
  fi
  if [ "${PT_CG}" = "eager" ]; then
    serve_flags+=(--enforce-eager)
  fi

  echo "======================================================================"
  echo "[NSYS] ${cid} | target=${PT_TARGET_MODEL} | B=${PT_BATCH} | ctx=${PT_CTX} | cg=${PT_CG} | queue_n=${PT_QUEUE_N}"
  echo "======================================================================"

  GRAPH_MODE="${GRAPH_MODE}" \
  DELAY_ITERS="${DELAY_ITERS}" \
  MAX_ITERS="${MAX_ITERS}" \
  GPU_METRICS_SET="${GPU_METRICS_SET}" \
  OUT_DIR="${OUT_DIR}" \
    bash "${SCRIPT_DIR}/run_nsys.sh" "${cid}" "${PT_TARGET_MODEL}" "${serve_flags[@]}" > "${log_file}" 2>&1 &
  SERVER_PID=$!

  wait_for_health "${log_file}"
  drive_profile_window "${PT_TARGET_MODEL}" "${PT_BATCH}" "${PT_QUEUE_N}" "${PT_DATASET}" "${PT_PROMPT}"
  cleanup_server

  if [ ! -f "${rep_path}" ]; then
    echo "ERROR: Missing expected trace ${rep_path} (check ${log_file})." >&2
    exit 1
  fi

  echo "[run_turn2_nsys] Exporting SQLite -> ${sqlite_path}"
  nsys export --type=sqlite --force-overwrite=true -o "${sqlite_path}" "${rep_path}"

  parse_cmd=(
    "${PYTHON_BIN}" "${SCRIPT_DIR}/parse_nsys_sqlite.py"
    --sqlite "${sqlite_path}"
    --config-id "${cid}"
    --trace-mode "${GRAPH_MODE}_only"
    --step-csv "${STEP_CSV}"
    --hw-csv "${HW_CSV}"
  )
  wrote_csv="false"
  if [ "${PT_CG}" = "eager" ] && [ "${PT_DRAFTER}" != "base" ]; then
    if [ -n "${BASELINE_VERIFY_MS:-}" ]; then
      parse_cmd+=(--baseline-verify-ms "${BASELINE_VERIFY_MS}" --write-csv)
      wrote_csv="true"
    else
      echo "[run_turn2_nsys] NOTE: Eager SpecDecode point without BASELINE_VERIFY_MS; running --inspect only (skipping CSV upsert)."
      parse_cmd+=(--inspect)
    fi
  else
    parse_cmd+=(--write-csv)
    wrote_csv="true"
  fi

  "${parse_cmd[@]}"

  if [ "${wrote_csv}" = "true" ] && ! is_in_step_csv "${cid}" "${MAX_ITERS}"; then
    echo "ERROR: ${cid} recorded fewer than MAX_ITERS=${MAX_ITERS} measured steps in ${STEP_CSV}." >&2
    exit 1
  fi
done

echo "[run_turn2_nsys] Completed all ${#ACTIVE_POINTS[@]} profiling point(s)."
