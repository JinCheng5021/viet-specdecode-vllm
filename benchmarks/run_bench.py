"""Async OpenAI-compatible benchmark client for Vietnamese Speculative Decoding on vLLM.

Implements Sections 0.3, 4, and 5 of docs/SCHEMA_CONTRACT.md:
- Loads raw frozen datasets from `data/frozen/*.jsonl` and assembles chat messages
  from `configs/prompts/*.yaml`.
- Sends async concurrent requests (`B in {1,2,4,8,16,32}`) to `/v1/chat/completions`
  with `return_token_ids=True` and explicit `chat_template_kwargs`.
- Supports `repeat_idx = 0, 1` for `sweep64` at `B=32` and safe resume by `req_uid`.
- Captures Prometheus steady-state window [t1, t2] via `metrics_scraper.SteadyStateMonitor`
  and writes compressed `results/raw/{config_id}.jsonl.gz` + `results/system_summary.csv`.
"""

from __future__ import annotations

import argparse
import asyncio
import gzip
import json
import logging
import time
from pathlib import Path
from typing import Any

import httpx
import yaml

from benchmarks.metrics_scraper import (
    SteadyStateMonitor,
    build_summary_row,
    parse_config_id,
    parse_prometheus_text,
    upsert_system_summary,
)

logger = logging.getLogger(__name__)

PROMPT_BY_TASK: dict[str, Path] = {
    "sum": Path("configs/prompts/summarization.yaml"),
    "longctx": Path("configs/prompts/longctx_summarization.yaml"),
    "math": Path("configs/prompts/math_cot.yaml"),
    "math_en": Path("configs/prompts/math_thinking_en.yaml"),
    "pilot_math_nothink": Path("configs/prompts/math_cot.yaml"),
    "pilot_math_think": Path("configs/prompts/math_thinking.yaml"),
}

DEFAULT_MAX_TOKENS_BY_TASK: dict[str, int] = {
    "sum": 384,
    "math": 1024,
    "math_en": 2048,
    "pilot_math_nothink": 1024,
    "pilot_math_think": 2048,
    "longctx": 128,
    "prof": 128,
}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load all JSON objects from a UTF-8 `.jsonl` file."""
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_existing_ok_records(raw_path: Path) -> dict[str, dict[str, Any]]:
    """Load previously completed (`http_status == 200`) records keyed by `req_uid`."""
    if not raw_path.exists():
        return {}
    existing: dict[str, dict[str, Any]] = {}
    with gzip.open(raw_path, "rt", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            uid = row.get("req_uid")
            if uid and row.get("http_status") == 200:
                existing[uid] = row
    return existing


def write_jsonl_gz(raw_path: Path, records: list[dict[str, Any]]) -> None:
    """Write records to a gzipped JSONL file atomically with UTF-8 and LF."""
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = raw_path.with_suffix(".jsonl.gz.tmp")
    with gzip.open(tmp_path, "wt", encoding="utf-8", newline="\n") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    tmp_path.replace(raw_path)


def build_messages(sample: dict[str, Any], prompt_cfg: dict[str, Any]) -> list[dict[str, str]]:
    """Render system and user messages from a frozen sample and prompt YAML."""
    template: str = prompt_cfg["user_template"]
    fmt_kwargs = {
        "title": sample.get("title", ""),
        "source_text": sample.get("source_text", ""),
        "question": sample.get("question", ""),
    }
    user_content = template.format(**fmt_kwargs)
    return [
        {"role": "system", "content": prompt_cfg["system"]},
        {"role": "user", "content": user_content},
    ]


def expand_work_items(
    samples: list[dict[str, Any]],
    dataset_scope: str,
    batch_size: int,
) -> list[tuple[dict[str, Any], int, str]]:
    """Expand dataset samples into `(sample, repeat_idx, req_uid)` work items."""
    repeats = 2 if (dataset_scope == "sweep64" and batch_size == 32) else 1
    items: list[tuple[dict[str, Any], int, str]] = []
    for repeat_idx in range(repeats):
        for sample in samples:
            sample_id = sample["sample_id"]
            req_uid = f"{sample_id}__r{repeat_idx}"
            items.append((sample, repeat_idx, req_uid))
    return items


def build_request_payload(
    model: str,
    messages: list[dict[str, str]],
    temp_seg: str,
    max_tokens: int,
    enable_thinking: bool,
    ignore_eos: bool,
) -> dict[str, Any]:
    """Construct the JSON body for vLLM `/v1/chat/completions`."""
    if temp_seg == "t0":
        temperature = 0.0
        top_p = 1.0
        extra_sampling: dict[str, Any] = {}
    elif temp_seg == "t06":
        temperature = 0.6
        top_p = 0.95
        extra_sampling = {"top_k": 0}
    else:
        raise ValueError(f"Unsupported temp segment in config_id: {temp_seg}")

    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": False,
        "n": 1,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "return_token_ids": True,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
        **extra_sampling,
    }
    if ignore_eos:
        payload["ignore_eos"] = True
    return payload


def parse_completion_response(
    resp_json: dict[str, Any],
    http_status: int,
    error_msg: str | None,
    sample: dict[str, Any],
    repeat_idx: int,
    req_uid: str,
    config_id: str,
    task: str,
    drafter: str,
    send_ts: float,
    recv_ts: float,
) -> dict[str, Any]:
    """Map vLLM `/v1/chat/completions` JSON response to SCHEMA_CONTRACT Section 4."""
    choices = resp_json.get("choices") or []
    choice0 = choices[0] if choices else {}
    message = choice0.get("message") or {}
    usage = resp_json.get("usage") or {}
    metrics = resp_json.get("metrics") or {}
    spec = metrics.get("speculative_decoding") or {}

    raw_token_ids = choice0.get("token_ids")
    if isinstance(raw_token_ids, list) and all(isinstance(x, int) for x in raw_token_ids):
        output_token_ids: list[int] | None = raw_token_ids
        token_id_source = "vllm_api"
    else:
        output_token_ids = None
        token_id_source = "none"

    is_base = drafter == "base" or not spec
    return {
        "req_uid": req_uid,
        "sample_id": sample["sample_id"],
        "repeat_idx": repeat_idx,
        "in_sweep64": bool(sample.get("in_sweep64", False)),
        "config_id": config_id,
        "task": task,
        "output_text": message.get("content", "") if http_status == 200 else "",
        "output_token_ids": output_token_ids,
        "token_id_source": token_id_source,
        "finish_reason": choice0.get("finish_reason"),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "http_status": http_status,
        "error_msg": error_msg,
        "client_send_ts": round(send_ts, 6),
        "client_recv_ts": round(recv_ts, 6),
        "client_e2e_ms": round((recv_ts - send_ts) * 1000.0, 4),
        "in_steady_window": False,
        "ttft_ms": metrics.get("time_to_first_token_ms"),
        "tpot_ms": metrics.get("mean_itl_ms"),
        "queue_time_ms": metrics.get("queue_time_ms"),
        "generation_time_ms": metrics.get("generation_time_ms"),
        "num_drafts": None if is_base else spec.get("num_spec_steps"),
        "num_draft_tokens": None if is_base else spec.get("num_draft_tokens"),
        "num_accepted_tokens": None if is_base else spec.get("num_accepted_draft_tokens"),
        "mean_acceptance_length": None if is_base else spec.get("mean_acceptance_length"),
        "acceptance_rate": None if is_base else spec.get("draft_acceptance_rate"),
    }


async def _send_one(
    client: httpx.AsyncClient,
    url: str,
    payload: dict[str, Any],
) -> tuple[int, dict[str, Any], str | None, float, float]:
    send_ts = time.time()
    try:
        resp = await client.post(url, json=payload)
        recv_ts = time.time()
        if resp.status_code == 200:
            return 200, resp.json(), None, send_ts, recv_ts
        return resp.status_code, {}, f"HTTP {resp.status_code}: {resp.text[:300]}", send_ts, recv_ts
    except (httpx.HTTPError, ValueError) as exc:
        recv_ts = time.time()
        return 0, {}, f"{type(exc).__name__}: {exc}", send_ts, recv_ts


async def _fetch_metrics_async(client: httpx.AsyncClient, metrics_url: str) -> dict[str, float]:
    """Fetch and parse `/metrics` asynchronously using the shared HTTPX client."""
    resp = await client.get(metrics_url, timeout=10.0)
    resp.raise_for_status()
    return parse_prometheus_text(resp.text)


async def run_benchmark_async(
    config_id: str,
    base_url: str,
    model: str,
    dataset_path: Path,
    prompt_cfg: dict[str, Any],
    dataset_scope: str,
    max_tokens: int,
    ignore_eos: bool,
    warmup_requests: int,
    raw_path: Path,
    summary_csv: Path,
    scrape_metrics: bool = True,
    timeout_s: float = 300.0,
    t1_wait_timeout_s: float = 10.0,
    stagger_s: float = 0.0,
) -> dict[str, Any]:
    """Execute warm-up, steady-state concurrent benchmark, and save outputs."""
    parsed = parse_config_id(config_id)
    batch_size: int = parsed["batch_size"]
    drafter: str = parsed["drafter"]
    temp_seg: str = parsed["temp_seg"]
    task: str = parsed["task"]
    enable_thinking = bool(prompt_cfg.get("enable_thinking", False))

    samples = load_jsonl(dataset_path)
    all_items = expand_work_items(samples, dataset_scope, batch_size)
    existing_ok = load_existing_ok_records(raw_path)
    pending_items = [item for item in all_items if item[2] not in existing_ok]

    chat_url = base_url.rstrip("/") + "/v1/chat/completions"
    metrics_url = base_url.rstrip("/") + "/metrics"

    limits = httpx.Limits(max_connections=max(batch_size * 2, 16), max_keepalive_connections=batch_size)
    async with httpx.AsyncClient(timeout=timeout_s, limits=limits, trust_env=False) as client:
        # 1. Warm-up phase at target concurrency (not written to raw_path)
        if warmup_requests > 0 and samples:
            warmup_sem = asyncio.Semaphore(batch_size)

            async def _run_warmup(idx: int) -> None:
                async with warmup_sem:
                    s = samples[idx % len(samples)]
                    msgs = build_messages(s, prompt_cfg)
                    payload = build_request_payload(
                        model, msgs, temp_seg, min(max_tokens, 64), enable_thinking, ignore_eos
                    )
                    await _send_one(client, chat_url, payload)

            await asyncio.gather(*(_run_warmup(idx) for idx in range(warmup_requests)))

        # 2. Main benchmark with concurrency = batch_size and steady-state [t1, t2]
        monitor = SteadyStateMonitor(metrics_url=metrics_url) if scrape_metrics else None
        sem = asyncio.Semaphore(batch_size)
        window_started = False
        window_stopped = False
        dispatched = 0
        total_pending = len(pending_items)
        target_active = min(batch_size, total_pending)
        new_records: dict[str, dict[str, Any]] = {}

        initial_dispatched = asyncio.Event()
        drain_started = asyncio.Event()
        all_done = asyncio.Event()
        window_started_event = asyncio.Event()

        async def _steady_state_starter() -> None:
            nonlocal window_started
            if monitor is None or total_pending <= 0:
                window_started_event.set()
                return
            await initial_dispatched.wait()
            # Yield so the target_active-th worker sends its POST before /metrics is polled.
            await asyncio.sleep(0)

            snap_t1: dict[str, float] = {}
            deadline = time.monotonic() + t1_wait_timeout_s
            while True:
                try:
                    snap_t1 = await _fetch_metrics_async(client, metrics_url)
                except (httpx.HTTPError, ValueError) as exc:
                    logger.warning("Failed polling %s for t1: %s", metrics_url, exc)

                running = snap_t1.get("vllm:num_requests_running", 0.0)
                if target_active <= 1:
                    if snap_t1 or drain_started.is_set() or all_done.is_set() or time.monotonic() >= deadline:
                        break
                else:
                    if (
                        running >= target_active
                        or drain_started.is_set()
                        or all_done.is_set()
                        or time.monotonic() >= deadline
                    ):
                        break

                try:
                    await asyncio.wait_for(drain_started.wait(), timeout=0.05)
                    break
                except asyncio.TimeoutError:
                    continue

            t1_now = time.time()
            monitor.start_window(t1_ts=t1_now, snap_t1=snap_t1)
            window_started = True
            window_started_event.set()

        async def worker(worker_idx: int, sample: dict[str, Any], repeat_idx: int, req_uid: str) -> None:
            nonlocal window_stopped, dispatched
            async with sem:
                if stagger_s > 0.0 and worker_idx < target_active:
                    await asyncio.sleep(worker_idx * stagger_s)
                dispatched += 1
                if monitor is not None and dispatched == target_active:
                    initial_dispatched.set()

                msgs = build_messages(sample, prompt_cfg)
                payload = build_request_payload(
                    model, msgs, temp_seg, max_tokens, enable_thinking, ignore_eos
                )
                status, resp_json, err, send_ts, recv_ts = await _send_one(client, chat_url, payload)

                if monitor is not None and not window_stopped and dispatched >= total_pending:
                    window_stopped = True
                    drain_started.set()
                    if not window_started_event.is_set():
                        try:
                            await asyncio.wait_for(window_started_event.wait(), timeout=2.0)
                        except asyncio.TimeoutError:
                            pass
                    if window_started:
                        await asyncio.to_thread(monitor.stop_window)

                new_records[req_uid] = parse_completion_response(
                    resp_json=resp_json,
                    http_status=status,
                    error_msg=err,
                    sample=sample,
                    repeat_idx=repeat_idx,
                    req_uid=req_uid,
                    config_id=config_id,
                    task=task,
                    drafter=drafter,
                    send_ts=send_ts,
                    recv_ts=recv_ts,
                )

        starter_task: asyncio.Task[None] | None = None
        if pending_items:
            if monitor is not None:
                starter_task = asyncio.create_task(_steady_state_starter())
            await asyncio.gather(
                *(worker(idx, s, r, uid) for idx, (s, r, uid) in enumerate(pending_items))
            )

        all_done.set()
        drain_started.set()
        if starter_task is not None:
            await starter_task
        if monitor is not None and window_started and not window_stopped:
            window_stopped = True
            await asyncio.to_thread(monitor.stop_window)

    t1_ts = monitor.t1_ts if monitor and monitor.t1_ts else 0.0
    t2_ts = monitor.t2_ts if monitor and monitor.t2_ts else 0.0

    merged_records: list[dict[str, Any]] = []
    for _, _, req_uid in all_items:
        if req_uid in new_records:
            rec = new_records[req_uid]
            if t1_ts and t2_ts:
                rec["in_steady_window"] = t1_ts <= rec["client_send_ts"] <= t2_ts
            merged_records.append(rec)
        elif req_uid in existing_ok:
            merged_records.append(existing_ok[req_uid])

    write_jsonl_gz(raw_path, merged_records)

    if monitor is not None and monitor.t1_ts is not None and monitor.t2_ts is not None:
        from benchmarks.metrics_scraper import compute_steady_state_metrics

        ss_metrics = compute_steady_state_metrics(
            snap_t1=monitor.snap_t1,
            snap_t2=monitor.snap_t2,
            t1_ts=monitor.t1_ts,
            t2_ts=monitor.t2_ts,
            running_samples=monitor._samples,
            batch_size=batch_size,
            drafter=drafter,
        )
    else:
        ss_metrics = {
            "t1_utc": "",
            "t2_utc": "",
            "ss_duration_s": "",
            "mean_running_batch": "",
            "ss_valid": "",
            "ss_ttft_ms": "",
            "ss_tpot_ms": "",
            "ss_step_ms": "",
            "ss_throughput_tok_s": "",
            "ss_mean_acceptance_len": "",
            "ss_acceptance_rate": "",
        }

    summary_row = build_summary_row(config_id, dataset_scope, raw_path, ss_metrics)
    upsert_system_summary(summary_csv, summary_row)
    return summary_row


def main() -> None:
    parser = argparse.ArgumentParser(description="Run async vLLM benchmark for viet-specdecode-vllm")
    parser.add_argument("--config-id", required=True, help="8-segment SCHEMA_CONTRACT config_id")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000", help="vLLM server base URL")
    parser.add_argument("--model", default="Qwen/Qwen3-8B", help="Target model ID served by vLLM")
    parser.add_argument("--dataset-path", type=Path, required=True, help="Path to frozen .jsonl")
    parser.add_argument(
        "--dataset-scope",
        required=True,
        choices=["full", "sweep64", "pilot50", "longctx"],
    )
    parser.add_argument("--prompt-config", type=Path, help="Optional override prompt YAML path")
    parser.add_argument("--max-tokens", type=int, help="Optional override max_tokens")
    parser.add_argument("--ignore-eos", action="store_true", help="Set ignore_eos=True in request")
    parser.add_argument(
        "--warmup-requests",
        type=int,
        default=None,
        help="Warm-up requests before steady-state window (default: max(4, batch_size))",
    )
    parser.add_argument(
        "--stagger-s",
        type=float,
        default=0.0,
        help="Optional per-slot startup stagger in seconds before t1 to break lockstep waves (default: 0.0)",
    )
    parser.add_argument("--raw-dir", type=Path, default=Path("results/raw"))
    parser.add_argument("--summary-csv", type=Path, default=Path("results/system_summary.csv"))
    parser.add_argument("--no-metrics-scrape", action="store_true")
    args = parser.parse_args()

    parsed = parse_config_id(args.config_id)
    task = parsed["task"]
    batch_size = parsed["batch_size"]
    warmup_requests = args.warmup_requests if args.warmup_requests is not None else max(4, batch_size)
    prompt_path = args.prompt_config or PROMPT_BY_TASK.get(task)
    if prompt_path is None or not prompt_path.exists():
        raise FileNotFoundError(f"Cannot resolve prompt YAML for task '{task}': {prompt_path}")
    prompt_cfg = yaml.safe_load(prompt_path.read_text(encoding="utf-8"))

    max_tokens = args.max_tokens or DEFAULT_MAX_TOKENS_BY_TASK.get(
        task, int(prompt_cfg.get("recommended_max_tokens", 384))
    )
    ignore_eos = args.ignore_eos or task in ("longctx", "prof")
    raw_path = args.raw_dir / f"{args.config_id}.jsonl.gz"

    summary = asyncio.run(
        run_benchmark_async(
            config_id=args.config_id,
            base_url=args.base_url,
            model=args.model,
            dataset_path=args.dataset_path,
            prompt_cfg=prompt_cfg,
            dataset_scope=args.dataset_scope,
            max_tokens=max_tokens,
            ignore_eos=ignore_eos,
            warmup_requests=warmup_requests,
            raw_path=raw_path,
            summary_csv=args.summary_csv,
            scrape_metrics=not args.no_metrics_scrape,
            stagger_s=args.stagger_s,
        )
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
