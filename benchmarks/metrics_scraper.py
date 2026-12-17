"""Prometheus steady-state scraper and system summary aggregator for vLLM 0.34.0.

Implements Section 5 of docs/SCHEMA_CONTRACT.md:
- Parses Prometheus `/metrics` snapshots at t1 and t2, plus 1s polling of
  `vllm:num_requests_running` during the steady-state window [t1, t2].
- Computes `ss_tpot_ms` using the decode-token denominator:
      delta(inter_token_latency_seconds_sum)
      / (delta(generation_tokens_total) - delta(time_to_first_token_seconds_count))
      * 1000
  and `ss_step_ms` using delta(sum) / delta(count) * 1000.
- Aggregates per-request metrics from `results/raw/{config_id}.jsonl.gz`.
- Upserts rows into `results/system_summary.csv` and computes `actual_speedup`.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import logging
import re
import threading
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import numpy as np

logger = logging.getLogger(__name__)

PROM_LINE_RE = re.compile(
    r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{[^}]*\})?\s+([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?|[Nn][Aa][Nn]|[+-]?[Ii][Nn][Ff])$"
)

SYSTEM_SUMMARY_COLUMNS: list[str] = [
    "config_id",
    "dataset_scope",
    "n_requests_total",
    "n_requests_ok",
    "t1_utc",
    "t2_utc",
    "ss_duration_s",
    "mean_running_batch",
    "ss_valid",
    "ss_ttft_ms",
    "ss_tpot_ms",
    "ss_step_ms",
    "ss_throughput_tok_s",
    "ss_mean_acceptance_len",
    "ss_acceptance_rate",
    "pr_ttft_mean_ms",
    "pr_ttft_p50_ms",
    "pr_ttft_p95_ms",
    "pr_tpot_mean_ms",
    "pr_tpot_p50_ms",
    "pr_tpot_p95_ms",
    "pr_queue_mean_ms",
    "pr_tau_mean",
    "pr_alpha_mean",
    "baseline_config_id",
    "actual_speedup",
]

TRACKED_METRICS: tuple[str, ...] = (
    "vllm:inter_token_latency_seconds_sum",
    "vllm:inter_token_latency_seconds_count",
    "vllm:generation_tokens_total",
    "vllm:time_to_first_token_seconds_sum",
    "vllm:time_to_first_token_seconds_count",
    "vllm:spec_decode_num_drafts_total",
    "vllm:spec_decode_num_draft_tokens_total",
    "vllm:spec_decode_num_accepted_tokens_total",
    "vllm:num_requests_running",
)


def utc_iso_from_ts(ts: float) -> str:
    """Format a POSIX timestamp as an ISO-8601 UTC string."""
    return datetime.fromtimestamp(ts, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_prometheus_text(text: str) -> dict[str, float]:
    """Parse Prometheus text exposition into a metric_name -> summed float map."""
    totals: dict[str, float] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = PROM_LINE_RE.match(line)
        if not match:
            continue
        name, val_str = match.group(1), match.group(2)
        if name not in TRACKED_METRICS:
            continue
        try:
            val = float(val_str)
        except ValueError:
            continue
        if np.isnan(val) or np.isinf(val):
            continue
        totals[name] = totals.get(name, 0.0) + val
    return totals


def fetch_prometheus_metrics(metrics_url: str, timeout_s: float = 10.0) -> dict[str, float]:
    """Fetch and parse `/metrics` from a vLLM HTTP endpoint."""
    with httpx.Client(timeout=timeout_s, trust_env=False) as client:
        resp = client.get(metrics_url)
        resp.raise_for_status()
        return parse_prometheus_text(resp.text)


@dataclass
class SteadyStateMonitor:
    """Background poller for `vllm:num_requests_running` during [t1, t2]."""

    metrics_url: str
    poll_interval_s: float = 1.0

    def __post_init__(self) -> None:
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._samples: list[float] = []
        self._lock = threading.Lock()
        self.t1_ts: float | None = None
        self.t2_ts: float | None = None
        self.snap_t1: dict[str, float] = {}
        self.snap_t2: dict[str, float] = {}

    def start_window(
        self,
        t1_ts: float | None = None,
        snap_t1: dict[str, float] | None = None,
    ) -> None:
        """Capture t1 snapshot (or reuse a pre-fetched snapshot) and start 1s polling."""
        self.t1_ts = time.time() if t1_ts is None else t1_ts
        self.snap_t1 = (
            dict(snap_t1) if snap_t1 is not None else fetch_prometheus_metrics(self.metrics_url)
        )
        if "vllm:num_requests_running" in self.snap_t1:
            with self._lock:
                self._samples.append(self.snap_t1["vllm:num_requests_running"])
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._poll_loop, daemon=True)
        self._thread.start()

    def _poll_loop(self) -> None:
        while not self._stop_event.wait(self.poll_interval_s):
            try:
                snap = fetch_prometheus_metrics(self.metrics_url, timeout_s=5.0)
                if "vllm:num_requests_running" in snap:
                    with self._lock:
                        self._samples.append(snap["vllm:num_requests_running"])
            except (httpx.HTTPError, ValueError) as exc:  # pragma: no cover - transient network logging
                logger.warning("Failed polling %s: %s", self.metrics_url, exc)

    def stop_window(self) -> tuple[float, float, dict[str, float], dict[str, float], list[float]]:
        """Stop polling, capture t2 snapshot, and return collected window data."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        self.t2_ts = time.time()
        self.snap_t2 = fetch_prometheus_metrics(self.metrics_url)
        with self._lock:
            samples = list(self._samples)
        if not samples and "vllm:num_requests_running" in self.snap_t2:
            samples = [self.snap_t2["vllm:num_requests_running"]]
        return (
            self.t1_ts or self.t2_ts,
            self.t2_ts,
            self.snap_t1,
            self.snap_t2,
            samples,
        )


def parse_config_id(config_id: str) -> dict[str, Any]:
    """Parse an 8-segment SCHEMA_CONTRACT config_id into its components."""
    parts = config_id.split("__")
    if len(parts) != 8:
        raise ValueError(f"Invalid config_id (expected 8 '__'-separated segments): {config_id}")
    target_quant, drafter, k_mode, b_seg, ctx_seg, cg, temp_seg, task = parts
    if not b_seg.startswith("b") or not b_seg[1:].isdigit():
        raise ValueError(f"Invalid batch segment '{b_seg}' in config_id: {config_id}")
    return {
        "target_quant": target_quant,
        "drafter": drafter,
        "k_mode": k_mode,
        "batch_size": int(b_seg[1:]),
        "ctx_seg": ctx_seg,
        "cg": cg,
        "temp_seg": temp_seg,
        "task": task,
    }


def make_baseline_config_id(config_id: str) -> str:
    """Return the corresponding Target-only baseline config_id."""
    parts = config_id.split("__")
    if len(parts) != 8:
        raise ValueError(f"Invalid config_id: {config_id}")
    parts[1] = "base"
    parts[2] = "k0"
    return "__".join(parts)


def compute_steady_state_metrics(
    snap_t1: dict[str, float],
    snap_t2: dict[str, float],
    t1_ts: float,
    t2_ts: float,
    running_samples: list[float],
    batch_size: int,
    drafter: str,
) -> dict[str, Any]:
    """Compute steady-state Prometheus metrics over [t1, t2]."""
    duration_s = max(t2_ts - t1_ts, 1e-9)

    def delta(metric: str) -> float:
        return snap_t2.get(metric, 0.0) - snap_t1.get(metric, 0.0)

    d_itl_sum = delta("vllm:inter_token_latency_seconds_sum")
    d_itl_cnt = delta("vllm:inter_token_latency_seconds_count")
    d_gen_tok = delta("vllm:generation_tokens_total")
    d_ttft_sum = delta("vllm:time_to_first_token_seconds_sum")
    d_ttft_cnt = delta("vllm:time_to_first_token_seconds_count")

    mean_running = float(np.mean(running_samples)) if running_samples else float(batch_size)
    ss_valid = True if batch_size == 1 else (mean_running >= 0.9 * batch_size)
    if not ss_valid:
        logger.warning(
            "Steady-state check failed: mean_running_batch=%.2f < 0.9 * %d",
            mean_running,
            batch_size,
        )

    ss_ttft_ms = (d_ttft_sum / d_ttft_cnt * 1000.0) if d_ttft_cnt > 0 else ""
    decode_tokens = d_gen_tok - d_ttft_cnt
    ss_tpot_ms = (d_itl_sum / decode_tokens * 1000.0) if decode_tokens > 0 else ""
    ss_step_ms = (d_itl_sum / d_itl_cnt * 1000.0) if d_itl_cnt > 0 else ""
    ss_throughput_tok_s = d_gen_tok / duration_s

    if drafter == "base":
        ss_tau: float | str = ""
        ss_alpha: float | str = ""
    else:
        d_drafts = delta("vllm:spec_decode_num_drafts_total")
        d_draft_tok = delta("vllm:spec_decode_num_draft_tokens_total")
        d_acc_tok = delta("vllm:spec_decode_num_accepted_tokens_total")
        ss_tau = (1.0 + d_acc_tok / d_drafts) if d_drafts > 0 else ""
        ss_alpha = (d_acc_tok / d_draft_tok) if d_draft_tok > 0 else ""

    return {
        "t1_utc": utc_iso_from_ts(t1_ts),
        "t2_utc": utc_iso_from_ts(t2_ts),
        "ss_duration_s": round(duration_s, 4),
        "mean_running_batch": round(mean_running, 4),
        "ss_valid": "true" if ss_valid else "false",
        "ss_ttft_ms": round(ss_ttft_ms, 4) if isinstance(ss_ttft_ms, float) else "",
        "ss_tpot_ms": round(ss_tpot_ms, 4) if isinstance(ss_tpot_ms, float) else "",
        "ss_step_ms": round(ss_step_ms, 4) if isinstance(ss_step_ms, float) else "",
        "ss_throughput_tok_s": round(ss_throughput_tok_s, 4),
        "ss_mean_acceptance_len": round(ss_tau, 4) if isinstance(ss_tau, float) else "",
        "ss_acceptance_rate": round(ss_alpha, 4) if isinstance(ss_alpha, float) else "",
    }


def _stat_summary(values: list[float]) -> tuple[float | str, float | str, float | str]:
    if not values:
        return "", "", ""
    arr = np.asarray(values, dtype=float)
    return (
        round(float(np.mean(arr)), 4),
        round(float(np.percentile(arr, 50)), 4),
        round(float(np.percentile(arr, 95)), 4),
    )


def aggregate_per_request_jsonl_gz(raw_path: Path, drafter: str) -> dict[str, Any]:
    """Aggregate per-request timing and spec-decode metrics from a `.jsonl.gz` file."""
    n_total = 0
    n_ok = 0
    ttfts: list[float] = []
    tpots: list[float] = []
    queues: list[float] = []
    taus: list[float] = []
    alphas: list[float] = []

    with gzip.open(raw_path, "rt", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            n_total += 1
            if row.get("http_status") != 200:
                continue
            n_ok += 1
            if row.get("ttft_ms") is not None:
                ttfts.append(float(row["ttft_ms"]))
            if row.get("tpot_ms") is not None:
                tpots.append(float(row["tpot_ms"]))
            if row.get("queue_time_ms") is not None:
                queues.append(float(row["queue_time_ms"]))
            if drafter != "base":
                if row.get("mean_acceptance_length") is not None:
                    taus.append(float(row["mean_acceptance_length"]))
                if row.get("acceptance_rate") is not None:
                    alphas.append(float(row["acceptance_rate"]))

    ttft_mean, ttft_p50, ttft_p95 = _stat_summary(ttfts)
    tpot_mean, tpot_p50, tpot_p95 = _stat_summary(tpots)
    queue_mean = round(float(np.mean(queues)), 4) if queues else ""

    if drafter == "base":
        tau_mean: float | str = ""
        alpha_mean: float | str = ""
    else:
        tau_mean = round(float(np.mean(taus)), 4) if taus else ""
        alpha_mean = round(float(np.mean(alphas)), 4) if alphas else ""

    return {
        "n_requests_total": n_total,
        "n_requests_ok": n_ok,
        "pr_ttft_mean_ms": ttft_mean,
        "pr_ttft_p50_ms": ttft_p50,
        "pr_ttft_p95_ms": ttft_p95,
        "pr_tpot_mean_ms": tpot_mean,
        "pr_tpot_p50_ms": tpot_p50,
        "pr_tpot_p95_ms": tpot_p95,
        "pr_queue_mean_ms": queue_mean,
        "pr_tau_mean": tau_mean,
        "pr_alpha_mean": alpha_mean,
    }


def _select_tpot(row: dict[str, Any], batch_size: int) -> float | None:
    key = "pr_tpot_mean_ms" if batch_size == 1 else "ss_tpot_ms"
    val = row.get(key, "")
    if val in ("", None):
        return None
    try:
        parsed = float(val)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def recompute_speedups(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Populate `baseline_config_id` and `actual_speedup` across summary rows."""
    by_id = {r["config_id"]: r for r in rows}
    for row in rows:
        cid = row["config_id"]
        parsed = parse_config_id(cid)
        base_id = make_baseline_config_id(cid)
        row["baseline_config_id"] = base_id
        if parsed["drafter"] == "base":
            row["actual_speedup"] = 1.0
            continue
        base_row = by_id.get(base_id)
        if base_row is None:
            row["actual_speedup"] = ""
            continue
        base_tpot = _select_tpot(base_row, parsed["batch_size"])
        spec_tpot = _select_tpot(row, parsed["batch_size"])
        if base_tpot is not None and spec_tpot is not None:
            row["actual_speedup"] = round(base_tpot / spec_tpot, 4)
        else:
            row["actual_speedup"] = ""
    return rows


def upsert_system_summary(summary_csv: Path, new_row: dict[str, Any]) -> None:
    """Insert or update a `config_id` row in `results/system_summary.csv`."""
    summary_csv.parent.mkdir(parents=True, exist_ok=True)
    existing: list[dict[str, Any]] = []
    if summary_csv.exists():
        with summary_csv.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                if row.get("config_id") != new_row["config_id"]:
                    existing.append(row)
    existing.append({col: new_row.get(col, "") for col in SYSTEM_SUMMARY_COLUMNS})
    existing = recompute_speedups(existing)

    with summary_csv.open("w", encoding="utf-8", newline="\n") as fh:
        writer = csv.DictWriter(fh, fieldnames=SYSTEM_SUMMARY_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for row in existing:
            writer.writerow({col: row.get(col, "") for col in SYSTEM_SUMMARY_COLUMNS})


def build_summary_row(
    config_id: str,
    dataset_scope: str,
    raw_path: Path,
    ss_metrics: dict[str, Any],
) -> dict[str, Any]:
    """Combine steady-state and per-request metrics into one system_summary row."""
    parsed = parse_config_id(config_id)
    pr_metrics = aggregate_per_request_jsonl_gz(raw_path, parsed["drafter"])
    row: dict[str, Any] = {
        "config_id": config_id,
        "dataset_scope": dataset_scope,
        **pr_metrics,
        **ss_metrics,
        "baseline_config_id": make_baseline_config_id(config_id),
        "actual_speedup": "",
    }
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate vLLM metrics into system_summary.csv")
    parser.add_argument("--config-id", required=True, help="8-segment SCHEMA_CONTRACT config_id")
    parser.add_argument(
        "--dataset-scope",
        required=True,
        choices=["full", "sweep64", "pilot50", "longctx"],
    )
    parser.add_argument("--raw-path", type=Path, required=True, help="Path to .jsonl.gz output")
    parser.add_argument(
        "--summary-csv",
        type=Path,
        default=Path("results/system_summary.csv"),
    )
    parser.add_argument("--t1-snap", type=Path, help="Optional JSON file with t1 Prometheus dict")
    parser.add_argument("--t2-snap", type=Path, help="Optional JSON file with t2 Prometheus dict")
    parser.add_argument("--t1-ts", type=float, default=0.0)
    parser.add_argument("--t2-ts", type=float, default=1.0)
    args = parser.parse_args()

    parsed = parse_config_id(args.config_id)
    if args.t1_snap and args.t2_snap:
        snap1 = json.loads(args.t1_snap.read_text(encoding="utf-8"))
        snap2 = json.loads(args.t2_snap.read_text(encoding="utf-8"))
        ss = compute_steady_state_metrics(
            snap1,
            snap2,
            args.t1_ts,
            args.t2_ts,
            [float(parsed["batch_size"])],
            parsed["batch_size"],
            parsed["drafter"],
        )
    else:
        ss = {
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
    row = build_summary_row(args.config_id, args.dataset_scope, args.raw_path, ss)
    upsert_system_summary(args.summary_csv, row)


if __name__ == "__main__":
    main()
