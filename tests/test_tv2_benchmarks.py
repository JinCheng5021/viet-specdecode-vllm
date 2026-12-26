"""Tests for TV2 Week 1 deliverables: metrics_scraper, run_bench, and build_longctx."""

from __future__ import annotations

import asyncio
import csv
import gzip
import json
import sys
import threading
import time
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
import yaml

from benchmarks.build_longctx import (
    XLSUM_PARQUET_TEST_URL,
    BucketSpec,
    load_excluded_orig_ids,
    load_xlsum_vietnamese_test,
    make_prompt_token_counter,
    pack_articles_to_bucket,
)
from benchmarks.metrics_scraper import (
    SYSTEM_SUMMARY_COLUMNS,
    compute_steady_state_metrics,
    parse_prometheus_text,
    upsert_system_summary,
)
from benchmarks.run_bench import (
    build_request_payload,
    expand_work_items,
    run_benchmark_async,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_prometheus_parse_and_ss_tpot_formula():
    prom_t1 = """
# HELP vllm:inter_token_latency_seconds_sum Sum
vllm:inter_token_latency_seconds_sum{model_name="Qwen/Qwen3-8B"} 10.000
vllm:inter_token_latency_seconds_count{model_name="Qwen/Qwen3-8B"} 1000
vllm:generation_tokens_total{model_name="Qwen/Qwen3-8B"} 2000
vllm:time_to_first_token_seconds_sum{model_name="Qwen/Qwen3-8B"} 5.0
vllm:time_to_first_token_seconds_count{model_name="Qwen/Qwen3-8B"} 100
vllm:spec_decode_num_drafts_total{model_name="Qwen/Qwen3-8B"} 500
vllm:spec_decode_num_draft_tokens_total{model_name="Qwen/Qwen3-8B"} 3500
vllm:spec_decode_num_accepted_tokens_total{model_name="Qwen/Qwen3-8B"} 1000
vllm:num_requests_running{model_name="Qwen/Qwen3-8B"} 8
"""
    # Simulate 100 decode steps generating 170 decode tokens + 10 first tokens = 180 gen tokens
    # delta_itl_sum = 1.60s -> ss_step_ms = 16.0 ms/step, ss_tpot_ms = 1600 / 170 = 9.4118 ms/tok
    prom_t2 = """
vllm:inter_token_latency_seconds_sum{model_name="Qwen/Qwen3-8B"} 11.600
vllm:inter_token_latency_seconds_count{model_name="Qwen/Qwen3-8B"} 1100
vllm:generation_tokens_total{model_name="Qwen/Qwen3-8B"} 2180
vllm:time_to_first_token_seconds_sum{model_name="Qwen/Qwen3-8B"} 5.5
vllm:time_to_first_token_seconds_count{model_name="Qwen/Qwen3-8B"} 110
vllm:spec_decode_num_drafts_total{model_name="Qwen/Qwen3-8B"} 600
vllm:spec_decode_num_draft_tokens_total{model_name="Qwen/Qwen3-8B"} 4200
vllm:spec_decode_num_accepted_tokens_total{model_name="Qwen/Qwen3-8B"} 1070
vllm:num_requests_running{model_name="Qwen/Qwen3-8B"} 8
"""
    s1 = parse_prometheus_text(prom_t1)
    s2 = parse_prometheus_text(prom_t2)
    ss = compute_steady_state_metrics(
        snap_t1=s1,
        snap_t2=s2,
        t1_ts=100.0,
        t2_ts=102.0,
        running_samples=[8.0, 8.0],
        batch_size=8,
        drafter="dspark",
    )
    assert ss["ss_valid"] == "true"
    assert ss["ss_step_ms"] == pytest.approx(16.0, abs=1e-3)
    assert ss["ss_tpot_ms"] == pytest.approx(1600.0 / 170.0, abs=1e-3)
    assert ss["ss_ttft_ms"] == pytest.approx(50.0, abs=1e-3)
    assert ss["ss_throughput_tok_s"] == pytest.approx(90.0, abs=1e-3)
    assert ss["ss_mean_acceptance_len"] == pytest.approx(1.7, abs=1e-3)
    assert ss["ss_acceptance_rate"] == pytest.approx(0.1, abs=1e-3)


def test_upsert_system_summary_and_speedup(tmp_path: Path):
    csv_path = tmp_path / "system_summary.csv"
    base_row = {
        "config_id": "bf16__base__k0__b8__ctxstd__cg__t0__sum",
        "dataset_scope": "sweep64",
        "n_requests_total": 64,
        "n_requests_ok": 64,
        "ss_tpot_ms": 20.0,
        "pr_tpot_mean_ms": 20.5,
    }
    spec_row = {
        "config_id": "bf16__dspark__k6__b8__ctxstd__cg__t0__sum",
        "dataset_scope": "sweep64",
        "n_requests_total": 64,
        "n_requests_ok": 64,
        "ss_tpot_ms": 10.0,
        "pr_tpot_mean_ms": 10.2,
    }
    upsert_system_summary(csv_path, base_row)
    upsert_system_summary(csv_path, spec_row)

    with csv_path.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 2
    assert list(rows[0].keys()) == SYSTEM_SUMMARY_COLUMNS
    by_id = {r["config_id"]: r for r in rows}
    assert float(by_id["bf16__base__k0__b8__ctxstd__cg__t0__sum"]["actual_speedup"]) == 1.0
    assert float(by_id["bf16__dspark__k6__b8__ctxstd__cg__t0__sum"]["actual_speedup"]) == 2.0


def test_expand_work_items_b32_repeat_and_payload():
    samples = [{"sample_id": f"xlsum_{i:04d}", "in_sweep64": True} for i in range(64)]
    items_b32 = expand_work_items(samples, dataset_scope="sweep64", batch_size=32)
    assert len(items_b32) == 128
    assert items_b32[0][2] == "xlsum_0000__r0"
    assert items_b32[64][2] == "xlsum_0000__r1"

    items_b8 = expand_work_items(samples, dataset_scope="sweep64", batch_size=8)
    assert len(items_b8) == 64

    p_t06 = build_request_payload(
        model="Qwen/Qwen3-8B",
        messages=[{"role": "user", "content": "hi"}],
        temp_seg="t06",
        max_tokens=384,
        enable_thinking=False,
        ignore_eos=False,
    )
    assert p_t06["temperature"] == 0.6
    assert p_t06["top_p"] == 0.95
    assert p_t06["top_k"] == 0
    assert p_t06["return_token_ids"] is True
    assert p_t06["chat_template_kwargs"] == {"enable_thinking": False}


def test_run_bench_end_to_end_and_resume_b32(tmp_path: Path):
    """Test async benchmark + Prometheus scrape + req_uid resume against a mock vLLM server."""
    state_lock = threading.Lock()
    state: dict[str, Any] = {"calls": 0, "gen_tokens": 0, "ttft_cnt": 0, "itl_cnt": 0}

    class MockHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/metrics":
                with state_lock:
                    body = (
                        f"vllm:inter_token_latency_seconds_sum {state['itl_cnt'] * 0.016:.4f}\n"
                        f"vllm:inter_token_latency_seconds_count {state['itl_cnt']}\n"
                        f"vllm:generation_tokens_total {state['gen_tokens']}\n"
                        f"vllm:time_to_first_token_seconds_sum {state['ttft_cnt'] * 0.05:.4f}\n"
                        f"vllm:time_to_first_token_seconds_count {state['ttft_cnt']}\n"
                        f"vllm:spec_decode_num_drafts_total {state['itl_cnt']}\n"
                        f"vllm:spec_decode_num_draft_tokens_total {state['itl_cnt'] * 6}\n"
                        f"vllm:spec_decode_num_accepted_tokens_total {state['itl_cnt'] * 2}\n"
                        "vllm:num_requests_running 32\n"
                    ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            with state_lock:
                state["calls"] += 1
                state["gen_tokens"] += 10
                state["ttft_cnt"] += 1
                state["itl_cnt"] += 3
            resp = {
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "Bản tóm tắt mẫu."},
                        "token_ids": [101, 102, 103, 104],
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 50, "completion_tokens": 10},
                "metrics": {
                    "time_to_first_token_ms": 42.0,
                    "mean_itl_ms": 8.5,
                    "queue_time_ms": 1.2,
                    "generation_time_ms": 76.5,
                    "speculative_decoding": {
                        "num_spec_steps": 3,
                        "num_draft_tokens": 18,
                        "num_accepted_draft_tokens": 6,
                        "mean_acceptance_length": 3.0,
                        "draft_acceptance_rate": 0.3333,
                    },
                },
            }
            body = json.dumps(resp, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), MockHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        dataset_path = REPO_ROOT / "data" / "frozen" / "xlsum_vi_sweep64.jsonl"
        prompt_cfg = yaml.safe_load(
            (REPO_ROOT / "configs" / "prompts" / "summarization.yaml").read_text(encoding="utf-8")
        )
        config_id = "bf16__dspark__k6__b32__ctxstd__cg__t0__sum"
        raw_path = tmp_path / f"{config_id}.jsonl.gz"
        summary_csv = tmp_path / "system_summary.csv"

        # Pre-seed 10 already completed requests (5 from r0, 5 from r1) to test resume
        with gzip.open(raw_path, "wt", encoding="utf-8", newline="\n") as fh:
            for r_idx in (0, 1):
                for s_idx in range(5):
                    uid = f"xlsum_{s_idx + 1:04d}__r{r_idx}"
                    # Use actual sample_ids from xlsum_vi_sweep64.jsonl
                    first_samples = [
                        json.loads(line)["sample_id"]
                        for line in dataset_path.read_text(encoding="utf-8").splitlines()[:5]
                    ]
                    uid = f"{first_samples[s_idx]}__r{r_idx}"
                    fh.write(
                        json.dumps(
                            {
                                "req_uid": uid,
                                "sample_id": first_samples[s_idx],
                                "repeat_idx": r_idx,
                                "http_status": 200,
                                "ttft_ms": 40.0,
                                "tpot_ms": 8.0,
                                "queue_time_ms": 1.0,
                                "mean_acceptance_length": 3.0,
                                "acceptance_rate": 0.33,
                            }
                        )
                        + "\n"
                    )

        summary = asyncio.run(
            run_benchmark_async(
                config_id=config_id,
                base_url=f"http://127.0.0.1:{port}",
                model="Qwen/Qwen3-8B",
                dataset_path=dataset_path,
                prompt_cfg=prompt_cfg,
                dataset_scope="sweep64",
                max_tokens=384,
                ignore_eos=False,
                warmup_requests=2,
                raw_path=raw_path,
                summary_csv=summary_csv,
                scrape_metrics=True,
            )
        )

        # 2 warmup + (128 - 10 resumed) = 120 HTTP POST calls
        assert state["calls"] == 120
        assert summary["n_requests_total"] == 128
        assert summary["n_requests_ok"] == 128
        assert summary["ss_step_ms"] != ""
        assert summary["ss_tpot_ms"] != ""

        with gzip.open(raw_path, "rt", encoding="utf-8") as fh:
            written = [json.loads(line) for line in fh if line.strip()]
        assert len(written) == 128
        assert len({r["req_uid"] for r in written}) == 128
    finally:
        server.shutdown()
        server.server_close()


def test_build_longctx_packing_and_exclusion():
    excluded = load_excluded_orig_ids(REPO_ROOT / "data" / "frozen" / "xlsum_vi_300.jsonl")
    assert len(excluded) == 300

    # Synthetic Vietnamese articles (~30 whitespace tokens each)
    articles = [
        {
            "id": f"vietnamese-extra-{i}",
            "title": f"Tiêu đề bài báo số {i}",
            "text": " ".join(["Việt Nam phát triển công nghệ trí tuệ nhân tạo"] * 10),
        }
        for i in range(40)
    ]

    def word_token_counter(text: str) -> int:
        return len(text.split())

    bucket = BucketSpec("1k", n_samples=4, min_tokens=950, max_tokens=1050)
    rows, _ = pack_articles_to_bucket(articles, bucket, word_token_counter)
    assert len(rows) == 4
    for idx, row in enumerate(rows, start=1):
        assert row["sample_id"] == f"longctx_1k_{idx:04d}"
        assert row["task"] == "longctx"
        assert row["in_sweep64"] is False
        assert row["target_ctx_bucket"] == "1k"
        assert 950 <= row["prompt_token_len"] <= 1050
        assert all(oid not in excluded for oid in row["source_orig_ids"])


def test_t1_waits_for_running_batch_before_starting_window(tmp_path: Path):
    """Ensure t1 snapshot waits until B requests are actively running on the server."""
    state_lock = threading.Lock()
    state: dict[str, Any] = {
        "in_flight": 0,
        "gen_tokens": 0,
        "ttft_cnt": 0,
        "itl_cnt": 0,
        "t1_seen_running": [],
    }

    class DelayedMockHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/metrics":
                with state_lock:
                    running_now = state["in_flight"]
                    state["t1_seen_running"].append(running_now)
                    body = (
                        f"vllm:inter_token_latency_seconds_sum {state['itl_cnt'] * 0.015:.4f}\n"
                        f"vllm:inter_token_latency_seconds_count {state['itl_cnt']}\n"
                        f"vllm:generation_tokens_total {state['gen_tokens']}\n"
                        f"vllm:time_to_first_token_seconds_sum {state['ttft_cnt'] * 0.03:.4f}\n"
                        f"vllm:time_to_first_token_seconds_count {state['ttft_cnt']}\n"
                        f"vllm:spec_decode_num_drafts_total {state['itl_cnt']}\n"
                        f"vllm:spec_decode_num_draft_tokens_total {state['itl_cnt'] * 7}\n"
                        f"vllm:spec_decode_num_accepted_tokens_total {state['itl_cnt'] * 2}\n"
                        f"vllm:num_requests_running {running_now}\n"
                    ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            with state_lock:
                state["in_flight"] += 1
            try:
                time.sleep(0.08)
                with state_lock:
                    state["gen_tokens"] += 8
                    state["ttft_cnt"] += 1
                    state["itl_cnt"] += 3
            finally:
                with state_lock:
                    state["in_flight"] -= 1

            resp = {
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "Tóm tắt mẫu."},
                        "token_ids": [1, 2, 3, 4, 5, 6, 7, 8],
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 20, "completion_tokens": 8},
                "metrics": {
                    "time_to_first_token_ms": 30.0,
                    "mean_itl_ms": 9.0,
                    "queue_time_ms": 1.0,
                    "generation_time_ms": 63.0,
                    "speculative_decoding": {
                        "num_spec_steps": 3,
                        "num_draft_tokens": 21,
                        "num_accepted_draft_tokens": 6,
                        "mean_acceptance_length": 3.0,
                        "draft_acceptance_rate": 0.2857,
                    },
                },
            }
            body = json.dumps(resp, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), DelayedMockHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        mini_ds = tmp_path / "mini_sum_16.jsonl"
        mini_rows = [
            {
                "sample_id": f"xlsum_m_{i:04d}",
                "task": "sum",
                "in_sweep64": True,
                "title": f"Tiêu đề {i}",
                "source_text": "Nội dung bài báo tiếng Việt mẫu.",
            }
            for i in range(16)
        ]
        mini_ds.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in mini_rows) + "\n",
            encoding="utf-8",
        )
        prompt_cfg = yaml.safe_load(
            (REPO_ROOT / "configs" / "prompts" / "summarization.yaml").read_text(encoding="utf-8")
        )
        config_id = "bf16__dspark__k7__b4__ctxstd__cg__t0__sum"
        summary = asyncio.run(
            run_benchmark_async(
                config_id=config_id,
                base_url=f"http://127.0.0.1:{port}",
                model="Qwen/Qwen3-8B",
                dataset_path=mini_ds,
                prompt_cfg=prompt_cfg,
                dataset_scope="full",
                max_tokens=384,
                ignore_eos=False,
                warmup_requests=4,
                raw_path=tmp_path / f"{config_id}.jsonl.gz",
                summary_csv=tmp_path / "system_summary.csv",
                scrape_metrics=True,
                t1_wait_timeout_s=5.0,
            )
        )
        assert summary["ss_valid"] == "true"
        assert float(summary["mean_running_batch"]) >= 3.6
        assert any(v >= 4 for v in state["t1_seen_running"])
        assert summary["ss_tpot_ms"] != ""
    finally:
        server.shutdown()
        server.server_close()


def test_build_longctx_parquet_fallback(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Ensure load_xlsum_vietnamese_test falls back to hf_hub_download + pyarrow without datasets."""
    fake_parquet = tmp_path / "0000.parquet"
    fake_parquet.write_bytes(b"PAR1")

    expected_rows = [
        {"id": "vi-1", "title": "Tiêu đề 1", "text": "Văn bản tiếng Việt 1."},
        {"id": "vi-2", "title": "Tiêu đề 2", "text": "Văn bản tiếng Việt 2."},
    ]

    class FakeTable:
        def to_pylist(self) -> list[dict[str, Any]]:
            return expected_rows

    fake_pq = types.ModuleType("pyarrow.parquet")
    fake_pq.read_table = lambda path: FakeTable()  # type: ignore[attr-defined]
    fake_pa = types.ModuleType("pyarrow")
    fake_pa.parquet = fake_pq  # type: ignore[attr-defined]

    fake_hf = types.ModuleType("huggingface_hub")
    fake_hf.hf_hub_download = lambda **kwargs: str(fake_parquet)  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "datasets", None)
    monkeypatch.setitem(sys.modules, "pyarrow", fake_pa)
    monkeypatch.setitem(sys.modules, "pyarrow.parquet", fake_pq)
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)

    rows = load_xlsum_vietnamese_test()
    assert rows == expected_rows


def test_make_prompt_token_counter_unwraps_batch_encoding():
    """Ensure BatchEncoding/dict outputs unwrap `input_ids` instead of returning len == 2."""
    prompt_cfg = {"system": "sys", "user_template": "Doc: {source_text}"}

    class ListTokenizer:
        def apply_chat_template(self, messages: Any, **kwargs: Any) -> list[int]:
            return [1, 2, 3, 4, 5]

    class DictTokenizer:
        def apply_chat_template(self, messages: Any, **kwargs: Any) -> dict[str, list[int]]:
            return {"input_ids": [1, 2, 3, 4, 5, 6, 7], "attention_mask": [1] * 7}

    class BatchedDictTokenizer:
        def apply_chat_template(self, messages: Any, **kwargs: Any) -> dict[str, list[list[int]]]:
            return {"input_ids": [[10, 20, 30, 40]], "attention_mask": [[1, 1, 1, 1]]}

    assert make_prompt_token_counter(ListTokenizer(), prompt_cfg)("abc") == 5
    assert make_prompt_token_counter(DictTokenizer(), prompt_cfg)("abc") == 7
    assert make_prompt_token_counter(BatchedDictTokenizer(), prompt_cfg)("abc") == 4


def test_steady_state_waits_for_dynamic_running_batch(tmp_path: Path):
    """Mock server tracks live `num_requests_running` dynamically (starts at 0).

    Verifies `run_benchmark_async` waits until `running >= B` before capturing t1,
    preventing ramp-up pollution and ensuring `ss_valid == 'true'` at B=8.
    """
    state_lock = threading.Lock()
    state: dict[str, Any] = {
        "running": 0,
        "peak_running": 0,
        "gen_tokens": 0,
        "ttft_cnt": 0,
        "itl_cnt": 0,
    }

    class DynamicMockHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/metrics":
                with state_lock:
                    body = (
                        f"vllm:inter_token_latency_seconds_sum {state['itl_cnt'] * 0.015:.4f}\n"
                        f"vllm:inter_token_latency_seconds_count {state['itl_cnt']}\n"
                        f"vllm:generation_tokens_total {state['gen_tokens']}\n"
                        f"vllm:time_to_first_token_seconds_sum {state['ttft_cnt'] * 0.04:.4f}\n"
                        f"vllm:time_to_first_token_seconds_count {state['ttft_cnt']}\n"
                        f"vllm:spec_decode_num_drafts_total {state['itl_cnt']}\n"
                        f"vllm:spec_decode_num_draft_tokens_total {state['itl_cnt'] * 5}\n"
                        f"vllm:spec_decode_num_accepted_tokens_total {state['itl_cnt'] * 2}\n"
                        f"vllm:num_requests_running {state['running']}\n"
                    ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            with state_lock:
                state["running"] += 1
                state["peak_running"] = max(state["peak_running"], state["running"])
            try:
                # Hold slot open so all B=8 requests overlap concurrently during t1 polling
                time.sleep(0.25)
                with state_lock:
                    state["gen_tokens"] += 12
                    state["ttft_cnt"] += 1
                    state["itl_cnt"] += 4
            finally:
                with state_lock:
                    state["running"] -= 1

            resp = {
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "Tóm tắt động."},
                        "token_ids": [11, 12, 13],
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 40, "completion_tokens": 12},
                "metrics": {
                    "time_to_first_token_ms": 40.0,
                    "mean_itl_ms": 7.5,
                    "queue_time_ms": 1.0,
                    "generation_time_ms": 82.5,
                    "speculative_decoding": {
                        "num_spec_steps": 4,
                        "num_draft_tokens": 20,
                        "num_accepted_draft_tokens": 8,
                        "mean_acceptance_length": 3.0,
                        "draft_acceptance_rate": 0.4,
                    },
                },
            }
            body = json.dumps(resp, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), DynamicMockHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        # 24 samples at B=8 -> 3 full waves, plenty of steady-state time
        dataset_path = tmp_path / "mini24.jsonl"
        src_lines = (
            (REPO_ROOT / "data" / "frozen" / "xlsum_vi_sweep64.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()[:24]
        )
        dataset_path.write_text("\n".join(src_lines) + "\n", encoding="utf-8")

        prompt_cfg = yaml.safe_load(
            (REPO_ROOT / "configs" / "prompts" / "summarization.yaml").read_text(encoding="utf-8")
        )
        config_id = "bf16__eagle3__k5__b8__ctxstd__cg__t0__sum"
        summary = asyncio.run(
            run_benchmark_async(
                config_id=config_id,
                base_url=f"http://127.0.0.1:{port}",
                model="Qwen/Qwen3-8B",
                dataset_path=dataset_path,
                prompt_cfg=prompt_cfg,
                dataset_scope="sweep64",
                max_tokens=384,
                ignore_eos=False,
                warmup_requests=4,
                raw_path=tmp_path / f"{config_id}.jsonl.gz",
                summary_csv=tmp_path / "system_summary.csv",
                scrape_metrics=True,
                t1_wait_timeout_s=5.0,
            )
        )
        assert state["peak_running"] == 8
        assert summary["ss_valid"] == "true"
        assert float(summary["mean_running_batch"]) >= 7.2
    finally:
        server.shutdown()
        server.server_close()


def test_build_longctx_batch_encoding_and_parquet_loader(monkeypatch: pytest.MonkeyPatch):
    """Verify BatchEncoding unwrapping and Parquet dataset loading."""

    class FakeBatchEncoding(dict):
        pass

    class FakeTokenizer:
        def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True, **kw):
            return FakeBatchEncoding({"input_ids": [[1, 2, 3, 4, 5]]})

    prompt_cfg = {"system": "sys", "user_template": "Doc: {source_text}"}
    count_fn = make_prompt_token_counter(FakeTokenizer(), prompt_cfg)
    assert count_fn("xin chào") == 5

    captured: dict[str, Any] = {}

    class FakeDatasetsModule:
        @staticmethod
        def load_dataset(path: str, data_files: dict[str, list[str]], split: str):
            captured["path"] = path
            captured["data_files"] = data_files
            captured["split"] = split
            return [{"id": "vi-1", "title": "T", "text": "Body"}]

    monkeypatch.setitem(sys.modules, "datasets", FakeDatasetsModule)
    rows = load_xlsum_vietnamese_test()
    assert captured["path"] == "parquet"
    assert captured["data_files"] == {"test": [XLSUM_PARQUET_TEST_URL]}
    assert captured["split"] == "test"
    assert rows == [{"id": "vi-1", "title": "T", "text": "Body"}]


def test_run_benchmark_stagger_offsets_initial_slots(tmp_path: Path):
    """Verify stagger_s spreads initial B request starts before t1 without altering outputs."""
    req_times: list[float] = []
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            with lock:
                req_times.append(time.monotonic())
            time.sleep(0.25)
            body = json.dumps(
                {
                    "choices": [
                        {
                            "message": {"content": "ok"},
                            "finish_reason": "length",
                            "token_ids": [1, 2, 3],
                        }
                    ],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 3},
                    "metrics": {
                        "time_to_first_token_ms": 10.0,
                        "mean_itl_ms": 5.0,
                        "queue_time_ms": 0.0,
                        "generation_time_ms": 15.0,
                    },
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        dataset_path = tmp_path / "longctx.jsonl"
        dataset_path.write_text(
            "\n".join(
                json.dumps({"sample_id": f"lc_{i:02d}", "source_text": "hello"})
                for i in range(4)
            )
            + "\n",
            encoding="utf-8",
        )
        prompt_cfg = {
            "system": "sys",
            "user_template": "Doc: {source_text}",
            "enable_thinking": False,
        }
        config_id = "bf16__base__k0__b4__ctx1k__cg__t0__longctx"
        summary = asyncio.run(
            run_benchmark_async(
                config_id=config_id,
                base_url=f"http://127.0.0.1:{server.server_port}",
                model="Qwen/Qwen3-8B",
                dataset_path=dataset_path,
                prompt_cfg=prompt_cfg,
                dataset_scope="longctx",
                max_tokens=16,
                ignore_eos=True,
                warmup_requests=0,
                raw_path=tmp_path / f"{config_id}.jsonl.gz",
                summary_csv=tmp_path / "system_summary.csv",
                scrape_metrics=False,
                stagger_s=0.05,
            )
        )
        assert summary["n_requests_ok"] == 4
        assert len(req_times) == 4
        req_times.sort()
        assert (req_times[-1] - req_times[0]) >= 0.12
    finally:
        server.shutdown()
        server.server_close()
