"""Test kiểm tra demo_app (payload tắt thinking, đọc dữ liệu thật, Tab 2 và streaming mock)."""

from __future__ import annotations

import json
from pathlib import Path
import re
import time
import urllib.request

import pandas as pd

from demo_app import client as demo_client
from demo_app.mock_server import start_mock_servers


def test_build_payload_disables_thinking_by_default() -> None:
    payload = demo_client.build_chat_payload(
        model_name="Qwen/Qwen3-8B",
        system_prompt="Bạn là trợ lý.",
        user_prompt="Hãy tóm tắt bài báo.",
        temperature=0.0,
        max_tokens=384,
    )
    assert payload["stream"] is True
    assert payload["stream_options"] == {"include_usage": True}
    assert payload["chat_template_kwargs"] == {"enable_thinking": False}
    assert payload["messages"][0]["role"] == "system"
    assert payload["messages"][1]["role"] == "user"


def test_load_frozen_samples_and_prompts() -> None:
    for cfg in demo_client.TASK_CONFIG.values():
        prompt_cfg = demo_client.load_prompt_config(cfg["prompt_file"])
        samples = demo_client.load_frozen_samples(cfg["dataset_file"], cfg["task_key"], limit=6)
        assert len(samples) == 6
        rendered = demo_client.format_user_prompt(samples[0], prompt_cfg)
        assert len(rendered.strip()) > 20


def test_dashboard_reads_real_step1_csvs_and_ignores_dry_run() -> None:
    csvs = demo_client.collect_csv_files()
    csv_names = {p.name for p in csvs}
    expected = {
        "system_summary.csv",
        "step_breakdown.csv",
        "hw_bottleneck.csv",
        "nsys_summary_table.csv",
        "exact_match_summary.csv",
        "math_eval_summary.csv",
        "math_en_eval_summary.csv",
        "sum_rouge_summary.csv",
        "sum_judge_summary.csv",
        "vn_fertility_summary.csv",
        "vn_tau_correlation.csv",
    }
    assert expected.issubset(csv_names)
    # Không kéo nhầm file trong results/eval/dry_run/
    assert all("dry_run" not in p.parts for p in csvs)
    # Đảm bảo toàn bộ CSV đọc sạch qua pandas
    for path in csvs:
        df = pd.read_csv(path)
        assert len(df) > 0

    grouped = demo_client.group_csv_files(csvs)
    assert len(grouped) == 3
    systems_csvs = {p.name for p in grouped["Hiệu năng hệ thống & Profiling GPU"]}
    assert "nsys_summary_table.csv" in systems_csvs

    highlights = demo_client.compute_step1_highlights()
    assert "best_math" in highlights
    assert "best_sum" in highlights
    assert "math_pass1" in highlights
    assert "sum_judge" in highlights


def test_real_figures_and_all_14_plot_labels(tmp_path: Path) -> None:
    # Kiểm tra các hình thật đã có sẵn trong results/figures/
    real_plots = demo_client.collect_plot_files()
    real_stems = {p.stem for p in real_plots}
    assert {
        "step1_tpot_speedup_b1_b8",
        "step1_throughput_b1_b8",
        "step1_tau_alpha_greedy_vs_sampling",
        "step2_batch_scaling_b1_b32",
        "step2_bk_crossover",
        "step2_triton_fixed_vs_adaptive",
        "step2_quant_tpot_throughput",
        "step2_quant_headroom",
    }.issubset(real_stems)
    for p in real_plots:
        assert p.stat().st_size > 0
        assert p.stem in demo_client.PLOT_LABELS

    # Kiểm tra đủ cả 6 hình sắp merge từ nhánh son (Trục 3–4, nsys, Pareto)
    upcoming = [
        tmp_path / "step2_cudagraph_vs_eager.png",
        tmp_path / "step2_context_length_1k_16k.png",
        tmp_path / "step2_mgsm_en_vs_vi.png",
        tmp_path / "nsys_step_breakdown.png",
        tmp_path / "nsys_hw_bottleneck.png",
        tmp_path / "step3_pareto_frontier.png",
    ]
    for p in upcoming:
        p.write_bytes(b"png")
        assert p.stem in demo_client.PLOT_LABELS

    grouped = demo_client.group_plot_files(real_plots + upcoming)
    assert "Bước 1 — So sánh 4 thế hệ Drafter" in grouped
    assert "Bước 2 — Tối ưu hệ thống & Profiling GPU (nsys)" in grouped
    assert "Bước 3 — Đường biên Pareto Tốc độ – Chất lượng" in grouped
    assert "Đường biên Pareto" in demo_client.plot_caption(upcoming[-1])


def test_mock_server_streaming_and_no_think_block() -> None:
    base_srv, opt_srv = start_mock_servers(host="127.0.0.1", baseline_port=0, optimized_port=0)
    base_port = base_srv.server_address[1]
    opt_port = opt_srv.server_address[1]

    try:
        def stream_once(port: int, enable_thinking: bool) -> tuple[str, int, float]:
            payload = demo_client.build_chat_payload(
                model_name="Qwen/Qwen3-8B",
                system_prompt="Bạn là giáo viên toán.",
                user_prompt="Hãy giải bài toán sau: 2 + 2 bằng mấy?",
                temperature=0.0,
                max_tokens=128,
                enable_thinking=enable_thinking,
            )
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            t0 = time.perf_counter()
            ttft = None
            parts: list[str] = []
            with urllib.request.urlopen(req, timeout=15) as resp:
                for raw in resp:
                    line = raw.decode("utf-8").strip()
                    if not line.startswith("data:") or line == "data: [DONE]":
                        continue
                    piece = json.loads(line[5:].strip())["choices"][0]["delta"].get("content")
                    if piece:
                        if ttft is None:
                            ttft = time.perf_counter() - t0
                        parts.append(piece)
            elapsed = time.perf_counter() - t0
            decode_s = max(1e-6, elapsed - (ttft or 0.0))
            tps = max(1, len(parts) - 1) / decode_s
            return "".join(parts), len(parts), tps

        base_text, base_n, base_tps = stream_once(base_port, enable_thinking=False)
        opt_text, opt_n, opt_tps = stream_once(opt_port, enable_thinking=False)

        assert "<think>" not in base_text
        assert "<think>" not in opt_text
        assert base_n == opt_n and base_n > 10
        assert opt_tps > base_tps * 1.5

        health = json.loads(
            urllib.request.urlopen(f"http://127.0.0.1:{opt_port}/health", timeout=2).read()
        )
        assert health["last_chat_template_kwargs"] == {"enable_thinking": False}

        metrics_txt = (
            urllib.request.urlopen(f"http://127.0.0.1:{opt_port}/metrics", timeout=2)
            .read()
            .decode("utf-8")
        )
        drafts = float(
            re.search(r"vllm:spec_decode_num_drafts_total\{[^}]+\}\s+(\d+)", metrics_txt).group(1)
        )
        accepted = float(
            re.search(
                r"vllm:spec_decode_num_accepted_tokens_total\{[^}]+\}\s+(\d+)", metrics_txt
            ).group(1)
        )
        assert drafts > 0 and (1.0 + accepted / drafts) > 2.0
    finally:
        base_srv.shutdown()
        opt_srv.shutdown()
        base_srv.server_close()
        opt_srv.server_close()
