"""Tests for Step 1 ACL plotting and summary table pipeline."""

from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd

from analysis.system_plots.plot_step1 import generate_all_step1_artifacts
from benchmarks.metrics_scraper import SYSTEM_SUMMARY_COLUMNS, recompute_speedups


def _make_sample_step1_csv(path: Path) -> None:
    """Create a realistic 30-row Step 1 BF16 system_summary.csv for testing."""
    drafter_specs = [
        ("base", "k0", 13.1, 1.0, None, None),
        ("small06b", "k5", 10.4, 1.26, 2.52, 0.304),
        ("eagle3", "k5", 11.3, 1.16, 1.72, 0.144),
        ("dflash", "k7", 8.5, 1.54, 1.85, 0.121),
        ("dspark", "k7", 8.1, 1.62, 1.96, 0.137),
    ]

    rows: list[dict[str, object]] = []
    for task in ("sum", "math"):
        task_mult = 1.0 if task == "sum" else 0.72
        for batch, temp_seg, scope in (
            (1, "t0", "full"),
            (8, "t0", "sweep64"),
            (1, "t06", "sweep64"),
        ):
            for drafter, k_mode, base_tpot, _spd, tau, alpha in drafter_specs:
                cid = f"bf16__{drafter}__{k_mode}__b{batch}__ctxstd__cg__{temp_seg}__{task}"
                tpot = round(base_tpot * (1.0 if drafter == "base" else task_mult) * (1.35 if batch == 8 else 1.0), 3)
                thr = round((1000.0 / tpot) * batch, 2)
                t_val = "" if tau is None else round(tau * (1.0 if temp_seg == "t0" else 0.96), 3)
                a_val = "" if alpha is None else round(alpha * (1.0 if temp_seg == "t0" else 0.95), 4)
                rows.append(
                    {
                        "config_id": cid,
                        "dataset_scope": scope,
                        "n_requests_total": 300 if (scope == "full" and task == "sum") else (250 if scope == "full" else 64),
                        "n_requests_ok": 300 if (scope == "full" and task == "sum") else (250 if scope == "full" else 64),
                        "t1_utc": "2026-12-10T01:00:00Z",
                        "t2_utc": "2026-12-10T01:05:00Z",
                        "ss_duration_s": 300.0,
                        "mean_running_batch": float(batch),
                        "ss_valid": "true",
                        "ss_ttft_ms": 48.0,
                        "ss_tpot_ms": tpot,
                        "ss_step_ms": round(tpot * (float(t_val) if t_val != "" else 1.0), 3),
                        "ss_throughput_tok_s": thr,
                        "ss_mean_acceptance_len": t_val,
                        "ss_acceptance_rate": a_val,
                        "pr_ttft_mean_ms": 47.5,
                        "pr_ttft_p50_ms": 46.0,
                        "pr_ttft_p95_ms": 55.0,
                        "pr_tpot_mean_ms": tpot,
                        "pr_tpot_p50_ms": tpot,
                        "pr_tpot_p95_ms": round(tpot * 1.1, 3),
                        "pr_queue_mean_ms": 1.2,
                        "pr_tau_mean": t_val,
                        "pr_alpha_mean": a_val,
                        "baseline_config_id": "",
                        "actual_speedup": "",
                    }
                )

    rows = recompute_speedups(rows)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        writer = csv.DictWriter(fh, fieldnames=SYSTEM_SUMMARY_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def test_generate_all_step1_artifacts(tmp_path: Path):
    summary_csv = tmp_path / "system_summary.csv"
    figures_dir = tmp_path / "figures"
    _make_sample_step1_csv(summary_csv)

    created = generate_all_step1_artifacts(summary_csv, figures_dir)
    created_names = {p.name for p in created}

    expected = {
        "step1_tpot_speedup_b1_b8.pdf",
        "step1_tpot_speedup_b1_b8.png",
        "step1_throughput_b1_b8.pdf",
        "step1_throughput_b1_b8.png",
        "step1_tau_alpha_greedy_vs_sampling.pdf",
        "step1_tau_alpha_greedy_vs_sampling.png",
        "step1_summary_table.csv",
        "step1_summary_table.md",
        "step1_summary_table.tex",
    }
    assert expected.issubset(created_names)

    for pdf_name in (
        "step1_tpot_speedup_b1_b8.pdf",
        "step1_throughput_b1_b8.pdf",
        "step1_tau_alpha_greedy_vs_sampling.pdf",
    ):
        raw = (figures_dir / pdf_name).read_bytes()
        assert raw.startswith(b"%PDF-") and len(raw) > 5000

    for png_name in (
        "step1_tpot_speedup_b1_b8.png",
        "step1_throughput_b1_b8.png",
        "step1_tau_alpha_greedy_vs_sampling.png",
    ):
        raw = (figures_dir / png_name).read_bytes()
        assert raw.startswith(b"\x89PNG") and len(raw) > 5000

    table_df = pd.read_csv(figures_dir / "step1_summary_table.csv")
    assert len(table_df) == 30
    assert (table_df["ss_valid"].astype(str).str.lower() == "true").all()

    tex_content = (figures_dir / "step1_summary_table.tex").read_text(encoding="utf-8")
    assert r"\begin{table*}[t]" in tex_content
    assert r"\toprule" in tex_content
    assert r"\bottomrule" in tex_content
