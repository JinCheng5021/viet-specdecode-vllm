"""Tests for Step 1 (real CSV), Step 2 (Axes 1-4), Nsight Systems, and Pareto plots."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analysis.system_plots.plot_en_vi_control import (
    build_en_vi_control_dataframe,
    generate_all_en_vi_artifacts,
)
from analysis.system_plots.plot_nsys import generate_all_nsys_artifacts
from analysis.system_plots.plot_pareto import (
    build_pareto_dataframe,
    compute_pareto_mask,
    generate_all_pareto_artifacts,
)
from analysis.system_plots.plot_step1 import generate_all_step1_artifacts
from analysis.system_plots.plot_step2 import (
    compute_b1_sweep64_metrics,
    generate_all_step2_artifacts,
)
from benchmarks.metrics_scraper import SYSTEM_SUMMARY_COLUMNS

REPO_ROOT = Path(__file__).resolve().parents[1]
REAL_SUMMARY_CSV = REPO_ROOT / "results" / "system_summary.csv"
REAL_RAW_DIR = REPO_ROOT / "results" / "raw"


def test_step1_plots_on_real_system_summary(tmp_path: Path):
    """Step 1 plotter handles real CSV containing Pilot + Step 1 + Step 2 without duplicates."""
    fig_dir = tmp_path / "figures"
    tbl_dir = tmp_path / "tables"
    created = generate_all_step1_artifacts(REAL_SUMMARY_CSV, fig_dir, tbl_dir)
    names = {p.name for p in created}
    assert {
        "step1_tpot_speedup_b1_b8.pdf",
        "step1_tpot_speedup_b1_b8.png",
        "step1_throughput_b1_b8.pdf",
        "step1_throughput_b1_b8.png",
        "step1_tau_alpha_greedy_vs_sampling.pdf",
        "step1_tau_alpha_greedy_vs_sampling.png",
        "step1_summary_table.csv",
        "step1_summary_table.md",
        "step1_summary_table.tex",
    }.issubset(names)

    tbl = pd.read_csv(tbl_dir / "step1_summary_table.csv")
    assert len(tbl) == 30


def test_b1_sweep64_filter_on_real_raw_file():
    """SCHEMA_CONTRACT §2/§8: B=1 `full` raw file filters strictly to 64 `in_sweep64` rows."""
    raw_file = REAL_RAW_DIR / "bf16__base__k0__b1__ctxstd__cg__t0__sum.jsonl.gz"
    metrics = compute_b1_sweep64_metrics(raw_file)
    assert metrics["n_sweep64"] == 64.0
    assert 10.0 < metrics["tpot_ms"] < 16.0
    assert metrics["throughput_tok_s"] > 50.0


def test_step2_axes1_and_2_on_real_data(tmp_path: Path):
    """Generate all Axis 1 (Batch x K + Adaptive) and Axis 2 (Quant) artifacts from real CSV."""
    fig_dir = tmp_path / "figures"
    tbl_dir = tmp_path / "tables"
    created = generate_all_step2_artifacts(
        REAL_SUMMARY_CSV, fig_dir, tbl_dir, raw_dir=REAL_RAW_DIR
    )
    names = {p.name for p in created}
    expected = {
        "step2_batch_scaling_b1_b32.pdf",
        "step2_batch_scaling_b1_b32.png",
        "step2_bk_crossover.pdf",
        "step2_bk_crossover.png",
        "step2_triton_fixed_vs_adaptive.pdf",
        "step2_triton_fixed_vs_adaptive.png",
        "step2_quant_tpot_throughput.pdf",
        "step2_quant_tpot_throughput.png",
        "step2_quant_headroom.pdf",
        "step2_quant_headroom.png",
        "step2_axis1_batch_k_table.csv",
        "step2_axis1_batch_k_table.md",
        "step2_axis1_batch_k_table.tex",
        "step2_axis2_quant_table.csv",
        "step2_axis2_quant_table.md",
        "step2_axis2_quant_table.tex",
    }
    assert expected.issubset(names)
    for stem in (
        "step2_batch_scaling_b1_b32",
        "step2_bk_crossover",
        "step2_triton_fixed_vs_adaptive",
        "step2_quant_tpot_throughput",
        "step2_quant_headroom",
    ):
        assert (fig_dir / f"{stem}.pdf").read_bytes().startswith(b"%PDF-")
        assert (fig_dir / f"{stem}.png").read_bytes().startswith(b"\x89PNG")


def test_step2_axes3_and_4_cudagraph_and_longctx(tmp_path: Path):
    """Verify CUDA Graph vs. Eager and Context Length 1K-16K plots when rows are present."""
    csv_path = tmp_path / "summary_axis34.csv"
    rows: list[dict[str, object]] = []

    def add_row(cid: str, tpot: float) -> None:
        r = {c: "" for c in SYSTEM_SUMMARY_COLUMNS}
        r.update(
            {
                "config_id": cid,
                "dataset_scope": "longctx" if "longctx" in cid else "sweep64",
                "n_requests_total": 24,
                "n_requests_ok": 24,
                "ss_valid": "true",
                "ss_tpot_ms": tpot,
                "pr_tpot_mean_ms": tpot,
                "ss_throughput_tok_s": round(1000.0 / tpot, 2),
            }
        )
        rows.append(r)

    # Axis 3: CUDA Graph vs Eager pairs
    for task in ("sum", "math"):
        for b in (1, 8):
            add_row(f"bf16__base__k0__b{b}__ctxstd__cg__t0__{task}", 13.3 * (1.1 if b == 8 else 1.0))
            add_row(f"bf16__base__k0__b{b}__ctxstd__eager__t0__{task}", 18.5 * (1.1 if b == 8 else 1.0))
            add_row(f"bf16__dspark__k7__b{b}__ctxstd__cg__t0__{task}", 9.0 * (1.2 if b == 8 else 1.0))
            add_row(f"bf16__dspark__k7__b{b}__ctxstd__eager__t0__{task}", 15.2 * (1.2 if b == 8 else 1.0))

    # Axis 4: Context Length 1K..16K
    for b in (1, 4):
        for ctx, mult in (("ctx1k", 1.0), ("ctx4k", 1.15), ("ctx8k", 1.35), ("ctx16k", 1.75)):
            add_row(f"bf16__base__k0__b{b}__{ctx}__cg__t0__longctx", round(13.5 * mult, 2))
            add_row(f"bf16__dspark__k7__b{b}__{ctx}__cg__t0__longctx", round(9.2 * mult, 2))

    with csv_path.open("w", encoding="utf-8", newline="\n") as fh:
        w = csv.DictWriter(fh, fieldnames=SYSTEM_SUMMARY_COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

    created = generate_all_step2_artifacts(csv_path, tmp_path / "figs", tmp_path / "tbls")
    names = {p.name for p in created}
    assert "step2_cudagraph_vs_eager.pdf" in names
    assert "step2_cudagraph_vs_eager.png" in names
    assert "step2_context_length_1k_16k.pdf" in names
    assert "step2_context_length_1k_16k.png" in names


def test_nsys_plots_and_invariant_validation(tmp_path: Path):
    """Test Nsight Systems breakdown & hardware bottleneck plots + sum invariant check."""
    step_csv = tmp_path / "step_breakdown.csv"
    hw_csv = tmp_path / "hw_bottleneck.csv"

    # Includes real Turn 0 A100 numbers from docs/go_nogo_week1.md §2.6
    pd.DataFrame(
        [
            {
                "config_id": "bf16__dspark__k7__b1__ctxstd__cg__t0__prof",
                "target_quant": "bf16",
                "drafter": "dspark",
                "k_mode": "k7",
                "batch_size": 1,
                "context_len": "std",
                "cuda_graph": True,
                "trace_mode": "node_only",
                "draft_ms": 3.2341,
                "verify_ms": 12.8171,
                "cpu_overhead_ms": 0.1824,
                "total_step_ms": 16.2336,
                "n_steps_measured": 40,
            },
            {
                "config_id": "bf16__dspark__k7__b32__ctxstd__cg__t0__prof",
                "target_quant": "bf16",
                "drafter": "dspark",
                "k_mode": "k7",
                "batch_size": 32,
                "context_len": "std",
                "cuda_graph": True,
                "trace_mode": "node_only",
                "draft_ms": 9.80,
                "verify_ms": 32.10,
                "cpu_overhead_ms": 0.45,
                "total_step_ms": 42.35,
                "n_steps_measured": 40,
            },
        ]
    ).to_csv(step_csv, index=False, lineterminator="\n")

    pd.DataFrame(
        [
            {
                "config_id": "bf16__dspark__k7__b1__ctxstd__cg__t0__prof",
                "target_quant": "bf16",
                "drafter": "dspark",
                "k_mode": "k7",
                "batch_size": 1,
                "context_len": "std",
                "cuda_graph": True,
                "trace_mode": "node_only",
                "dram_bw_pct": 76.88,
                "sm_active_pct": 74.56,
                "tensor_core_pct": 24.62,
                "gemm_ms": 14.5898,
                "attn_ms": 0.6164,
                "other_kernel_ms": 0.8450,
            },
            {
                "config_id": "bf16__dspark__k7__b32__ctxstd__cg__t0__prof",
                "target_quant": "bf16",
                "drafter": "dspark",
                "k_mode": "k7",
                "batch_size": 32,
                "context_len": "std",
                "cuda_graph": True,
                "trace_mode": "node_only",
                "dram_bw_pct": 38.2,
                "sm_active_pct": 94.1,
                "tensor_core_pct": 71.5,
                "gemm_ms": 34.2,
                "attn_ms": 5.1,
                "other_kernel_ms": 2.6,
            },
        ]
    ).to_csv(hw_csv, index=False, lineterminator="\n")

    created = generate_all_nsys_artifacts(step_csv, hw_csv, tmp_path / "figs", tmp_path / "tbls")
    names = {p.name for p in created}
    assert {
        "nsys_step_breakdown.pdf",
        "nsys_step_breakdown.png",
        "nsys_hw_bottleneck.pdf",
        "nsys_hw_bottleneck.png",
        "nsys_summary_table.csv",
        "nsys_summary_table.md",
        "nsys_summary_table.tex",
    }.issubset(names)

    # Violate SCHEMA_CONTRACT §6.1 invariant (> 0.05 ms error) -> must raise ValueError
    bad_df = pd.read_csv(step_csv)
    bad_df.loc[0, "total_step_ms"] += 0.5
    bad_csv = tmp_path / "bad_step.csv"
    bad_df.to_csv(bad_csv, index=False, lineterminator="\n")
    with pytest.raises(ValueError, match="invariant violated"):
        generate_all_nsys_artifacts(bad_csv, hw_csv, tmp_path / "figs2")


def test_pareto_frontier_with_lossless_inheritance(tmp_path: Path):
    """Test Pareto frontier calculation, BF16+DSpark lossless inheritance, and outputs."""
    mask = compute_pareto_mask(np.array([75.0, 223.0, 281.0, 372.0]), np.array([88.8, 88.8, 88.0, 86.4]))
    # 75.0 is dominated by 223.0 (same quality, much higher speed); others are Pareto-optimal
    assert mask.tolist() == [False, True, True, True]

    math_csv = tmp_path / "math_eval_summary.csv"
    rouge_csv = tmp_path / "sum_rouge_summary.csv"
    judge_csv = tmp_path / "sum_judge_summary.csv"

    pd.DataFrame(
        [
            {"config_id": "bf16__base__k0__b1__ctxstd__cg__t0__math", "pass_at_1_pct": 88.8},
            {"config_id": "w8a8__dspark__k7__b1__ctxstd__cg__t0__math", "pass_at_1_pct": 88.0},
            {"config_id": "w4a16__dspark__k7__b1__ctxstd__cg__t0__math", "pass_at_1_pct": 86.4},
        ]
    ).to_csv(math_csv, index=False, lineterminator="\n")

    pd.DataFrame(
        [
            {"config_id": "bf16__base__k0__b1__ctxstd__cg__t0__sum", "rougel_f1": 13.85},
            {"config_id": "w8a8__dspark__k7__b1__ctxstd__cg__t0__sum", "rougel_f1": 13.70},
            {"config_id": "w4a16__dspark__k7__b1__ctxstd__cg__t0__sum", "rougel_f1": 13.20},
        ]
    ).to_csv(rouge_csv, index=False, lineterminator="\n")

    pd.DataFrame(
        [
            {"config_id": "bf16__base__k0__b1__ctxstd__cg__t0__sum", "overall_mean": 4.92},
            {"config_id": "w8a8__dspark__k7__b1__ctxstd__cg__t0__sum", "overall_mean": 4.88},
            {"config_id": "w4a16__dspark__k7__b1__ctxstd__cg__t0__sum", "overall_mean": 4.75},
        ]
    ).to_csv(judge_csv, index=False, lineterminator="\n")

    df = build_pareto_dataframe(REAL_SUMMARY_CSV, math_csv, rouge_csv, judge_csv)
    assert len(df) == 4
    # BF16 + DSpark inherits BF16 Base ROUGE-L and Judge score
    dspark_row = df[(df["target_quant"] == "bf16") & (df["drafter"] == "dspark")].iloc[0]
    assert dspark_row["sum_judge_overall"] == pytest.approx(4.92)
    assert dspark_row["sum_rougel_f1"] == pytest.approx(13.85)

    created = generate_all_pareto_artifacts(
        REAL_SUMMARY_CSV,
        tmp_path / "figs",
        tmp_path / "tbls",
        math_csv=math_csv,
        rouge_csv=rouge_csv,
        judge_csv=judge_csv,
    )
    names = {p.name for p in created}
    assert {
        "step3_pareto_frontier.pdf",
        "step3_pareto_frontier.png",
        "step3_pareto_table.csv",
        "step3_pareto_table.md",
        "step3_pareto_table.tex",
    }.issubset(names)

    # Also verify explicit measured Pass@1 (87.2%) for bf16__dspark takes precedence over bf16__base
    math_with_spec = tmp_path / "math_with_spec.csv"
    pd.DataFrame(
        [
            {"config_id": "bf16__base__k0__b1__ctxstd__cg__t0__math", "pass_at_1_pct": 88.8},
            {"config_id": "bf16__dspark__k7__b1__ctxstd__cg__t0__math", "pass_at_1_pct": 87.2},
            {"config_id": "w8a8__dspark__k7__b1__ctxstd__cg__t0__math", "pass_at_1_pct": 86.4},
            {"config_id": "w4a16__dspark__k7__b1__ctxstd__cg__t0__math", "pass_at_1_pct": 85.6},
        ]
    ).to_csv(math_with_spec, index=False, lineterminator="\n")
    df_real_p1 = build_pareto_dataframe(REAL_SUMMARY_CSV, math_with_spec, rouge_csv, judge_csv)
    ds_row = df_real_p1[(df_real_p1["target_quant"] == "bf16") & (df_real_p1["drafter"] == "dspark")].iloc[0]
    assert ds_row["math_pass_at_1_pct"] == pytest.approx(87.2)
    assert ds_row["sum_judge_overall"] == pytest.approx(4.92)


def test_real_nsys_8_points_and_real_en_vi_control(tmp_path: Path):
    """Test plot_nsys on real 8-point profiling CSVs and plot_en_vi_control on real MGSM-EN-64."""
    nsys_created = generate_all_nsys_artifacts(
        REPO_ROOT / "profiling" / "step_breakdown.csv",
        REPO_ROOT / "profiling" / "hw_bottleneck.csv",
        tmp_path / "nsys_figs",
        tmp_path / "nsys_tbls",
    )
    assert {
        "nsys_step_breakdown.pdf",
        "nsys_step_breakdown.png",
        "nsys_hw_bottleneck.pdf",
        "nsys_hw_bottleneck.png",
        "nsys_summary_table.csv",
    }.issubset({p.name for p in nsys_created})

    df_envi = build_en_vi_control_dataframe(
        summary_csv=REAL_SUMMARY_CSV,
        raw_dir=REAL_RAW_DIR,
        math_en_eval_csv=REPO_ROOT / "results" / "eval" / "math_en_eval_summary.csv",
        math_vi_per_sample_jsonl=REPO_ROOT / "results" / "eval" / "math_eval_per_sample.jsonl",
        vi_sweep64_jsonl=REPO_ROOT / "data" / "frozen" / "global_mgsm_vi_sweep64.jsonl",
    )
    assert len(df_envi) == 4
    ds_envi = df_envi[df_envi["drafter"] == "dspark"].iloc[0]
    assert ds_envi["vi64_tau"] == pytest.approx(3.77, abs=0.02)
    assert ds_envi["en64_tau"] == pytest.approx(4.19, abs=0.02)
    assert ds_envi["en64_pass_at_1_pct"] == pytest.approx(95.3125, abs=0.01)

    envi_created = generate_all_en_vi_artifacts(
        summary_csv=REAL_SUMMARY_CSV,
        raw_dir=REAL_RAW_DIR,
        math_en_eval_csv=REPO_ROOT / "results" / "eval" / "math_en_eval_summary.csv",
        math_vi_per_sample_jsonl=REPO_ROOT / "results" / "eval" / "math_eval_per_sample.jsonl",
        vi_sweep64_jsonl=REPO_ROOT / "data" / "frozen" / "global_mgsm_vi_sweep64.jsonl",
        figures_dir=tmp_path / "envi_figs",
        tables_dir=tmp_path / "envi_tbls",
    )
    assert {
        "step2_mgsm_en_vs_vi.pdf",
        "step2_mgsm_en_vs_vi.png",
        "step2_mgsm_en_vs_vi_table.csv",
        "step2_mgsm_en_vs_vi_table.md",
        "step2_mgsm_en_vs_vi_table.tex",
    }.issubset({p.name for p in envi_created})

    # Also test plot_pareto on the real merged eval CSVs (verifying measured Pass@1 87.2% & Judge 4.9267)
    real_pareto = build_pareto_dataframe(
        summary_csv=REAL_SUMMARY_CSV,
        math_csv=REPO_ROOT / "results" / "eval" / "math_eval_summary.csv",
        rouge_csv=REPO_ROOT / "results" / "eval" / "sum_rouge_summary.csv",
        judge_csv=REPO_ROOT / "results" / "eval" / "sum_judge_summary.csv",
        allow_judge_inheritance=False,
    )
    assert len(real_pareto) == 4
    ds_p = real_pareto[(real_pareto["target_quant"] == "bf16") & (real_pareto["drafter"] == "dspark")].iloc[0]
    assert ds_p["math_pass_at_1_pct"] == pytest.approx(87.2)
    assert ds_p["sum_rougel_f1"] == pytest.approx(13.8565)
    assert ds_p["sum_judge_overall"] == pytest.approx(4.9267)
