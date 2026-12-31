"""Generate Nsight Systems (nsys) ACL figures (.pdf vector + .png 300 DPI) and tables.

Implements Group 5 of the Week 3 plan per docs/SCHEMA_CONTRACT.md Section 6:
- Reads `profiling/step_breakdown.csv` and `profiling/hw_bottleneck.csv`.
- Validates `|draft_ms + verify_ms + cpu_overhead_ms - total_step_ms| < 0.05 ms`.
- Produces:
  1. `nsys_step_breakdown.{pdf,png}`: Stacked bar of Draft vs. Verify vs. CPU Overhead (ms/step).
  2. `nsys_hw_bottleneck.{pdf,png}`: Hardware utilization (DRAM BW %, SM Active %, Tensor Core %)
     and kernel-group timing breakdown (GEMM vs. Attention vs. Other).
  3. `nsys_summary_table.{csv,md,tex}`: Clean profiling table for Section 4 of the ACL paper.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analysis.system_plots.plot_step1 import _save_figure, configure_acl_style

STEP_BREAKDOWN_COLS = [
    "config_id",
    "target_quant",
    "drafter",
    "k_mode",
    "batch_size",
    "context_len",
    "cuda_graph",
    "trace_mode",
    "draft_ms",
    "verify_ms",
    "cpu_overhead_ms",
    "total_step_ms",
    "n_steps_measured",
]

HW_BOTTLENECK_COLS = [
    "config_id",
    "target_quant",
    "drafter",
    "k_mode",
    "batch_size",
    "context_len",
    "cuda_graph",
    "trace_mode",
    "dram_bw_pct",
    "sm_active_pct",
    "tensor_core_pct",
    "gemm_ms",
    "attn_ms",
    "other_kernel_ms",
]


def _short_label(row: pd.Series) -> str:
    q = str(row["target_quant"]).upper()
    d_map = {"base": "Base", "small06b": "Small06B", "dspark": "DSpark", "eagle3": "EAGLE-3", "dflash": "DFlash"}
    d = d_map.get(str(row["drafter"]), str(row["drafter"]))
    b = int(row["batch_size"])
    cg = " Eager" if str(row["cuda_graph"]).lower() not in ("true", "cg", "1") else ""
    ctx = "" if str(row["context_len"]) == "std" else f" {str(row['context_len']).upper()}"
    return f"{q}\n{d}\nB={b}{ctx}{cg}"


def validate_step_breakdown(df: pd.DataFrame, tol_ms: float = 0.05) -> None:
    """Enforce SCHEMA_CONTRACT §6.1 additive step latency invariant."""
    missing = [c for c in STEP_BREAKDOWN_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"step_breakdown.csv missing required columns: {missing}")
    diff = (df["draft_ms"] + df["verify_ms"] + df["cpu_overhead_ms"] - df["total_step_ms"]).abs()
    bad = df[diff >= tol_ms]
    if not bad.empty:
        bad_ids = bad["config_id"].tolist()
        raise ValueError(
            f"step_breakdown.csv invariant violated (|sum - total| >= {tol_ms} ms) for: {bad_ids}"
        )


def plot_step_breakdown(step_df: pd.DataFrame, out_dir: Path) -> list[Path]:
    """Plot stacked bar chart of Draft, Verify, and CPU Overhead per decode step."""
    configure_acl_style()
    n = len(step_df)
    fig, ax = plt.subplots(figsize=(max(7.5, 1.10 * n), 3.6))
    x = np.arange(n)
    width = 0.56

    draft = step_df["draft_ms"].to_numpy(dtype=float)
    verify = step_df["verify_ms"].to_numpy(dtype=float)
    cpu = step_df["cpu_overhead_ms"].to_numpy(dtype=float)
    total = step_df["total_step_ms"].to_numpy(dtype=float)

    ax.bar(x, draft, width, color="#E69F00", edgecolor="#222222", linewidth=0.5, label="Draft Phase")
    ax.bar(
        x,
        verify,
        width,
        bottom=draft,
        color="#0072B2",
        edgecolor="#222222",
        linewidth=0.5,
        label="Target Verify Phase",
    )
    ax.bar(
        x,
        cpu,
        width,
        bottom=draft + verify,
        color="#D55E00",
        edgecolor="#222222",
        linewidth=0.5,
        label="CPU / Launch Overhead",
    )

    for xi, d_ms, v_ms, c_ms, t_ms in zip(x, draft, verify, cpu, total, strict=True):
        ax.annotate(
            f"{t_ms:.2f} ms",
            xy=(xi, t_ms),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=10.2,
            fontweight="bold",
        )
        if t_ms > 0 and (d_ms / t_ms) >= 0.12:
            ax.text(xi, d_ms / 2.0, f"{d_ms / t_ms * 100:.0f}%", ha="center", va="center", fontsize=10.2, color="#111111")
        if t_ms > 0 and (v_ms / t_ms) >= 0.12:
            ax.text(xi, d_ms + v_ms / 2.0, f"{v_ms / t_ms * 100:.0f}%", ha="center", va="center", fontsize=10.2, color="white")
        if t_ms > 0 and (c_ms / t_ms) >= 0.12:
            ax.text(xi, d_ms + v_ms + c_ms / 2.0, f"{c_ms / t_ms * 100:.0f}%", ha="center", va="center", fontsize=10.2, color="white")

    ax.set_ylabel("Mean Decode Step Latency (ms / step) ↓", fontsize=11.5)
    ax.set_title("Nsight Systems Decode Step Breakdown (Draft vs. Verify vs. CPU Overhead)", fontsize=12.5)
    ax.set_xticks(x)
    ax.set_xticklabels([_short_label(r) for _, r in step_df.iterrows()], fontsize=10.5)
    ax.tick_params(axis="y", labelsize=10.5)
    ax.set_ylim(0, 39.5)
    ax.legend(loc="upper center", ncol=3, fontsize=10.2, frameon=True, framealpha=0.90)
    fig.tight_layout()
    return _save_figure(fig, out_dir, "nsys_step_breakdown")


def plot_hw_bottleneck(hw_df: pd.DataFrame, out_dir: Path) -> list[Path]:
    """Plot 2x1 hardware bottleneck figure: DRAM/SM/TensorCore % and GEMM/Attn/Other ms."""
    missing = [c for c in HW_BOTTLENECK_COLS if c not in hw_df.columns]
    if missing:
        raise ValueError(f"hw_bottleneck.csv missing required columns: {missing}")

    configure_acl_style()
    n = len(hw_df)
    fig, axes = plt.subplots(2, 1, figsize=(max(8.8, 1.10 * n), 6.2), sharex=True)
    x = np.arange(n)
    labels = [_short_label(r) for _, r in hw_df.iterrows()]

    # Top panel: Hardware utilization (%)
    ax_u = axes[0]
    w = 0.26
    b_dram = ax_u.bar(x - w, hw_df["dram_bw_pct"], w, color="#D55E00", edgecolor="#222222", linewidth=0.5, label="DRAM Bandwidth %")
    b_sm = ax_u.bar(x, hw_df["sm_active_pct"], w, color="#0072B2", edgecolor="#222222", linewidth=0.5, label="SMs Active %")
    b_tc = ax_u.bar(x + w, hw_df["tensor_core_pct"], w, color="#009E73", edgecolor="#222222", linewidth=0.5, label="Tensor Core Active %")
    for bars in (b_dram, b_sm, b_tc):
        for bar in bars:
            h = bar.get_height()
            if not np.isnan(h):
                ax_u.annotate(f"{h:.0f}", xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 2.5), textcoords="offset points", ha="center", fontsize=9.5)
    ax_u.set_ylim(0, 114)
    ax_u.set_ylabel("GPU Hardware Utilization (%)", fontsize=11.0)
    ax_u.set_title("A100 Hardware Metrics (Memory vs. Compute Bound)", fontsize=12.0)
    ax_u.tick_params(axis="y", labelsize=10.2)
    ax_u.legend(loc="upper center", ncol=3, fontsize=10.0, frameon=True, framealpha=0.88)

    # Bottom panel: Kernel time stacked bar (GEMM vs. Attention vs. Other)
    ax_k = axes[1]
    gemm = hw_df["gemm_ms"].to_numpy(dtype=float)
    attn = hw_df["attn_ms"].to_numpy(dtype=float)
    other = hw_df["other_kernel_ms"].to_numpy(dtype=float)
    ax_k.bar(x, gemm, 0.54, color="#4C566A", edgecolor="#222222", linewidth=0.5, label="GEMM / Linear")
    ax_k.bar(x, attn, 0.54, bottom=gemm, color="#56B4E9", edgecolor="#222222", linewidth=0.5, label="Attention")
    ax_k.bar(x, other, 0.54, bottom=gemm + attn, color="#CC79A7", edgecolor="#222222", linewidth=0.5, label="Norm / RoPE / Verify")
    for xi, tot in zip(x, gemm + attn + other, strict=True):
        ax_k.annotate(f"{tot:.2f}", xy=(xi, tot), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=10.0, fontweight="bold")
    ax_k.set_ylabel("GPU Kernel Time per Step (ms) ↓", fontsize=11.0)
    ax_k.set_title("GPU Kernel Breakdown (GEMM vs. Attention vs. Other)", fontsize=12.0)
    ax_k.set_xticks(x)
    ax_k.set_xticklabels(labels, fontsize=10.2)
    ax_k.tick_params(axis="y", labelsize=10.2)
    ax_k.margins(y=0.22)
    ax_k.legend(loc="upper left", ncol=3, fontsize=10.0, frameon=True, framealpha=0.88)

    fig.tight_layout()
    return _save_figure(fig, out_dir, "nsys_hw_bottleneck")


def export_nsys_tables(step_df: pd.DataFrame, hw_df: pd.DataFrame, out_dir: Path) -> list[Path]:
    """Merge step_breakdown and hw_bottleneck by `config_id` into clean CSV/MD/LaTeX tables."""
    out_dir.mkdir(parents=True, exist_ok=True)
    merged = pd.merge(
        step_df,
        hw_df[["config_id", "dram_bw_pct", "sm_active_pct", "tensor_core_pct", "gemm_ms", "attn_ms", "other_kernel_ms"]],
        on="config_id",
        how="outer",
    )

    csv_path = out_dir / "nsys_summary_table.csv"
    merged.to_csv(csv_path, index=False, lineterminator="\n")

    md_lines = [
        "| Config | Draft (ms) | Verify (ms) | CPU (ms) | Total (ms) | DRAM % | SM % | TC % | GEMM (ms) | Attn (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    tex_lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{l rrrr rrr rr}",
        r"\toprule",
        r"Configuration & Draft & Verify & CPU & Total & DRAM\% & SM\% & TC\% & GEMM & Attn \\",
        r"\midrule",
    ]
    for _, r in merged.iterrows():
        lbl = _short_label(r).replace("\n", " ")
        md_lines.append(
            f"| {lbl} | {r['draft_ms']:.2f} | {r['verify_ms']:.2f} | {r['cpu_overhead_ms']:.2f} | "
            f"{r['total_step_ms']:.2f} | {r['dram_bw_pct']:.1f}% | {r['sm_active_pct']:.1f}% | "
            f"{r['tensor_core_pct']:.1f}% | {r['gemm_ms']:.2f} | {r['attn_ms']:.2f} |"
        )
        tex_lines.append(
            f"{lbl} & {r['draft_ms']:.2f} & {r['verify_ms']:.2f} & {r['cpu_overhead_ms']:.2f} & "
            f"{r['total_step_ms']:.2f} & {r['dram_bw_pct']:.1f} & {r['sm_active_pct']:.1f} & "
            f"{r['tensor_core_pct']:.1f} & {r['gemm_ms']:.2f} & {r['attn_ms']:.2f} \\\\"
        )
    tex_lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{Nsight Systems steady-state profiling breakdown on NVIDIA A100-40GB.}",
            r"\label{tab:nsys_summary}",
            r"\end{table*}",
        ]
    )
    md_path = out_dir / "nsys_summary_table.md"
    tex_path = out_dir / "nsys_summary_table.tex"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8", newline="\n")
    tex_path.write_text("\n".join(tex_lines) + "\n", encoding="utf-8", newline="\n")
    return [csv_path, md_path, tex_path]


def generate_all_nsys_artifacts(
    step_csv: Path,
    hw_csv: Path,
    figures_dir: Path,
    tables_dir: Path | None = None,
) -> list[Path]:
    """Generate all Nsight Systems figures and summary tables."""
    step_df = pd.read_csv(step_csv)
    hw_df = pd.read_csv(hw_csv)
    validate_step_breakdown(step_df)

    t_dir = tables_dir or figures_dir
    created: list[Path] = []
    created.extend(plot_step_breakdown(step_df, figures_dir))
    created.extend(plot_hw_bottleneck(hw_df, figures_dir))
    created.extend(export_nsys_tables(step_df, hw_df, t_dir))
    return created


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Nsight Systems profiling CSVs for ACL")
    parser.add_argument("--step-csv", type=Path, default=Path("profiling/step_breakdown.csv"))
    parser.add_argument("--hw-csv", type=Path, default=Path("profiling/hw_bottleneck.csv"))
    parser.add_argument("--figures-dir", type=Path, default=Path("results/figures"))
    parser.add_argument("--tables-dir", type=Path, default=Path("analysis/system_plots"))
    args = parser.parse_args()

    created = generate_all_nsys_artifacts(args.step_csv, args.hw_csv, args.figures_dir, args.tables_dir)
    for path in created:
        print(f"Generated: {path}")


if __name__ == "__main__":
    main()
