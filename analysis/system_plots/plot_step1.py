"""Generate Step 1 ACL-ready figures (.pdf vector + .png 300 DPI) and summary tables.

Reads directly from `results/system_summary.csv` (no hardcoded numbers) and produces:
1. `step1_tpot_speedup_b1_b8.{pdf,png}`:
   TPOT (ms/token) and Actual Speedup (x) across Baseline + 4 Drafters on
   Summarization (XL-Sum) vs. Math Reasoning (Global-MGSM) at B=1 and B=8 (T=0).
2. `step1_throughput_b1_b8.{pdf,png}`:
   Steady-state Throughput (tokens/s) across 5 configurations at B=1 and B=8 (T=0).
3. `step1_tau_alpha_greedy_vs_sampling.{pdf,png}`:
   Mean Acceptance Length (tau) and Acceptance Rate (alpha) comparing Greedy (T=0)
   vs. Sampling (T=0.6, top_p=0.95, top_k=0) across 4 Drafters at B=1.
4. `step1_summary_table.{csv,md,tex}`:
   Clean summary tables ready for Section 4 of the ACL paper.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from benchmarks.metrics_scraper import parse_config_id

DRAFTER_ORDER: list[str] = ["base", "small06b", "eagle3", "dflash", "dspark"]
SPEC_DRAFTERS: list[str] = ["small06b", "eagle3", "dflash", "dspark"]
STEP1_K_MODE: dict[str, str] = {
    "base": "k0",
    "small06b": "k5",
    "eagle3": "k5",
    "dflash": "k7",
    "dspark": "k7",
}

DRAFTER_LABELS: dict[str, str] = {
    "base": "Baseline\n(Qwen3-8B)",
    "small06b": "Small Draft\n(Qwen3-0.6B)",
    "eagle3": "EAGLE-3",
    "dflash": "DFlash",
    "dspark": "DSpark",
}

DRAFTER_LABELS_FLAT: dict[str, str] = {
    "base": "Baseline (Qwen3-8B BF16)",
    "small06b": "Small Draft (Qwen3-0.6B)",
    "eagle3": "EAGLE-3",
    "dflash": "DFlash",
    "dspark": "DSpark",
}

# Colorblind-safe Okabe-Ito inspired palette consistent across all figures
DRAFTER_COLORS: dict[str, str] = {
    "base": "#4C566A",
    "small06b": "#E69F00",
    "eagle3": "#56B4E9",
    "dflash": "#009E73",
    "dspark": "#D55E00",
}

TASK_LABELS: dict[str, str] = {
    "sum": "Vietnamese Summarization (XL-Sum)",
    "math": "Vietnamese Math Reasoning (Global-MGSM)",
}


def configure_acl_style() -> None:
    """Configure clean matplotlib defaults suitable for ACL two-column papers."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
        }
    )


def _to_float(val: Any) -> float:
    if val is None or val == "" or (isinstance(val, float) and np.isnan(val)):
        return float("nan")
    try:
        return float(val)
    except (TypeError, ValueError):
        return float("nan")


def load_step1_dataframe(summary_csv: Path) -> pd.DataFrame:
    """Load `results/system_summary.csv`, parse `config_id`, and filter Step 1 BF16 rows."""
    df = pd.read_csv(summary_csv, keep_default_na=True)
    if df.empty:
        return df

    parsed_rows = [parse_config_id(cid) for cid in df["config_id"]]
    parsed_df = pd.DataFrame(parsed_rows)
    merged = pd.concat([df.reset_index(drop=True), parsed_df], axis=1)

    # Filter to Step 1 scope: BF16, canonical Step 1 k_mode per drafter, ctxstd, cg, sum/math
    expected_k = merged["drafter"].map(STEP1_K_MODE)
    mask = (
        (merged["target_quant"] == "bf16")
        & (merged["k_mode"] == expected_k)
        & (merged["ctx_seg"] == "ctxstd")
        & (merged["cg"] == "cg")
        & (merged["task"].isin(["sum", "math"]))
        & (merged["batch_size"].isin([1, 8]))
        & (merged["temp_seg"].isin(["t0", "t06"]))
    )
    step1 = merged.loc[mask].copy()
    if step1.empty:
        return step1

    # Primary TPOT per SCHEMA_CONTRACT §5: pr_tpot_mean_ms at B=1, ss_tpot_ms at B>=2
    step1["primary_tpot_ms"] = np.where(
        step1["batch_size"] == 1,
        step1["pr_tpot_mean_ms"].map(_to_float),
        step1["ss_tpot_ms"].map(_to_float),
    )
    # Fallback to ss_tpot_ms if pr_tpot_mean_ms is NaN at B=1
    step1["primary_tpot_ms"] = step1["primary_tpot_ms"].fillna(
        step1["ss_tpot_ms"].map(_to_float)
    )
    step1["primary_tau"] = np.where(
        step1["batch_size"] == 1,
        step1["pr_tau_mean"].map(_to_float),
        step1["ss_mean_acceptance_len"].map(_to_float),
    )
    step1["primary_tau"] = step1["primary_tau"].fillna(
        step1["ss_mean_acceptance_len"].map(_to_float)
    )
    step1["primary_alpha"] = np.where(
        step1["batch_size"] == 1,
        step1["pr_alpha_mean"].map(_to_float),
        step1["ss_acceptance_rate"].map(_to_float),
    )
    step1["primary_alpha"] = step1["primary_alpha"].fillna(
        step1["ss_acceptance_rate"].map(_to_float)
    )
    step1["throughput_tok_s"] = step1["ss_throughput_tok_s"].map(_to_float)
    step1["speedup"] = step1["actual_speedup"].map(_to_float)

    # Recompute speedup locally if missing in CSV
    for (task, batch_size, temp_seg), group in step1.groupby(["task", "batch_size", "temp_seg"]):
        base_rows = group.loc[group["drafter"] == "base", "primary_tpot_ms"]
        if base_rows.empty or np.isnan(base_rows.iloc[0]):
            continue
        base_tpot = float(base_rows.iloc[0])
        idx = group.index
        missing = step1.loc[idx, "speedup"].isna()
        step1.loc[idx[missing], "speedup"] = base_tpot / step1.loc[idx[missing], "primary_tpot_ms"]

    return step1


def _save_figure(fig: plt.Figure, out_dir: Path, stem: str) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / f"{stem}.pdf"
    png_path = out_dir / f"{stem}.png"
    fig.savefig(pdf_path, format="pdf")
    fig.savefig(png_path, format="png", dpi=300)
    plt.close(fig)
    return [pdf_path, png_path]


def _annotate_bars(ax: plt.Axes, bars: Any, fmt: str, offset_pts: float = 3.0) -> None:
    for bar in bars:
        height = bar.get_height()
        if np.isnan(height) or height <= 0:
            continue
        ax.annotate(
            fmt.format(height),
            xy=(bar.get_x() + bar.get_width() / 2.0, height),
            xytext=(0, offset_pts),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )


def plot_tpot_and_speedup_b1_b8(df: pd.DataFrame, out_dir: Path) -> list[Path]:
    """Plot 2x2 grid: TPOT (ms/tok) and Actual Speedup (x) at B=1 and B=8 (Greedy T=0)."""
    configure_acl_style()
    greedy = df[df["temp_seg"] == "t0"]
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 6.8), sharex=True)

    x = np.arange(len(DRAFTER_ORDER))
    width = 0.36

    for col_idx, task in enumerate(["sum", "math"]):
        sub = greedy[greedy["task"] == task]
        b1_map = sub[sub["batch_size"] == 1].set_index("drafter")
        b8_map = sub[sub["batch_size"] == 8].set_index("drafter")

        tpot_b1 = [
            float(b1_map.loc[d, "primary_tpot_ms"]) if d in b1_map.index else np.nan
            for d in DRAFTER_ORDER
        ]
        tpot_b8 = [
            float(b8_map.loc[d, "primary_tpot_ms"]) if d in b8_map.index else np.nan
            for d in DRAFTER_ORDER
        ]
        spd_b1 = [
            float(b1_map.loc[d, "speedup"]) if d in b1_map.index else np.nan for d in DRAFTER_ORDER
        ]
        spd_b8 = [
            float(b8_map.loc[d, "speedup"]) if d in b8_map.index else np.nan for d in DRAFTER_ORDER
        ]

        ax_tpot = axes[0, col_idx]
        colors = [DRAFTER_COLORS[d] for d in DRAFTER_ORDER]
        bars_b1 = ax_tpot.bar(
            x - width / 2,
            tpot_b1,
            width,
            color=colors,
            edgecolor="#222222",
            linewidth=0.6,
            label="B = 1 (Greedy T=0)",
        )
        bars_b8 = ax_tpot.bar(
            x + width / 2,
            tpot_b8,
            width,
            color=colors,
            alpha=0.55,
            hatch="//",
            edgecolor="#222222",
            linewidth=0.6,
            label="B = 8 (Greedy T=0)",
        )
        _annotate_bars(ax_tpot, bars_b1, "{:.1f}")
        _annotate_bars(ax_tpot, bars_b8, "{:.1f}")
        ax_tpot.set_title(TASK_LABELS[task])
        if col_idx == 0:
            ax_tpot.set_ylabel("TPOT (ms / token) ↓")
        ax_tpot.set_axisbelow(True)
        ax_tpot.margins(y=0.18)

        ax_spd = axes[1, col_idx]
        s_bars_b1 = ax_spd.bar(
            x - width / 2,
            spd_b1,
            width,
            color=colors,
            edgecolor="#222222",
            linewidth=0.6,
            label="B = 1",
        )
        s_bars_b8 = ax_spd.bar(
            x + width / 2,
            spd_b8,
            width,
            color=colors,
            alpha=0.55,
            hatch="//",
            edgecolor="#222222",
            linewidth=0.6,
            label="B = 8",
        )
        ax_spd.axhline(1.0, color="#666666", linestyle=":", linewidth=1.0)
        _annotate_bars(ax_spd, s_bars_b1, "{:.2f}×")
        _annotate_bars(ax_spd, s_bars_b8, "{:.2f}×")
        if col_idx == 0:
            ax_spd.set_ylabel("Actual Speedup vs. Baseline (×) ↑")
        ax_spd.set_xticks(x)
        ax_spd.set_xticklabels([DRAFTER_LABELS[d] for d in DRAFTER_ORDER])
        ax_spd.set_axisbelow(True)
        ax_spd.margins(y=0.18)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return _save_figure(fig, out_dir, "step1_tpot_speedup_b1_b8")


def plot_throughput_b1_b8(df: pd.DataFrame, out_dir: Path) -> list[Path]:
    """Plot 1x2 throughput (tokens/s) comparison at B=1 and B=8 (Greedy T=0)."""
    configure_acl_style()
    greedy = df[df["temp_seg"] == "t0"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0))

    x = np.arange(len(DRAFTER_ORDER))
    width = 0.36
    colors = [DRAFTER_COLORS[d] for d in DRAFTER_ORDER]

    for col_idx, task in enumerate(["sum", "math"]):
        ax = axes[col_idx]
        sub = greedy[greedy["task"] == task]
        b1_map = sub[sub["batch_size"] == 1].set_index("drafter")
        b8_map = sub[sub["batch_size"] == 8].set_index("drafter")

        thr_b1 = [
            float(b1_map.loc[d, "throughput_tok_s"]) if d in b1_map.index else np.nan
            for d in DRAFTER_ORDER
        ]
        thr_b8 = [
            float(b8_map.loc[d, "throughput_tok_s"]) if d in b8_map.index else np.nan
            for d in DRAFTER_ORDER
        ]

        bars_b1 = ax.bar(
            x - width / 2,
            thr_b1,
            width,
            color=colors,
            edgecolor="#222222",
            linewidth=0.6,
            label="B = 1 (Greedy T=0)",
        )
        bars_b8 = ax.bar(
            x + width / 2,
            thr_b8,
            width,
            color=colors,
            alpha=0.55,
            hatch="//",
            edgecolor="#222222",
            linewidth=0.6,
            label="B = 8 (Greedy T=0)",
        )
        _annotate_bars(ax, bars_b1, "{:.0f}")
        _annotate_bars(ax, bars_b8, "{:.0f}")
        ax.set_title(TASK_LABELS[task])
        if col_idx == 0:
            ax.set_ylabel("Steady-State Throughput (tokens/s) ↑")
        ax.set_xticks(x)
        ax.set_xticklabels([DRAFTER_LABELS[d] for d in DRAFTER_ORDER])
        ax.set_axisbelow(True)
        ax.margins(y=0.18)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return _save_figure(fig, out_dir, "step1_throughput_b1_b8")


def plot_tau_alpha_greedy_vs_sampling(df: pd.DataFrame, out_dir: Path) -> list[Path]:
    """Plot 2x2 grid: tau and alpha comparing Greedy (T=0) vs Sampling (T=0.6) at B=1."""
    configure_acl_style()
    b1 = df[(df["batch_size"] == 1) & (df["drafter"].isin(SPEC_DRAFTERS))]
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 6.4), sharex=True)

    x = np.arange(len(SPEC_DRAFTERS))
    width = 0.36
    colors = [DRAFTER_COLORS[d] for d in SPEC_DRAFTERS]

    for col_idx, task in enumerate(["sum", "math"]):
        sub = b1[b1["task"] == task]
        t0_map = sub[sub["temp_seg"] == "t0"].set_index("drafter")
        t06_map = sub[sub["temp_seg"] == "t06"].set_index("drafter")

        tau_t0 = [
            float(t0_map.loc[d, "primary_tau"]) if d in t0_map.index else np.nan
            for d in SPEC_DRAFTERS
        ]
        tau_t06 = [
            float(t06_map.loc[d, "primary_tau"]) if d in t06_map.index else np.nan
            for d in SPEC_DRAFTERS
        ]
        alp_t0 = [
            float(t0_map.loc[d, "primary_alpha"]) if d in t0_map.index else np.nan
            for d in SPEC_DRAFTERS
        ]
        alp_t06 = [
            float(t06_map.loc[d, "primary_alpha"]) if d in t06_map.index else np.nan
            for d in SPEC_DRAFTERS
        ]

        ax_tau = axes[0, col_idx]
        b_t0 = ax_tau.bar(
            x - width / 2,
            tau_t0,
            width,
            color=colors,
            edgecolor="#222222",
            linewidth=0.6,
            label="Greedy (T=0.0)",
        )
        b_t06 = ax_tau.bar(
            x + width / 2,
            tau_t06,
            width,
            color=colors,
            alpha=0.55,
            hatch="..",
            edgecolor="#222222",
            linewidth=0.6,
            label="Sampling (T=0.6, p=0.95, k=0)",
        )
        _annotate_bars(ax_tau, b_t0, "{:.2f}")
        _annotate_bars(ax_tau, b_t06, "{:.2f}")
        ax_tau.set_title(TASK_LABELS[task])
        if col_idx == 0:
            ax_tau.set_ylabel("Mean Acceptance Length (τ) ↑")
        ax_tau.set_axisbelow(True)
        ax_tau.margins(y=0.18)

        ax_alp = axes[1, col_idx]
        a_t0 = ax_alp.bar(
            x - width / 2,
            alp_t0,
            width,
            color=colors,
            edgecolor="#222222",
            linewidth=0.6,
            label="Greedy (T=0.0)",
        )
        a_t06 = ax_alp.bar(
            x + width / 2,
            alp_t06,
            width,
            color=colors,
            alpha=0.55,
            hatch="..",
            edgecolor="#222222",
            linewidth=0.6,
            label="Sampling (T=0.6, p=0.95, k=0)",
        )
        _annotate_bars(ax_alp, a_t0, "{:.2f}")
        _annotate_bars(ax_alp, a_t06, "{:.2f}")
        ax_alp.set_ylim(0, 1.15)
        if col_idx == 0:
            ax_alp.set_ylabel("Draft Acceptance Rate (α) ↑")
        ax_alp.set_xticks(x)
        ax_alp.set_xticklabels([DRAFTER_LABELS[d] for d in SPEC_DRAFTERS])
        ax_alp.set_axisbelow(True)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return _save_figure(fig, out_dir, "step1_tau_alpha_greedy_vs_sampling")


def _fmt_opt(val: float, spec: str) -> str:
    return "—" if np.isnan(val) else format(val, spec)


def export_step1_summary_tables(df: pd.DataFrame, out_dir: Path) -> list[Path]:
    """Export clean Step 1 summary tables as CSV, Markdown, and LaTeX (booktabs)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    drafter_rank = {d: i for i, d in enumerate(DRAFTER_ORDER)}
    task_rank = {"sum": 0, "math": 1}
    temp_rank = {"t0": 0, "t06": 1}

    ordered = df.copy()
    ordered["_t_rank"] = ordered["task"].map(task_rank).fillna(99)
    ordered["_b_rank"] = ordered["batch_size"]
    ordered["_tmp_rank"] = ordered["temp_seg"].map(temp_rank).fillna(99)
    ordered["_d_rank"] = ordered["drafter"].map(drafter_rank).fillna(99)
    ordered = ordered.sort_values(["_t_rank", "_b_rank", "_tmp_rank", "_d_rank"])

    records: list[dict[str, Any]] = []
    for _, r in ordered.iterrows():
        records.append(
            {
                "config_id": r["config_id"],
                "task": r["task"],
                "batch_size": int(r["batch_size"]),
                "temp": "0.0" if r["temp_seg"] == "t0" else "0.6",
                "drafter": DRAFTER_LABELS_FLAT.get(r["drafter"], r["drafter"]),
                "k_mode": r["k_mode"],
                "tpot_ms": round(float(r["primary_tpot_ms"]), 3)
                if not np.isnan(r["primary_tpot_ms"])
                else "",
                "throughput_tok_s": round(float(r["throughput_tok_s"]), 2)
                if not np.isnan(r["throughput_tok_s"])
                else "",
                "actual_speedup": round(float(r["speedup"]), 3)
                if not np.isnan(r["speedup"])
                else "",
                "tau": round(float(r["primary_tau"]), 3)
                if not np.isnan(r["primary_tau"])
                else "",
                "alpha": round(float(r["primary_alpha"]), 4)
                if not np.isnan(r["primary_alpha"])
                else "",
                "ss_valid": str(r.get("ss_valid", "")),
            }
        )

    table_df = pd.DataFrame(records)
    csv_path = out_dir / "step1_summary_table.csv"
    table_df.to_csv(csv_path, index=False, lineterminator="\n")

    md_lines = [
        "| Task | B | Temp | Drafter | K | TPOT (ms) | Throughput (tok/s) | Speedup (×) | τ | α | SS Valid |",
        "| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    tex_lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{lcc l c rrrrr}",
        r"\toprule",
        r"Task & $B$ & $T$ & Configuration & $K$ & TPOT (ms) & Thr. (tok/s) & Speedup & $\tau$ & $\alpha$ \\",
        r"\midrule",
    ]
    for _, r in ordered.iterrows():
        task_str = "Sum" if r["task"] == "sum" else "Math"
        temp_str = "0.0" if r["temp_seg"] == "t0" else "0.6"
        d_label = DRAFTER_LABELS_FLAT.get(r["drafter"], r["drafter"])
        tpot_s = _fmt_opt(float(r["primary_tpot_ms"]), ".2f")
        thr_s = _fmt_opt(float(r["throughput_tok_s"]), ".1f")
        spd_s = _fmt_opt(float(r["speedup"]), ".2f") + ("×" if not np.isnan(r["speedup"]) else "")
        tau_s = _fmt_opt(float(r["primary_tau"]), ".2f")
        alp_s = _fmt_opt(float(r["primary_alpha"]), ".3f")
        ss_v = str(r.get("ss_valid", ""))
        md_lines.append(
            f"| {task_str} | {int(r['batch_size'])} | {temp_str} | {d_label} | {r['k_mode']} | "
            f"{tpot_s} | {thr_s} | {spd_s} | {tau_s} | {alp_s} | {ss_v} |"
        )
        spd_tex = (
            f"{float(r['speedup']):.2f}$\\times$" if not np.isnan(r["speedup"]) else "--"
        )
        tex_lines.append(
            f"{task_str} & {int(r['batch_size'])} & {temp_str} & {d_label} & {r['k_mode']} & "
            f"{tpot_s.replace('—', '--')} & {thr_s.replace('—', '--')} & {spd_tex} & "
            f"{tau_s.replace('—', '--')} & {alp_s.replace('—', '--')} \\\\"
        )

    tex_lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{Step 1 BF16 Speculative Decoding results on Qwen3-8B (NVIDIA A100-40GB).}",
            r"\label{tab:step1_summary}",
            r"\end{table*}",
        ]
    )

    md_path = out_dir / "step1_summary_table.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8", newline="\n")
    tex_path = out_dir / "step1_summary_table.tex"
    tex_path.write_text("\n".join(tex_lines) + "\n", encoding="utf-8", newline="\n")
    return [csv_path, md_path, tex_path]


def generate_all_step1_artifacts(
    summary_csv: Path,
    figures_dir: Path,
    tables_dir: Path | None = None,
) -> list[Path]:
    """Generate all Step 1 figures (.pdf + .png) and summary tables (.csv/.md/.tex)."""
    df = load_step1_dataframe(summary_csv)
    if df.empty:
        raise ValueError(f"No Step 1 BF16 rows found in {summary_csv}")
    t_dir = tables_dir or figures_dir
    created: list[Path] = []
    created.extend(plot_tpot_and_speedup_b1_b8(df, figures_dir))
    created.extend(plot_throughput_b1_b8(df, figures_dir))
    created.extend(plot_tau_alpha_greedy_vs_sampling(df, figures_dir))
    created.extend(export_step1_summary_tables(df, t_dir))
    return created


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Step 1 ACL figures from system_summary.csv")
    parser.add_argument(
        "--summary-csv",
        type=Path,
        default=Path("results/system_summary.csv"),
        help="Path to results/system_summary.csv",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=Path("results/figures"),
        help="Directory to write .pdf and .png figures",
    )
    parser.add_argument(
        "--tables-dir",
        type=Path,
        default=Path("analysis/system_plots"),
        help="Directory for summary tables (default: analysis/system_plots)",
    )
    args = parser.parse_args()

    created = generate_all_step1_artifacts(args.summary_csv, args.figures_dir, args.tables_dir)
    for path in created:
        print(f"Generated: {path}")


if __name__ == "__main__":
    main()
