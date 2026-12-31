"""Generate Step 2 ACL-ready figures (.pdf vector + .png 300 DPI) and summary tables.

Implements Groups 2, 3, and 4 from the Week 3 plan using `results/system_summary.csv`
and `results/raw/{config_id}.jsonl.gz` (filtering `in_sweep64 == True` for B=1 `full`
runs per docs/SCHEMA_CONTRACT.md Section 2 & Section 8):

- Group 2 (Axis 1 — Batch Size x Depth K & Adaptive Verification):
  1. `step2_batch_scaling_b1_b32.{pdf,png}`: TPOT & Actual Speedup across B in {1..32}.
  2. `step2_bk_crossover.{pdf,png}`: Depth K sweep & Speedup vs. Verification Load B*(K+1).
  3. `step2_triton_fixed_vs_adaptive.{pdf,png}`: Paired DSpark `k7triton` vs `adapt` on TRITON_ATTN.
  4. `step2_axis1_batch_k_table.{csv,md,tex}`: Summary table for Axis 1.
- Group 3 (Axis 2 — Target Quantization BF16 / W8A8 / W4A16 & Speedup Headroom):
  5. `step2_quant_tpot_throughput.{pdf,png}`: TPOT & Throughput across quant levels at B={1,8,32}.
  6. `step2_quant_headroom.{pdf,png}`: SpecDecode Speedup Headroom compression vs. Target Quant.
  7. `step2_axis2_quant_table.{csv,md,tex}`: Summary table for Axis 2.
- Group 4 (Axis 3 — CUDA Graph vs. Eager & Axis 4 — Context Length 1K..16K):
  8. `step2_cudagraph_vs_eager.{pdf,png}` (generated automatically when `cg == eager` rows exist).
  9. `step2_context_length_1k_16k.{pdf,png}` (generated automatically when `task == longctx` rows exist).
"""

from __future__ import annotations

import argparse
import gzip
import json
import logging
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analysis.system_plots.plot_step1 import (
    DRAFTER_COLORS,
    DRAFTER_LABELS_FLAT,
    TASK_LABELS,
    _annotate_bars,
    _fmt_opt,
    _save_figure,
    _to_float,
    configure_acl_style,
)
from benchmarks.metrics_scraper import parse_config_id

logger = logging.getLogger(__name__)

QUANT_ORDER: list[str] = ["bf16", "w8a8", "w4a16"]
QUANT_LABELS: dict[str, str] = {
    "bf16": "BF16",
    "w8a8": "W8A8 (INT8)",
    "w4a16": "W4A16 (INT4)",
}
QUANT_COLORS: dict[str, str] = {
    "bf16": "#4C566A",
    "w8a8": "#0072B2",
    "w4a16": "#D55E00",
}
K_INT_MAP: dict[str, int] = {
    "k0": 0,
    "k3": 3,
    "k5": 5,
    "k6": 6,
    "k7": 7,
    "k7triton": 7,
    "adapt": 7,
}
K_COLORS: dict[str, str] = {
    "k3": "#009E73",
    "k5": "#0072B2",
    "k7": "#D55E00",
    "k7triton": "#0072B2",
    "adapt": "#CC79A7",
}
CTX_ORDER: list[str] = ["ctx1k", "ctx4k", "ctx8k", "ctx16k"]
CTX_LABELS: dict[str, str] = {
    "ctx1k": "1K",
    "ctx4k": "4K",
    "ctx8k": "8K",
    "ctx16k": "16K",
}


def compute_b1_sweep64_metrics(raw_path: Path) -> dict[str, float]:
    """Compute sweep64-matched B=1 metrics by filtering `in_sweep64 == True` from a `full` raw file."""
    tpots: list[float] = []
    taus: list[float] = []
    alphas: list[float] = []
    total_gen_tokens = 0.0
    total_gen_ms = 0.0

    with gzip.open(raw_path, "rt", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("http_status") != 200 or not row.get("in_sweep64"):
                continue
            if row.get("tpot_ms") is not None:
                tpots.append(float(row["tpot_ms"]))
            if row.get("mean_acceptance_length") is not None:
                taus.append(float(row["mean_acceptance_length"]))
            if row.get("acceptance_rate") is not None:
                alphas.append(float(row["acceptance_rate"]))
            if row.get("completion_tokens") is not None and row.get("generation_time_ms") is not None:
                total_gen_tokens += float(row["completion_tokens"])
                total_gen_ms += float(row["generation_time_ms"])

    if not tpots:
        return {}
    mean_tpot = float(np.mean(tpots))
    thr = (total_gen_tokens / (total_gen_ms / 1000.0)) if total_gen_ms > 0 else (1000.0 / mean_tpot)
    return {
        "tpot_ms": mean_tpot,
        "throughput_tok_s": thr,
        "tau": float(np.mean(taus)) if taus else float("nan"),
        "alpha": float(np.mean(alphas)) if alphas else float("nan"),
        "n_sweep64": float(len(tpots)),
    }


def load_step2_dataframe(
    summary_csv: Path,
    raw_dir: Path | None = None,
) -> pd.DataFrame:
    """Load `system_summary.csv`, parse `config_id`, and align B=1 `full` runs to `in_sweep64`."""
    df = pd.read_csv(summary_csv, keep_default_na=True)
    if df.empty:
        return df

    parsed_df = pd.DataFrame([parse_config_id(cid) for cid in df["config_id"]])
    merged = pd.concat([df.reset_index(drop=True), parsed_df], axis=1)

    merged["primary_tpot_ms"] = np.where(
        merged["batch_size"] == 1,
        merged["pr_tpot_mean_ms"].map(_to_float),
        merged["ss_tpot_ms"].map(_to_float),
    )
    merged["primary_tpot_ms"] = merged["primary_tpot_ms"].fillna(
        merged["ss_tpot_ms"].map(_to_float)
    )
    merged["primary_tau"] = np.where(
        merged["batch_size"] == 1,
        merged["pr_tau_mean"].map(_to_float),
        merged["ss_mean_acceptance_len"].map(_to_float),
    )
    merged["primary_tau"] = merged["primary_tau"].fillna(
        merged["ss_mean_acceptance_len"].map(_to_float)
    )
    merged["primary_alpha"] = np.where(
        merged["batch_size"] == 1,
        merged["pr_alpha_mean"].map(_to_float),
        merged["ss_acceptance_rate"].map(_to_float),
    )
    merged["primary_alpha"] = merged["primary_alpha"].fillna(
        merged["ss_acceptance_rate"].map(_to_float)
    )
    merged["throughput_tok_s"] = merged["ss_throughput_tok_s"].map(_to_float)
    merged["sweep64_tpot_ms"] = merged["primary_tpot_ms"]
    merged["sweep64_throughput_tok_s"] = merged["throughput_tok_s"]
    merged["sweep64_tau"] = merged["primary_tau"]
    merged["sweep64_alpha"] = merged["primary_alpha"]
    merged["k_int"] = merged["k_mode"].map(K_INT_MAP).fillna(0).astype(int)

    # SCHEMA_CONTRACT §2 & §8: filter `in_sweep64 == True` for B=1 `full` runs in Step 2 sweeps
    if raw_dir is not None and raw_dir.exists():
        for idx, row in merged.iterrows():
            if row["dataset_scope"] == "full" and int(row["batch_size"]) == 1:
                raw_path = raw_dir / f"{row['config_id']}.jsonl.gz"
                if raw_path.exists():
                    s64 = compute_b1_sweep64_metrics(raw_path)
                    if s64:
                        merged.at[idx, "sweep64_tpot_ms"] = s64["tpot_ms"]
                        merged.at[idx, "sweep64_throughput_tok_s"] = s64["throughput_tok_s"]
                        if not np.isnan(s64["tau"]):
                            merged.at[idx, "sweep64_tau"] = s64["tau"]
                        if not np.isnan(s64["alpha"]):
                            merged.at[idx, "sweep64_alpha"] = s64["alpha"]

    # Compute fair same-quant speedup using sweep64-matched TPOT
    merged["sweep64_speedup"] = np.nan
    group_cols = ["target_quant", "batch_size", "ctx_seg", "cg", "temp_seg", "task"]
    for _, grp in merged.groupby(group_cols):
        base_rows = grp.loc[grp["drafter"] == "base", "sweep64_tpot_ms"]
        if base_rows.empty or np.isnan(base_rows.iloc[0]):
            continue
        base_tpot = float(base_rows.iloc[0])
        merged.loc[grp.index, "sweep64_speedup"] = base_tpot / merged.loc[grp.index, "sweep64_tpot_ms"]

    return merged


def plot_batch_scaling_b1_b32(df: pd.DataFrame, out_dir: Path) -> list[Path]:
    """Group 2A: Batch Size scaling B in {1,2,4,8,16,32} for BF16 base, small06b(k5), dspark(k7)."""
    configure_acl_style()
    sub_all = df[
        (df["target_quant"] == "bf16")
        & (df["ctx_seg"] == "ctxstd")
        & (df["cg"] == "cg")
        & (df["temp_seg"] == "t0")
        & (df["task"].isin(["sum", "math"]))
        & (
            ((df["drafter"] == "base") & (df["k_mode"] == "k0"))
            | ((df["drafter"] == "small06b") & (df["k_mode"] == "k5"))
            | ((df["drafter"] == "dspark") & (df["k_mode"] == "k7"))
        )
    ]
    if sub_all.empty:
        return []

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 6.6), sharex=True)
    batches = [1, 2, 4, 8, 16, 32]
    x_pos = np.arange(len(batches))
    series = [
        ("base", "k0", "Baseline (Qwen3-8B BF16)", "o", "-"),
        ("small06b", "k5", "Small Draft (Qwen3-0.6B, K=5)", "s", "--"),
        ("dspark", "k7", "DSpark (K=7, FlashAttn)", "^", "-"),
    ]

    for col_idx, task in enumerate(["sum", "math"]):
        tdf = sub_all[sub_all["task"] == task]
        ax_tpot = axes[0, col_idx]
        ax_spd = axes[1, col_idx]

        for drafter, k_mode, label, marker, ls in series:
            sdf = tdf[(tdf["drafter"] == drafter) & (tdf["k_mode"] == k_mode)].set_index("batch_size")
            y_tpot = [float(sdf.loc[b, "sweep64_tpot_ms"]) if b in sdf.index else np.nan for b in batches]
            y_spd = [float(sdf.loc[b, "sweep64_speedup"]) if b in sdf.index else np.nan for b in batches]
            color = DRAFTER_COLORS[drafter]
            ax_tpot.plot(x_pos, y_tpot, marker=marker, linestyle=ls, linewidth=2.0, color=color, label=label)
            ax_spd.plot(x_pos, y_spd, marker=marker, linestyle=ls, linewidth=2.0, color=color, label=label)
            for xi, ys in zip(x_pos, y_spd, strict=True):
                if drafter != "base" and not np.isnan(ys):
                    ax_spd.annotate(
                        f"{ys:.2f}×",
                        xy=(xi, ys),
                        xytext=(0, 5 if drafter == "dspark" else -12),
                        textcoords="offset points",
                        ha="center",
                        fontsize=7.5,
                        color=color,
                    )

        ax_tpot.set_title(TASK_LABELS[task])
        if col_idx == 0:
            ax_tpot.set_ylabel("TPOT (ms / token) ↓")
            ax_spd.set_ylabel("Actual Speedup vs. BF16 Base (×) ↑")
        ax_spd.axhline(1.0, color="#666666", linestyle=":", linewidth=1.2)
        ax_spd.set_xticks(x_pos)
        ax_spd.set_xticklabels([str(b) for b in batches])
        ax_spd.set_xlabel("Concurrent Batch Size (B)")
        ax_spd.margins(y=0.18)
        ax_tpot.margins(y=0.14)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return _save_figure(fig, out_dir, "step2_batch_scaling_b1_b32")


def plot_bk_crossover(df: pd.DataFrame, out_dir: Path) -> list[Path]:
    """Group 2B: Depth K sweep (K in {3,5,7}) and Speedup vs. Verification Load B*(K+1)."""
    configure_acl_style()
    sub = df[
        (df["target_quant"] == "bf16")
        & (df["ctx_seg"] == "ctxstd")
        & (df["cg"] == "cg")
        & (df["temp_seg"] == "t0")
        & (df["task"].isin(["sum", "math"]))
        & (df["drafter"].isin(["small06b", "dspark"]))
        & (df["k_mode"].isin(["k3", "k5", "k7"]))
    ].copy()
    if sub.empty:
        return []

    sub["bk_tokens"] = sub["batch_size"] * (sub["k_int"] + 1)
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 6.8))

    # Top row: Grouped bar of Speedup at B=32 (and B=16 for dspark / B=8 for small06b) by K
    for col_idx, task in enumerate(["sum", "math"]):
        ax_top = axes[0, col_idx]
        tdf = sub[sub["task"] == task]
        groups = [
            ("small06b", 1, "Small06B\nB=1"),
            ("small06b", 8, "Small06B\nB=8"),
            ("small06b", 32, "Small06B\nB=32"),
            ("dspark", 16, "DSpark\nB=16"),
            ("dspark", 32, "DSpark\nB=32"),
        ]
        x = np.arange(len(groups))
        width = 0.25
        for k_idx, k_mode in enumerate(["k3", "k5", "k7"]):
            vals = []
            for drafter, b_val, _ in groups:
                hit = tdf[(tdf["drafter"] == drafter) & (tdf["batch_size"] == b_val) & (tdf["k_mode"] == k_mode)]
                vals.append(float(hit["sweep64_speedup"].iloc[0]) if not hit.empty else np.nan)
            bars = ax_top.bar(
                x + (k_idx - 1) * width,
                vals,
                width,
                color=K_COLORS[k_mode],
                edgecolor="#222222",
                linewidth=0.5,
                label=f"K = {K_INT_MAP[k_mode]}",
            )
            _annotate_bars(ax_top, bars, "{:.2f}")
        ax_top.axhline(1.0, color="#666666", linestyle=":", linewidth=1.1)
        ax_top.set_title(TASK_LABELS[task])
        if col_idx == 0:
            ax_top.set_ylabel("Speedup vs. BF16 Base (×) ↑")
        ax_top.set_xticks(x)
        ax_top.set_xticklabels([g[2] for g in groups], fontsize=8.0)
        ax_top.margins(y=0.20)

        # Bottom row: Speedup vs. Verification Load B * (K + 1) (log2 scale on X)
        ax_bot = axes[1, col_idx]
        for drafter, marker in [("small06b", "s"), ("dspark", "^")]:
            for k_mode, ls in [("k3", ":"), ("k5", "--"), ("k7", "-")]:
                pts = tdf[(tdf["drafter"] == drafter) & (tdf["k_mode"] == k_mode)].sort_values("bk_tokens")
                if pts.empty:
                    continue
                ax_bot.plot(
                    pts["bk_tokens"],
                    pts["sweep64_speedup"],
                    marker=marker,
                    linestyle=ls,
                    linewidth=1.8,
                    markersize=5.5,
                    color=DRAFTER_COLORS[drafter],
                    alpha=0.95 if k_mode == "k7" else (0.75 if k_mode == "k5" else 0.55),
                    label=f"{'Small06B' if drafter == 'small06b' else 'DSpark'} K={K_INT_MAP[k_mode]}",
                )
        ax_bot.axhline(1.0, color="#CC0000", linestyle="--", linewidth=1.2, label="Break-even (1.0×)")
        ax_bot.set_xscale("log", base=2)
        ax_bot.set_xlabel("Verification Load: B × (K + 1) tokens / step (log₂)")
        if col_idx == 0:
            ax_bot.set_ylabel("Speedup vs. BF16 Base (×) ↑")
        ax_bot.margins(y=0.14)
        if col_idx == 1:
            ax_bot.legend(loc="lower left", fontsize=7.5, ncol=2, frameon=True, framealpha=0.9)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return _save_figure(fig, out_dir, "step2_bk_crossover")


def plot_triton_fixed_vs_adaptive(df: pd.DataFrame, out_dir: Path) -> list[Path]:
    """Group 2C: Paired DSpark Fixed-K=7 (`k7triton`) vs Adaptive (`adapt`) on TRITON_ATTN."""
    configure_acl_style()
    sub = df[
        (df["target_quant"] == "bf16")
        & (df["drafter"] == "dspark")
        & (df["k_mode"].isin(["k7triton", "adapt"]))
        & (df["ctx_seg"] == "ctxstd")
        & (df["cg"] == "cg")
        & (df["temp_seg"] == "t0")
        & (df["task"].isin(["sum", "math"]))
    ]
    if sub.empty:
        return []

    batches = [1, 2, 4, 8, 16, 32]
    x_pos = np.arange(len(batches))
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 4.35), sharex=True)

    for col_idx, task in enumerate(["sum", "math"]):
        tdf = sub[sub["task"] == task]
        ax_tpot = axes[0, col_idx]
        ax_spd = axes[1, col_idx]

        k7_df = tdf[tdf["k_mode"] == "k7triton"].set_index("batch_size")
        ad_df = tdf[tdf["k_mode"] == "adapt"].set_index("batch_size")
        for k_mode, label, marker, ls in [
            ("k7triton", "DSpark Fixed-K=7 (TRITON_ATTN)", "o", "--"),
            ("adapt", "DSpark Adaptive Verification (TRITON_ATTN)", "D", "-"),
        ]:
            kdf = k7_df if k_mode == "k7triton" else ad_df
            other_df = ad_df if k_mode == "k7triton" else k7_df
            y_tpot = [float(kdf.loc[b, "sweep64_tpot_ms"]) if b in kdf.index else np.nan for b in batches]
            y_spd = [float(kdf.loc[b, "sweep64_speedup"]) if b in kdf.index else np.nan for b in batches]
            color = K_COLORS[k_mode]
            ax_tpot.plot(x_pos, y_tpot, marker=marker, linestyle=ls, linewidth=2.0, color=color, label=label)
            ax_spd.plot(x_pos, y_spd, marker=marker, linestyle=ls, linewidth=2.0, color=color, label=label)
            for xi, b, ys in zip(x_pos, batches, y_spd, strict=True):
                if not np.isnan(ys):
                    other_y = float(other_df.loc[b, "sweep64_speedup"]) if b in other_df.index else np.nan
                    above = np.isnan(other_y) or ys >= other_y
                    ax_spd.annotate(
                        f"{ys:.2f}×",
                        xy=(xi, ys),
                        xytext=(0, 7 if above else -15),
                        textcoords="offset points",
                        ha="center",
                        fontsize=10.0,
                        color=color,
                    )

        ax_tpot.set_title(TASK_LABELS[task], fontsize=11.8)
        if col_idx == 0:
            ax_tpot.set_ylabel("TPOT (ms/tok) ↓", fontsize=11.0)
            ax_spd.set_ylabel("Speedup (×) ↑", fontsize=11.0)
        ax_tpot.tick_params(labelsize=10.5)
        ax_spd.tick_params(labelsize=10.5)
        ax_spd.axhline(1.0, color="#666666", linestyle=":", linewidth=1.2)
        ax_spd.set_xlim(-0.45, len(batches) - 0.55)
        ax_spd.set_xticks(x_pos)
        ax_spd.set_xticklabels([str(b) for b in batches], fontsize=10.5)
        ax_spd.set_xlabel("Concurrent Batch Size (B)", fontsize=11.0)
        ax_spd.margins(y=0.26)
        ax_tpot.margins(y=0.16)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=2,
        frameon=False,
        fontsize=10.5,
        bbox_to_anchor=(0.5, 1.03),
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return _save_figure(fig, out_dir, "step2_triton_fixed_vs_adaptive")


def plot_quant_tpot_and_headroom(df: pd.DataFrame, out_dir: Path) -> list[Path]:
    """Group 3: Target Quantization (BF16/W8A8/W4A16) TPOT, Throughput & Speedup Headroom."""
    configure_acl_style()
    sub = df[
        (df["target_quant"].isin(QUANT_ORDER))
        & (df["ctx_seg"] == "ctxstd")
        & (df["cg"] == "cg")
        & (df["temp_seg"] == "t0")
        & (df["task"].isin(["sum", "math"]))
        & (df["batch_size"].isin([1, 8, 32]))
        & (
            ((df["drafter"] == "base") & (df["k_mode"] == "k0"))
            | ((df["drafter"] == "small06b") & (df["k_mode"] == "k5"))
            | ((df["drafter"] == "dspark") & (df["k_mode"] == "k7"))
        )
    ]
    if sub.empty:
        return []

    created: list[Path] = []

    # Figure 3A: Absolute TPOT (B=1) and Throughput (B=32) across Quant x Drafter
    fig1, axes1 = plt.subplots(2, 2, figsize=(11.5, 6.6), sharex=True)
    x = np.arange(len(QUANT_ORDER))
    width = 0.25
    drafters = [("base", "Base (Target-only)"), ("small06b", "Small06B (K=5)"), ("dspark", "DSpark (K=7)")]

    for col_idx, task in enumerate(["sum", "math"]):
        tdf = sub[sub["task"] == task]
        ax_b1 = axes1[0, col_idx]
        ax_b32 = axes1[1, col_idx]

        for d_idx, (drafter, label) in enumerate(drafters):
            vals_tpot = []
            vals_thr = []
            for q in QUANT_ORDER:
                r1 = tdf[(tdf["target_quant"] == q) & (tdf["drafter"] == drafter) & (tdf["batch_size"] == 1)]
                r32 = tdf[(tdf["target_quant"] == q) & (tdf["drafter"] == drafter) & (tdf["batch_size"] == 32)]
                vals_tpot.append(float(r1["sweep64_tpot_ms"].iloc[0]) if not r1.empty else np.nan)
                vals_thr.append(float(r32["sweep64_throughput_tok_s"].iloc[0]) if not r32.empty else np.nan)

            b1_bars = ax_b1.bar(
                x + (d_idx - 1) * width,
                vals_tpot,
                width,
                color=DRAFTER_COLORS[drafter],
                edgecolor="#222222",
                linewidth=0.5,
                label=label,
            )
            b32_bars = ax_b32.bar(
                x + (d_idx - 1) * width,
                vals_thr,
                width,
                color=DRAFTER_COLORS[drafter],
                edgecolor="#222222",
                linewidth=0.5,
                label=label,
            )
            _annotate_bars(ax_b1, b1_bars, "{:.1f}")
            _annotate_bars(ax_b32, b32_bars, "{:.0f}")

        ax_b1.set_title(TASK_LABELS[task])
        if col_idx == 0:
            ax_b1.set_ylabel("B=1 TPOT (ms / token) ↓")
            ax_b32.set_ylabel("B=32 Throughput (tokens/s) ↑")
        ax_b32.set_xticks(x)
        ax_b32.set_xticklabels([QUANT_LABELS[q] for q in QUANT_ORDER])
        ax_b1.margins(y=0.20)
        ax_b32.margins(y=0.20)

    handles, labels = axes1[0, 0].get_legend_handles_labels()
    fig1.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig1.tight_layout(rect=(0, 0, 1, 0.96))
    created.extend(_save_figure(fig1, out_dir, "step2_quant_tpot_throughput"))

    # Figure 3B: Speedup Headroom compression vs. same-quant baseline across B={1, 8, 32}
    fig2, axes2 = plt.subplots(1, 2, figsize=(11.5, 4.3), sharey=True)
    x_b = np.arange(3)
    batches = [1, 8, 32]
    for col_idx, task in enumerate(["sum", "math"]):
        ax = axes2[col_idx]
        tdf = sub[sub["task"] == task]
        for q in QUANT_ORDER:
            for drafter, ls, marker in [("dspark", "-", "^"), ("small06b", "--", "s")]:
                qdf = tdf[(tdf["target_quant"] == q) & (tdf["drafter"] == drafter)].set_index("batch_size")
                ys = [float(qdf.loc[b, "sweep64_speedup"]) if b in qdf.index else np.nan for b in batches]
                lbl = f"{QUANT_LABELS[q]} + {'DSpark' if drafter == 'dspark' else 'Small06B'}"
                ax.plot(x_b, ys, marker=marker, linestyle=ls, linewidth=1.9, color=QUANT_COLORS[q], label=lbl)
                if drafter == "dspark":
                    y_off = 7 if q == "bf16" else (-12 if q == "w4a16" else (-12 if task == "sum" else 5))
                    for xi, yv in zip(x_b, ys, strict=True):
                        if not np.isnan(yv):
                            ax.annotate(
                                f"{yv:.2f}×",
                                xy=(xi, yv),
                                xytext=(0, y_off),
                                textcoords="offset points",
                                ha="center",
                                fontsize=7.5,
                                color=QUANT_COLORS[q],
                            )
        ax.axhline(1.0, color="#CC0000", linestyle=":", linewidth=1.2)
        ax.set_title(TASK_LABELS[task])
        ax.set_xticks(x_b)
        ax.set_xticklabels([f"B = {b}" for b in batches])
        ax.set_xlabel("Concurrent Batch Size")
        if col_idx == 0:
            ax.set_ylabel("Internal SpecDecode Speedup vs. Same-Quant Base (×) ↑")
        ax.margins(y=0.16)

    handles2, labels2 = axes2[0].get_legend_handles_labels()
    fig2.legend(handles2, labels2, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.07))
    fig2.tight_layout(rect=(0, 0, 1, 0.92))
    created.extend(_save_figure(fig2, out_dir, "step2_quant_headroom"))
    return created


def plot_cudagraph_vs_eager(df: pd.DataFrame, out_dir: Path) -> list[Path]:
    """Group 4A: CUDA Graph (`cg`) vs. Eager (`eager`) comparison at B={1, 8}."""
    eager_rows = df[df["cg"] == "eager"]
    if eager_rows.empty:
        logger.info("No `cg == eager` rows found in system_summary.csv; skipping CUDA Graph plot.")
        return []

    configure_acl_style()
    keys = set(zip(eager_rows["target_quant"], eager_rows["drafter"], eager_rows["k_mode"], eager_rows["batch_size"], eager_rows["task"], strict=True))
    paired = df[
        df.apply(
            lambda r: (r["target_quant"], r["drafter"], r["k_mode"], r["batch_size"], r["task"]) in keys
            and r["ctx_seg"] == "ctxstd"
            and r["temp_seg"] == "t0",
            axis=1,
        )
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2))
    for col_idx, task in enumerate(["sum", "math"]):
        ax = axes[col_idx]
        tdf = paired[paired["task"] == task]
        if tdf.empty:
            ax.set_visible(False)
            continue
        configs = sorted(
            {(r["drafter"], r["k_mode"], int(r["batch_size"])) for _, r in tdf.iterrows()},
            key=lambda t: (t[2], ["base", "small06b", "dspark"].index(t[0]) if t[0] in ["base", "small06b", "dspark"] else 9),
        )
        x = np.arange(len(configs))
        width = 0.36
        cg_vals = []
        eg_vals = []
        for d, k, b in configs:
            rcg = tdf[(tdf["drafter"] == d) & (tdf["k_mode"] == k) & (tdf["batch_size"] == b) & (tdf["cg"] == "cg")]
            reg = tdf[(tdf["drafter"] == d) & (tdf["k_mode"] == k) & (tdf["batch_size"] == b) & (tdf["cg"] == "eager")]
            cg_vals.append(float(rcg["sweep64_tpot_ms"].iloc[0]) if not rcg.empty else np.nan)
            eg_vals.append(float(reg["sweep64_tpot_ms"].iloc[0]) if not reg.empty else np.nan)

        b_cg = ax.bar(x - width / 2, cg_vals, width, color="#0072B2", edgecolor="#222222", linewidth=0.5, label="Full CUDA Graph")
        b_eg = ax.bar(x + width / 2, eg_vals, width, color="#E69F00", hatch="//", edgecolor="#222222", linewidth=0.5, label="Eager (--enforce-eager)")
        _annotate_bars(ax, b_cg, "{:.1f}")
        _annotate_bars(ax, b_eg, "{:.1f}")
        ax.set_title(TASK_LABELS[task])
        if col_idx == 0:
            ax.set_ylabel("TPOT (ms / token) ↓")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{d}\n(B={b})" for d, _, b in configs], fontsize=8.0)
        ax.margins(y=0.18)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return _save_figure(fig, out_dir, "step2_cudagraph_vs_eager")


def plot_context_length_sweep(df: pd.DataFrame, out_dir: Path) -> list[Path]:
    """Group 4B: Context Length Sweep (1K, 4K, 8K, 16K) at B={1, 4}."""
    lctx = df[(df["task"] == "longctx") & (df["ctx_seg"].isin(CTX_ORDER))]
    if lctx.empty:
        logger.info("No `task == longctx` rows found in system_summary.csv; skipping Context Length plot.")
        return []

    configure_acl_style()
    batches = sorted(lctx["batch_size"].unique())
    n_cols = max(1, len(batches))
    fig, axes = plt.subplots(2, n_cols, figsize=(5.8 * n_cols, 6.2), sharex=True, squeeze=False)
    x = np.arange(len(CTX_ORDER))

    for col_idx, b_val in enumerate(batches):
        bdf = lctx[lctx["batch_size"] == b_val]
        ax_tpot = axes[0, col_idx]
        ax_spd = axes[1, col_idx]
        for drafter in ["base", "small06b", "dspark"]:
            ddf = bdf[bdf["drafter"] == drafter]
            if ddf.empty:
                continue
            ddf_map = ddf.set_index("ctx_seg")
            y_tpot = [float(ddf_map.loc[c, "primary_tpot_ms"]) if c in ddf_map.index else np.nan for c in CTX_ORDER]
            y_spd = [float(ddf_map.loc[c, "sweep64_speedup"]) if c in ddf_map.index else np.nan for c in CTX_ORDER]
            color = DRAFTER_COLORS[drafter]
            label = DRAFTER_LABELS_FLAT[drafter]
            ax_tpot.plot(x, y_tpot, marker="o", linewidth=2.0, color=color, label=label)
            ax_spd.plot(x, y_spd, marker="o", linewidth=2.0, color=color, label=label)

        ax_tpot.set_title(f"Long-Context Sweep (B = {b_val})")
        if col_idx == 0:
            ax_tpot.set_ylabel("TPOT (ms / token) ↓")
            ax_spd.set_ylabel("Speedup vs. Base (×) ↑")
        ax_spd.axhline(1.0, color="#666666", linestyle=":", linewidth=1.1)
        ax_spd.set_xticks(x)
        ax_spd.set_xticklabels([CTX_LABELS[c] for c in CTX_ORDER])
        ax_spd.set_xlabel("Input Context Length (tokens)")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return _save_figure(fig, out_dir, "step2_context_length_1k_16k")


def _export_table_bundle(
    df: pd.DataFrame,
    out_dir: Path,
    stem: str,
    caption: str,
    label: str,
) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    md_lines = [
        "| Quant | Task | B | Drafter | K | TPOT (ms) | Throughput (tok/s) | Speedup (×) | τ | α |",
        "| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    tex_lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{llcl c rrrrr}",
        r"\toprule",
        r"Quant & Task & $B$ & Drafter & $K$ & TPOT (ms) & Thr. (tok/s) & Speedup & $\tau$ & $\alpha$ \\",
        r"\midrule",
    ]
    for _, r in df.iterrows():
        q_lbl = QUANT_LABELS.get(r["target_quant"], r["target_quant"])
        t_lbl = "Sum" if r["task"] == "sum" else ("Math" if r["task"] == "math" else str(r["task"]))
        d_lbl = DRAFTER_LABELS_FLAT.get(r["drafter"], r["drafter"])
        tpot = float(r["sweep64_tpot_ms"])
        thr = float(r["sweep64_throughput_tok_s"])
        spd = float(r["sweep64_speedup"])
        tau = float(r["sweep64_tau"])
        alp = float(r["sweep64_alpha"])
        records.append(
            {
                "config_id": r["config_id"],
                "target_quant": r["target_quant"],
                "task": r["task"],
                "batch_size": int(r["batch_size"]),
                "drafter": r["drafter"],
                "k_mode": r["k_mode"],
                "tpot_ms": round(tpot, 3) if not np.isnan(tpot) else "",
                "throughput_tok_s": round(thr, 2) if not np.isnan(thr) else "",
                "speedup": round(spd, 3) if not np.isnan(spd) else "",
                "tau": round(tau, 3) if not np.isnan(tau) else "",
                "alpha": round(alp, 4) if not np.isnan(alp) else "",
            }
        )
        spd_s = f"{spd:.2f}×" if not np.isnan(spd) else "—"
        spd_tex = f"{spd:.2f}$\\times$" if not np.isnan(spd) else "--"
        md_lines.append(
            f"| {q_lbl} | {t_lbl} | {int(r['batch_size'])} | {d_lbl} | {r['k_mode']} | "
            f"{_fmt_opt(tpot, '.2f')} | {_fmt_opt(thr, '.1f')} | {spd_s} | "
            f"{_fmt_opt(tau, '.2f')} | {_fmt_opt(alp, '.3f')} |"
        )
        tex_lines.append(
            f"{q_lbl} & {t_lbl} & {int(r['batch_size'])} & {d_lbl} & {r['k_mode']} & "
            f"{_fmt_opt(tpot, '.2f').replace('—', '--')} & {_fmt_opt(thr, '.1f').replace('—', '--')} & "
            f"{spd_tex} & {_fmt_opt(tau, '.2f').replace('—', '--')} & "
            f"{_fmt_opt(alp, '.3f').replace('—', '--')} \\\\"
        )

    tex_lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            f"\\caption{{{caption}}}",
            f"\\label{{{label}}}",
            r"\end{table*}",
        ]
    )
    csv_path = out_dir / f"{stem}.csv"
    md_path = out_dir / f"{stem}.md"
    tex_path = out_dir / f"{stem}.tex"
    pd.DataFrame(records).to_csv(csv_path, index=False, lineterminator="\n")
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8", newline="\n")
    tex_path.write_text("\n".join(tex_lines) + "\n", encoding="utf-8", newline="\n")
    return [csv_path, md_path, tex_path]


def generate_all_step2_artifacts(
    summary_csv: Path,
    figures_dir: Path,
    tables_dir: Path | None = None,
    raw_dir: Path | None = None,
) -> list[Path]:
    """Generate all available Step 2 figures and tables from `system_summary.csv`."""
    df = load_step2_dataframe(summary_csv, raw_dir=raw_dir)
    if df.empty:
        raise ValueError(f"Empty summary CSV: {summary_csv}")

    t_dir = tables_dir or figures_dir
    created: list[Path] = []
    created.extend(plot_batch_scaling_b1_b32(df, figures_dir))
    created.extend(plot_bk_crossover(df, figures_dir))
    created.extend(plot_triton_fixed_vs_adaptive(df, figures_dir))
    created.extend(plot_quant_tpot_and_headroom(df, figures_dir))
    created.extend(plot_cudagraph_vs_eager(df, figures_dir))
    created.extend(plot_context_length_sweep(df, figures_dir))

    # Export clean summary tables for Axis 1 (BF16 Batch x K + Adaptive) and Axis 2 (Quant)
    axis1 = df[
        (df["target_quant"] == "bf16")
        & (df["ctx_seg"] == "ctxstd")
        & (df["cg"] == "cg")
        & (df["temp_seg"] == "t0")
        & (df["task"].isin(["sum", "math"]))
        & (df["drafter"].isin(["base", "small06b", "dspark"]))
    ].sort_values(["task", "batch_size", "drafter", "k_mode"])
    if not axis1.empty:
        created.extend(
            _export_table_bundle(
                axis1,
                t_dir,
                "step2_axis1_batch_k_table",
                "Step 2 Axis 1 (Batch Size, Depth K, and Adaptive Verification) on BF16 Qwen3-8B.",
                "tab:step2_axis1",
            )
        )

    axis2 = df[
        (df["target_quant"].isin(QUANT_ORDER))
        & (df["ctx_seg"] == "ctxstd")
        & (df["cg"] == "cg")
        & (df["temp_seg"] == "t0")
        & (df["task"].isin(["sum", "math"]))
        & (df["batch_size"].isin([1, 8, 32]))
        & (
            ((df["drafter"] == "base") & (df["k_mode"] == "k0"))
            | ((df["drafter"] == "small06b") & (df["k_mode"] == "k5"))
            | ((df["drafter"] == "dspark") & (df["k_mode"] == "k7"))
        )
    ].sort_values(["task", "target_quant", "batch_size", "drafter"])
    if not axis2.empty:
        created.extend(
            _export_table_bundle(
                axis2,
                t_dir,
                "step2_axis2_quant_table",
                "Step 2 Axis 2 (Target Quantization BF16 / W8A8 / W4A16) at B in {1, 8, 32}.",
                "tab:step2_axis2",
            )
        )

    return created


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Step 2 ACL figures from system_summary.csv")
    parser.add_argument("--summary-csv", type=Path, default=Path("results/system_summary.csv"))
    parser.add_argument("--raw-dir", type=Path, default=Path("results/raw"))
    parser.add_argument("--figures-dir", type=Path, default=Path("results/figures"))
    parser.add_argument("--tables-dir", type=Path, default=Path("analysis/system_plots"))
    args = parser.parse_args()

    created = generate_all_step2_artifacts(
        summary_csv=args.summary_csv,
        figures_dir=args.figures_dir,
        tables_dir=args.tables_dir,
        raw_dir=args.raw_dir,
    )
    for path in created:
        print(f"Generated: {path}")


if __name__ == "__main__":
    main()
