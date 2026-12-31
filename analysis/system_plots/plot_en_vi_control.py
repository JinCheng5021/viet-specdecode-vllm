"""Generate paired MGSM-EN-64 vs. MGSM-VI-64 cross-lingual control figures and tables.

Compares the exact same 64 Global-MGSM `sample_id`s across Vietnamese (`in_sweep64 == True`
from `results/raw/bf16__...__math.jsonl.gz`) and English (`task == math_en`) at B=1, T=0
on BF16 across `base`, `small06b`, `eagle3`, and `dspark`:
- `results/figures/step2_mgsm_en_vs_vi.{pdf,png}` (TPOT/Speedup, tau, and Pass@1)
- `analysis/system_plots/step2_mgsm_en_vs_vi_table.{csv,md,tex}`
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analysis.system_plots.plot_step1 import (
    DRAFTER_COLORS,
    DRAFTER_LABELS,
    DRAFTER_LABELS_FLAT,
    _annotate_bars,
    _fmt_opt,
    _save_figure,
    configure_acl_style,
)
from analysis.system_plots.plot_step2 import compute_b1_sweep64_metrics

EN_CTRL_SPECS: list[tuple[str, str]] = [
    ("base", "k0"),
    ("small06b", "k5"),
    ("eagle3", "k5"),
    ("dspark", "k7"),
]


def _load_sweep64_sample_ids(sweep64_jsonl: Path) -> set[str]:
    ids: set[str] = set()
    with sweep64_jsonl.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                ids.add(str(json.loads(line)["sample_id"]))
    return ids


def _compute_vi64_pass_at_1(
    math_per_sample_jsonl: Path,
    sweep64_ids: set[str],
) -> dict[str, float]:
    counts: dict[str, list[int]] = {}
    if not math_per_sample_jsonl.exists():
        return {}
    with math_per_sample_jsonl.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if str(row.get("sample_id")) not in sweep64_ids:
                continue
            cid = str(row["config_id"])
            counts.setdefault(cid, []).append(1 if row.get("is_correct") else 0)
    return {cid: (sum(vals) / len(vals) * 100.0) for cid, vals in counts.items() if vals}


def build_en_vi_control_dataframe(
    summary_csv: Path,
    raw_dir: Path,
    math_en_eval_csv: Path,
    math_vi_per_sample_jsonl: Path,
    vi_sweep64_jsonl: Path,
) -> pd.DataFrame:
    """Assemble paired VI-64 vs. EN-64 metrics across `base`, `small06b`, `eagle3`, `dspark`."""
    sys_df = pd.read_csv(summary_csv).set_index("config_id")
    en_eval = pd.read_csv(math_en_eval_csv).set_index("config_id") if math_en_eval_csv.exists() else pd.DataFrame()
    sweep64_ids = _load_sweep64_sample_ids(vi_sweep64_jsonl)
    vi64_pass = _compute_vi64_pass_at_1(math_vi_per_sample_jsonl, sweep64_ids)

    rows: list[dict[str, Any]] = []
    for drafter, k_mode in EN_CTRL_SPECS:
        vi_cid = f"bf16__{drafter}__{k_mode}__b1__ctxstd__cg__t0__math"
        en_cid = f"bf16__{drafter}__{k_mode}__b1__ctxstd__cg__t0__math_en"

        vi_raw = raw_dir / f"{vi_cid}.jsonl.gz"
        vi_s64 = compute_b1_sweep64_metrics(vi_raw) if vi_raw.exists() else {}
        vi_tpot = vi_s64.get("tpot_ms", float(sys_df.loc[vi_cid, "pr_tpot_mean_ms"]))
        vi_tau = vi_s64.get("tau", float("nan")) if drafter != "base" else float("nan")
        vi_alpha = vi_s64.get("alpha", float("nan")) if drafter != "base" else float("nan")

        en_row = sys_df.loc[en_cid]
        en_tpot = float(en_row["pr_tpot_mean_ms"])
        en_tau = float(en_row["pr_tau_mean"]) if drafter != "base" else float("nan")
        en_alpha = float(en_row["pr_alpha_mean"]) if drafter != "base" else float("nan")

        vi_p1 = vi64_pass.get(vi_cid, float("nan"))
        en_p1 = float(en_eval.loc[en_cid, "pass_at_1_pct"]) if en_cid in en_eval.index else float("nan")

        rows.append(
            {
                "drafter": drafter,
                "k_mode": k_mode,
                "label": DRAFTER_LABELS_FLAT[drafter],
                "vi64_tpot_ms": vi_tpot,
                "en64_tpot_ms": en_tpot,
                "vi64_tau": vi_tau,
                "en64_tau": en_tau,
                "vi64_alpha": vi_alpha,
                "en64_alpha": en_alpha,
                "vi64_pass_at_1_pct": vi_p1,
                "en64_pass_at_1_pct": en_p1,
            }
        )

    df = pd.DataFrame(rows)
    base_vi_tpot = float(df.loc[df["drafter"] == "base", "vi64_tpot_ms"].iloc[0])
    base_en_tpot = float(df.loc[df["drafter"] == "base", "en64_tpot_ms"].iloc[0])
    df["vi64_speedup"] = base_vi_tpot / df["vi64_tpot_ms"]
    df["en64_speedup"] = base_en_tpot / df["en64_tpot_ms"]
    df["delta_tau_en_minus_vi"] = df["en64_tau"] - df["vi64_tau"]
    df["delta_speedup_en_minus_vi"] = df["en64_speedup"] - df["vi64_speedup"]
    return df


def _annotate_bars_sized(ax: plt.Axes, bars: Any, fmt: str, fontsize: float = 11.0, offset_pts: float = 3.0) -> None:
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
            fontsize=fontsize,
        )


def plot_en_vi_control(df: pd.DataFrame, out_dir: Path) -> list[Path]:
    """Plot 3-panel paired comparison: Speedup, Mean Acceptance Length (tau), and Pass@1."""
    configure_acl_style()
    compact_labels = {
        "base": "Base\n(8B)",
        "small06b": "Small\n(0.6B)",
        "eagle3": "EAGLE\n-3",
        "dspark": "DSpark",
    }
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(9.6, 3.45),
        gridspec_kw={"width_ratios": [4.3, 2.9, 4.1], "wspace": 0.27},
    )

    # Panel 1: Speedup (all 4 configs)
    ax1 = axes[0]
    x4 = np.arange(len(df))
    w = 0.39
    colors4 = [DRAFTER_COLORS[d] for d in df["drafter"]]
    b_vi = ax1.bar(
        x4 - w / 2,
        df["vi64_speedup"],
        w,
        color=colors4,
        edgecolor="#222222",
        linewidth=0.6,
        label="Vietnamese (MGSM-VI-64)",
    )
    b_en = ax1.bar(
        x4 + w / 2,
        df["en64_speedup"],
        w,
        color=colors4,
        alpha=0.50,
        hatch="//",
        edgecolor="#222222",
        linewidth=0.6,
        label="English (MGSM-EN-64)",
    )
    for bar_vi, bar_en in zip(b_vi, b_en, strict=True):
        hv, he = bar_vi.get_height(), bar_en.get_height()
        stagger = abs(hv - he) < 0.22
        ax1.annotate(f"{hv:.2f}", xy=(bar_vi.get_x() + bar_vi.get_width() / 2, hv), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=10.5)
        ax1.annotate(f"{he:.2f}", xy=(bar_en.get_x() + bar_en.get_width() / 2, he), xytext=(0, 14 if stagger else 3), textcoords="offset points", ha="center", va="bottom", fontsize=10.5)
    ax1.axhline(1.0, color="#666666", linestyle=":", linewidth=1.1)
    ax1.set_title("Speedup vs. BF16 Base (B=1)", fontsize=11.8)
    ax1.set_ylabel("Speedup (×) ↑", fontsize=11.5)
    ax1.set_xlim(-0.55, len(df) - 0.45)
    ax1.set_xticks(x4)
    ax1.set_xticklabels([compact_labels[d] for d in df["drafter"]], fontsize=11.0)
    ax1.tick_params(axis="y", labelsize=11.0)
    ax1.margins(y=0.25)

    # Panel 2: Mean Acceptance Length tau (3 drafters)
    ax2 = axes[1]
    spec = df[df["drafter"] != "base"].reset_index(drop=True)
    x3 = np.arange(len(spec))
    colors3 = [DRAFTER_COLORS[d] for d in spec["drafter"]]
    t_vi = ax2.bar(x3 - w / 2, spec["vi64_tau"], w, color=colors3, edgecolor="#222222", linewidth=0.6)
    t_en = ax2.bar(x3 + w / 2, spec["en64_tau"], w, color=colors3, alpha=0.50, hatch="//", edgecolor="#222222", linewidth=0.6)
    for bar_vi, bar_en in zip(t_vi, t_en, strict=True):
        hv, he = bar_vi.get_height(), bar_en.get_height()
        stagger = abs(hv - he) < 0.25
        ax2.annotate(f"{hv:.2f}", xy=(bar_vi.get_x() + bar_vi.get_width() / 2, hv), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=10.5)
        ax2.annotate(f"{he:.2f}", xy=(bar_en.get_x() + bar_en.get_width() / 2, he), xytext=(0, 14 if stagger else 3), textcoords="offset points", ha="center", va="bottom", fontsize=10.5)
    ax2.set_title("Acceptance Length (τ)", fontsize=11.8)
    ax2.set_ylabel("Mean τ ↑", fontsize=11.5)
    ax2.set_xlim(-0.55, len(spec) - 0.45)
    ax2.set_xticks(x3)
    ax2.set_xticklabels([compact_labels[d] for d in spec["drafter"]], fontsize=11.0)
    ax2.tick_params(axis="y", labelsize=11.0)
    ax2.margins(y=0.25)

    # Panel 3: Pass@1 Accuracy (%) (all 4 configs)
    ax3 = axes[2]
    p_vi = ax3.bar(x4 - w / 2, df["vi64_pass_at_1_pct"], w, color=colors4, edgecolor="#222222", linewidth=0.6)
    p_en = ax3.bar(x4 + w / 2, df["en64_pass_at_1_pct"], w, color=colors4, alpha=0.50, hatch="//", edgecolor="#222222", linewidth=0.6)
    _annotate_bars_sized(ax3, p_vi, "{:.1f}", fontsize=10.5)
    _annotate_bars_sized(ax3, p_en, "{:.1f}", fontsize=10.5)
    ax3.set_ylim(75, 103)
    ax3.set_title("Reasoning Accuracy (Pass@1)", fontsize=11.8)
    ax3.set_ylabel("Pass@1 (%) ↑", fontsize=11.5)
    ax3.set_xlim(-0.55, len(df) - 0.45)
    ax3.set_xticks(x4)
    ax3.set_xticklabels([compact_labels[d] for d in df["drafter"]], fontsize=11.0)
    ax3.tick_params(axis="y", labelsize=11.0)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=11.5, bbox_to_anchor=(0.5, 1.05))
    fig.subplots_adjust(left=0.065, right=0.99, top=0.81, bottom=0.17)
    return _save_figure(fig, out_dir, "step2_mgsm_en_vs_vi")


def export_en_vi_tables(df: pd.DataFrame, out_dir: Path) -> list[Path]:
    """Export paired MGSM-EN-64 vs. MGSM-VI-64 summary table as CSV, Markdown, and LaTeX."""
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "step2_mgsm_en_vs_vi_table.csv"
    df.to_csv(csv_path, index=False, lineterminator="\n")

    md_lines = [
        "| Drafter | TPOT VI / EN (ms) | Speedup VI / EN | τ VI / EN (Δ) | α VI / EN | Pass@1 VI / EN (%) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    tex_lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{l ccccc}",
        r"\toprule",
        r"Configuration & TPOT VI / EN (ms) & Speedup VI / EN & $\tau$ VI / EN ($\Delta$) & $\alpha$ VI / EN & Pass@1 VI / EN (\%) \\",
        r"\midrule",
    ]
    for _, r in df.iterrows():
        tpot_s = f"{r['vi64_tpot_ms']:.2f} / {r['en64_tpot_ms']:.2f}"
        spd_s = f"{r['vi64_speedup']:.2f}× / {r['en64_speedup']:.2f}×"
        spd_tex = f"{r['vi64_speedup']:.2f}$\\times$ / {r['en64_speedup']:.2f}$\\times$"
        if np.isnan(r["vi64_tau"]):
            tau_s = "— / —"
            tau_tex = "-- / --"
            alp_s = "— / —"
            alp_tex = "-- / --"
        else:
            dt = r["delta_tau_en_minus_vi"]
            tau_s = f"{r['vi64_tau']:.2f} / {r['en64_tau']:.2f} ({dt:+.2f})"
            tau_tex = tau_s
            alp_s = f"{r['vi64_alpha']:.3f} / {r['en64_alpha']:.3f}"
            alp_tex = alp_s
        p1_s = f"{_fmt_opt(float(r['vi64_pass_at_1_pct']), '.2f')} / {_fmt_opt(float(r['en64_pass_at_1_pct']), '.2f')}"
        md_lines.append(f"| {r['label']} | {tpot_s} | {spd_s} | {tau_s} | {alp_s} | {p1_s} |")
        tex_lines.append(
            f"{r['label']} & {tpot_s} & {spd_tex} & {tau_tex} & {alp_tex} & {p1_s.replace('—', '--')} \\\\"
        )

    tex_lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{Paired cross-lingual comparison on the exact 64 \texttt{Global-MGSM} problems (\texttt{MGSM-VI-64} vs.\ \texttt{MGSM-EN-64}, BF16, $B{=}1, T{=}0$).}",
            r"\label{tab:mgsm_en_vi_control}",
            r"\end{table*}",
        ]
    )
    md_path = out_dir / "step2_mgsm_en_vs_vi_table.md"
    tex_path = out_dir / "step2_mgsm_en_vs_vi_table.tex"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8", newline="\n")
    tex_path.write_text("\n".join(tex_lines) + "\n", encoding="utf-8", newline="\n")
    return [csv_path, md_path, tex_path]


def generate_all_en_vi_artifacts(
    summary_csv: Path,
    raw_dir: Path,
    math_en_eval_csv: Path,
    math_vi_per_sample_jsonl: Path,
    vi_sweep64_jsonl: Path,
    figures_dir: Path,
    tables_dir: Path | None = None,
) -> list[Path]:
    """Generate paired MGSM-EN-64 vs. MGSM-VI-64 figure and tables."""
    df = build_en_vi_control_dataframe(
        summary_csv=summary_csv,
        raw_dir=raw_dir,
        math_en_eval_csv=math_en_eval_csv,
        math_vi_per_sample_jsonl=math_vi_per_sample_jsonl,
        vi_sweep64_jsonl=vi_sweep64_jsonl,
    )
    t_dir = tables_dir or figures_dir
    created: list[Path] = []
    created.extend(plot_en_vi_control(df, figures_dir))
    created.extend(export_en_vi_tables(df, t_dir))
    return created


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot paired MGSM-EN-64 vs MGSM-VI-64 control")
    parser.add_argument("--summary-csv", type=Path, default=Path("results/system_summary.csv"))
    parser.add_argument("--raw-dir", type=Path, default=Path("results/raw"))
    parser.add_argument("--math-en-csv", type=Path, default=Path("results/eval/math_en_eval_summary.csv"))
    parser.add_argument("--math-vi-per-sample", type=Path, default=Path("results/eval/math_eval_per_sample.jsonl"))
    parser.add_argument("--vi-sweep64", type=Path, default=Path("data/frozen/global_mgsm_vi_sweep64.jsonl"))
    parser.add_argument("--figures-dir", type=Path, default=Path("results/figures"))
    parser.add_argument("--tables-dir", type=Path, default=Path("analysis/system_plots"))
    args = parser.parse_args()

    created = generate_all_en_vi_artifacts(
        summary_csv=args.summary_csv,
        raw_dir=args.raw_dir,
        math_en_eval_csv=args.math_en_csv,
        math_vi_per_sample_jsonl=args.math_vi_per_sample,
        vi_sweep64_jsonl=args.vi_sweep64,
        figures_dir=args.figures_dir,
        tables_dir=args.tables_dir,
    )
    for path in created:
        print(f"Generated: {path}")


if __name__ == "__main__":
    main()
