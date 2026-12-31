"""Generate Step 3 Speed-Quality Pareto Frontier figures (.pdf + .png) and tables.

Implements Section 7.1 of docs/SCHEMA_CONTRACT.md:
- Combines B=1 T=0 throughput/TPOT from `results/system_summary.csv` with NLP quality
  scores from:
    - `results/eval/math_eval_summary.csv` (Pass@1 %)
    - `results/eval/sum_rouge_summary.csv` (ROUGE-L F1)
    - `results/eval/sum_judge_summary.csv` (Gemini Judge Overall 1..5)
- Follows the lossless inheritance rule: `bf16__dspark` (Best BF16 Drafter) inherits
  `bf16__base` quality scores when not separately scored by Gemini Judge / ROUGE
  (after Part 3A confirms lossless equivalence).
- Highlights the Pareto-optimal frontier across 3 panels and exports clean tables.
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

from analysis.system_plots.plot_step1 import _fmt_opt, _save_figure, configure_acl_style
from benchmarks.metrics_scraper import parse_config_id

PARETO_STYLE: dict[tuple[str, str], tuple[str, str, str]] = {
    ("bf16", "base"): ("BF16 Base", "#4C566A", "o"),
    ("bf16", "dspark"): ("BF16 + DSpark (K=7)", "#009E73", "^"),
    ("w8a8", "dspark"): ("W8A8 + DSpark (K=7)", "#0072B2", "s"),
    ("w4a16", "dspark"): ("W4A16 + DSpark (K=7)", "#D55E00", "D"),
    ("bf16", "small06b"): ("BF16 + Small06B (K=5)", "#E69F00", "v"),
}


def compute_pareto_mask(xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Return boolean mask of points on the maximize-X, maximize-Y Pareto frontier."""
    n = len(xs)
    is_pareto = np.ones(n, dtype=bool)
    for i in range(n):
        if np.isnan(xs[i]) or np.isnan(ys[i]):
            is_pareto[i] = False
            continue
        for j in range(n):
            if i == j or np.isnan(xs[j]) or np.isnan(ys[j]):
                continue
            if xs[j] >= xs[i] and ys[j] >= ys[i] and (xs[j] > xs[i] or ys[j] > ys[i]):
                is_pareto[i] = False
                break
    return is_pareto


def build_pareto_dataframe(
    summary_csv: Path,
    math_csv: Path | None = None,
    rouge_csv: Path | None = None,
    judge_csv: Path | None = None,
    best_bf16_drafter: str = "dspark",
    best_bf16_k: str = "k7",
    allow_judge_inheritance: bool = True,
) -> pd.DataFrame:
    """Join B=1 T=0 speeds with Math Pass@1, ROUGE-L, and Gemini Judge quality scores."""
    sys_df = pd.read_csv(summary_csv)
    parsed = pd.DataFrame([parse_config_id(cid) for cid in sys_df["config_id"]])
    sys_df = pd.concat([sys_df.reset_index(drop=True), parsed], axis=1)
    sys_b1 = sys_df[
        (sys_df["batch_size"] == 1)
        & (sys_df["temp_seg"] == "t0")
        & (sys_df["ctx_seg"] == "ctxstd")
        & (sys_df["cg"] == "cg")
    ].copy()
    sys_b1["speed_tok_s"] = 1000.0 / pd.to_numeric(sys_b1["pr_tpot_mean_ms"], errors="coerce")

    math_map: dict[str, float] = {}
    if math_csv and math_csv.exists():
        mdf = pd.read_csv(math_csv)
        math_map = dict(zip(mdf["config_id"], pd.to_numeric(mdf["pass_at_1_pct"], errors="coerce"), strict=True))

    rouge_map: dict[str, float] = {}
    if rouge_csv and rouge_csv.exists():
        rdf = pd.read_csv(rouge_csv)
        rouge_map = dict(zip(rdf["config_id"], pd.to_numeric(rdf["rougel_f1"], errors="coerce"), strict=True))

    judge_map: dict[str, float] = {}
    if judge_csv and judge_csv.exists():
        jdf = pd.read_csv(judge_csv)
        judge_map = dict(zip(jdf["config_id"], pd.to_numeric(jdf["overall_mean"], errors="coerce"), strict=True))

    # Canonical Pareto points: BF16 Base, BF16 + Best Drafter, W8A8 + Best Drafter, W4A16 + Best Drafter
    target_configs = [
        ("bf16", "base", "k0"),
        ("bf16", best_bf16_drafter, best_bf16_k),
        ("w8a8", best_bf16_drafter, best_bf16_k),
        ("w4a16", best_bf16_drafter, best_bf16_k),
    ]

    bf16_base_math_id = "bf16__base__k0__b1__ctxstd__cg__t0__math"
    bf16_base_sum_id = "bf16__base__k0__b1__ctxstd__cg__t0__sum"

    rows: list[dict[str, Any]] = []
    for quant, drafter, k_mode in target_configs:
        sum_id = f"{quant}__{drafter}__{k_mode}__b1__ctxstd__cg__t0__sum"
        math_id = f"{quant}__{drafter}__{k_mode}__b1__ctxstd__cg__t0__math"
        s_hit = sys_b1[sys_b1["config_id"] == sum_id]
        m_hit = sys_b1[sys_b1["config_id"] == math_id]

        sum_speed = float(s_hit["speed_tok_s"].iloc[0]) if not s_hit.empty else float("nan")
        math_speed = float(m_hit["speed_tok_s"].iloc[0]) if not m_hit.empty else float("nan")

        # Lossless inheritance for BF16 + Best Drafter when not separately scored
        is_bf16_spec = quant == "bf16" and drafter == best_bf16_drafter
        pass1 = math_map.get(math_id, math_map.get(bf16_base_math_id, float("nan")) if is_bf16_spec else float("nan"))
        rougel = rouge_map.get(sum_id, rouge_map.get(bf16_base_sum_id, float("nan")) if is_bf16_spec else float("nan"))
        judge = judge_map.get(
            sum_id,
            judge_map.get(bf16_base_sum_id, float("nan"))
            if (is_bf16_spec and allow_judge_inheritance)
            else float("nan"),
        )

        if all(np.isnan(v) for v in (pass1, rougel, judge)):
            continue

        label = PARETO_STYLE.get((quant, drafter), (f"{quant.upper()} {drafter}", "#333333", "o"))[0]
        rows.append(
            {
                "label": label,
                "target_quant": quant,
                "drafter": drafter,
                "k_mode": k_mode,
                "sum_speed_tok_s": sum_speed,
                "math_speed_tok_s": math_speed,
                "math_pass_at_1_pct": pass1,
                "sum_rougel_f1": rougel,
                "sum_judge_overall": judge,
            }
        )
    return pd.DataFrame(rows)


def plot_pareto_frontier(df: pd.DataFrame, out_dir: Path) -> list[Path]:
    """Plot 3-panel Speed-Quality Pareto Frontier (Math Pass@1, Sum ROUGE-L, Sum Judge)."""
    configure_acl_style()
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3))

    panels = [
        ("math_speed_tok_s", "math_pass_at_1_pct", "Math Speed (tok/s, B=1) ↑", "Math Pass@1 (%) ↑", "Global-MGSM (Math)"),
        ("sum_speed_tok_s", "sum_rougel_f1", "Sum Speed (tok/s, B=1) ↑", "ROUGE-L F1 (%) ↑", "XL-Sum (ROUGE-L)"),
        ("sum_speed_tok_s", "sum_judge_overall", "Sum Speed (tok/s, B=1) ↑", "Gemini Judge (1–5) ↑", "XL-Sum (LLM Judge)"),
    ]

    for ax, (x_col, y_col, x_lbl, y_lbl, title) in zip(axes, panels, strict=True):
        xs = df[x_col].to_numpy(dtype=float)
        ys = df[y_col].to_numpy(dtype=float)
        p_mask = compute_pareto_mask(xs, ys)
        is_judge = y_col == "sum_judge_overall"
        valid_order = {
            row_idx: rank
            for rank, row_idx in enumerate(
                sorted(
                    (i for i in range(len(xs)) if not np.isnan(xs[i]) and not np.isnan(ys[i])),
                    key=lambda i: xs[i],
                )
            )
        }

        if is_judge:
            ax.axhline(5.0, color="#94A3B8", linestyle=":", linewidth=0.9, zorder=1)

        for idx, r in df.iterrows():
            xv, yv = float(r[x_col]), float(r[y_col])
            if np.isnan(xv) or np.isnan(yv):
                continue
            _, color, marker = PARETO_STYLE.get((r["target_quant"], r["drafter"]), (r["label"], "#333333", "o"))
            ax.scatter(
                xv,
                yv,
                s=115 if p_mask[idx] else 75,
                color=color,
                marker=marker,
                edgecolors="#111111" if p_mask[idx] else "#666666",
                linewidths=1.4 if p_mask[idx] else 0.7,
                zorder=4,
                label=r["label"],
            )
            if is_judge:
                rank = valid_order[idx]
                lbl_text = f"{r['label']}\n({yv:.3f})"
                if rank % 2 == 0:
                    ax.annotate(
                        lbl_text,
                        xy=(xv, yv),
                        xytext=(0, -24),
                        textcoords="offset points",
                        ha="center",
                        va="top",
                        fontsize=7.2,
                        color=color,
                        fontweight="bold" if p_mask[idx] else "normal",
                        arrowprops={"arrowstyle": "-", "color": "#94A3B8", "lw": 0.7},
                        bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none", "alpha": 0.85},
                    )
                else:
                    ax.annotate(
                        lbl_text,
                        xy=(xv, yv),
                        xytext=(0, 12),
                        textcoords="offset points",
                        ha="center",
                        va="bottom",
                        fontsize=7.2,
                        color=color,
                        fontweight="bold" if p_mask[idx] else "normal",
                        bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none", "alpha": 0.85},
                    )
            else:
                y_off = -15 if (r["target_quant"] == "w4a16" or idx % 2 == 0) else 9
                ax.annotate(
                    r["label"],
                    xy=(xv, yv),
                    xytext=(0, y_off),
                    textcoords="offset points",
                    ha="center",
                    fontsize=7.5,
                    color=color,
                    fontweight="bold" if p_mask[idx] else "normal",
                    bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none", "alpha": 0.78},
                )

        # Connect Pareto-optimal frontier points sorted by speed
        p_pts = sorted(
            [(xs[i], ys[i]) for i in range(len(xs)) if p_mask[i]],
            key=lambda p: p[0],
        )
        if len(p_pts) >= 2:
            ax.plot(
                [p[0] for p in p_pts],
                [p[1] for p in p_pts],
                linestyle="--",
                linewidth=1.5,
                color="#222222",
                alpha=0.75,
                zorder=3,
                label="Pareto Frontier",
            )

        ax.set_title(title)
        ax.set_xlabel(x_lbl)
        ax.set_ylabel(y_lbl)
        if is_judge:
            ax.set_ylim(1.0, 5.65)
            ax.set_yticks([1, 2, 3, 4, 5])
            ax.margins(x=0.22)
            valid_ys = ys[~np.isnan(ys)]
            if valid_ys.size > 0:
                ax.text(
                    0.5,
                    0.12,
                    f"Full 1–5 rubric scale (ceiling = 5.0)\nMeasured range: [{valid_ys.min():.3f}, {valid_ys.max():.3f}]",
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                    fontsize=7.3,
                    color="#475569",
                    bbox={"boxstyle": "round,pad=0.35", "fc": "#F8FAFC", "ec": "#CBD5E1", "lw": 0.8},
                )
        else:
            ax.margins(x=0.22, y=0.22)

    fig.tight_layout()
    return _save_figure(fig, out_dir, "step3_pareto_frontier")


def export_pareto_tables(df: pd.DataFrame, out_dir: Path) -> list[Path]:
    """Export Speed-Quality Pareto summary table as CSV, Markdown, and LaTeX."""
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "step3_pareto_table.csv"
    df.to_csv(csv_path, index=False, lineterminator="\n")

    md_lines = [
        "| Configuration | Sum Speed (tok/s) | Math Speed (tok/s) | Math Pass@1 (%) | ROUGE-L F1 | Gemini Judge (1–5) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    tex_lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{l rrrrr}",
        r"\toprule",
        r"Configuration & Sum tok/s & Math tok/s & Pass@1 (\%) & ROUGE-L & Judge (1--5) \\",
        r"\midrule",
    ]
    for _, r in df.iterrows():
        s_spd = _fmt_opt(float(r["sum_speed_tok_s"]), ".1f")
        m_spd = _fmt_opt(float(r["math_speed_tok_s"]), ".1f")
        p1 = _fmt_opt(float(r["math_pass_at_1_pct"]), ".1f")
        rl = _fmt_opt(float(r["sum_rougel_f1"]), ".2f")
        jg = _fmt_opt(float(r["sum_judge_overall"]), ".3f")
        md_lines.append(f"| {r['label']} | {s_spd} | {m_spd} | {p1} | {rl} | {jg} |")
        tex_lines.append(
            f"{r['label']} & {s_spd.replace('—', '--')} & {m_spd.replace('—', '--')} & "
            f"{p1.replace('—', '--')} & {rl.replace('—', '--')} & {jg.replace('—', '--')} \\\\"
        )
    tex_lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{Speed--Quality Pareto Frontier on Vietnamese Summarization and Math Reasoning (B=1, T=0).}",
            r"\label{tab:step3_pareto}",
            r"\end{table*}",
        ]
    )
    md_path = out_dir / "step3_pareto_table.md"
    tex_path = out_dir / "step3_pareto_table.tex"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8", newline="\n")
    tex_path.write_text("\n".join(tex_lines) + "\n", encoding="utf-8", newline="\n")
    return [csv_path, md_path, tex_path]


def generate_all_pareto_artifacts(
    summary_csv: Path,
    figures_dir: Path,
    tables_dir: Path | None = None,
    math_csv: Path | None = None,
    rouge_csv: Path | None = None,
    judge_csv: Path | None = None,
    allow_judge_inheritance: bool = True,
) -> list[Path]:
    """Generate Step 3 Pareto Frontier figure and summary tables."""
    df = build_pareto_dataframe(
        summary_csv,
        math_csv=math_csv,
        rouge_csv=rouge_csv,
        judge_csv=judge_csv,
        allow_judge_inheritance=allow_judge_inheritance,
    )
    if df.empty:
        raise ValueError("No valid Speed-Quality points found to plot Pareto Frontier.")
    t_dir = tables_dir or figures_dir
    created: list[Path] = []
    created.extend(plot_pareto_frontier(df, figures_dir))
    created.extend(export_pareto_tables(df, t_dir))
    return created


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Step 3 Speed-Quality Pareto Frontier")
    parser.add_argument("--summary-csv", type=Path, default=Path("results/system_summary.csv"))
    parser.add_argument("--math-csv", type=Path, default=Path("results/eval/math_eval_summary.csv"))
    parser.add_argument("--rouge-csv", type=Path, default=Path("results/eval/sum_rouge_summary.csv"))
    parser.add_argument("--judge-csv", type=Path, default=Path("results/eval/sum_judge_summary.csv"))
    parser.add_argument("--figures-dir", type=Path, default=Path("results/figures"))
    parser.add_argument("--tables-dir", type=Path, default=Path("analysis/system_plots"))
    parser.add_argument(
        "--allow-judge-inheritance",
        action="store_true",
        help="Allow BF16+best-drafter to inherit BF16 Base Judge score when unmeasured.",
    )
    args = parser.parse_args()

    created = generate_all_pareto_artifacts(
        summary_csv=args.summary_csv,
        figures_dir=args.figures_dir,
        tables_dir=args.tables_dir,
        math_csv=args.math_csv,
        rouge_csv=args.rouge_csv,
        judge_csv=args.judge_csv,
        allow_judge_inheritance=args.allow_judge_inheritance,
    )
    for path in created:
        print(f"Generated: {path}")


if __name__ == "__main__":
    main()
