"""Compare Qwen/Qwen3-8B tokenizer fertility and acceptance length (tau) on paired MGSM-EN-64 vs MGSM-VI-64.

Reuses `eval_nlp.vn_analysis.tokenizer_fertility` and `eval_nlp.vn_analysis.token_acceptance_vi`
to compare the exact same 64 `in_sweep64` math problems across Vietnamese (`global_mgsm_vi_sweep64.jsonl`)
and English (`global_mgsm_en_sweep64.jsonl`) for `small06b`, `eagle3`, and `dspark`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from eval_nlp.sum_eval.rouge_vi import (
    load_jsonl_records,
    normalize_and_tokenize_vi,
    parse_config_id,
)
from eval_nlp.vn_analysis.token_acceptance_vi import (
    compute_correlation_stats,
    compute_numeric_symbol_ratio,
    compute_vn_subword_frag_ratio,
)
from eval_nlp.vn_analysis.tokenizer_fertility import (
    FERTILITY_COLUMNS,
    TOKENIZER_ID,
    OffsetTokenizer,
    analyze_dataset,
    load_jsonl,
    write_csv,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_VI_64 = REPO_ROOT / "data" / "frozen" / "global_mgsm_vi_sweep64.jsonl"
DEFAULT_EN_64 = REPO_ROOT / "data" / "frozen" / "global_mgsm_en_sweep64.jsonl"
DEFAULT_RAW_DIR = REPO_ROOT / "results" / "raw"
DEFAULT_FERTILITY_CSV = REPO_ROOT / "results" / "eval" / "en_vi_mgsm64_fertility.csv"
DEFAULT_TAU_CSV = REPO_ROOT / "results" / "eval" / "en_vi_mgsm64_tau_comparison.csv"

TAU_COMPARISON_COLUMNS = [
    "drafter",
    "language",
    "config_id",
    "n_samples",
    "mean_tau",
    "median_tau",
    "mean_output_tokens",
    "mean_frag_ratio",
    "mean_numeric_ratio",
    "rho_output_token_len",
    "rho_numeric_ratio",
    "rho_frag_ratio",
    "delta_tau_en_minus_vi",
]

PAIRED_DRAFTER_SPECS: tuple[tuple[str, str], ...] = (
    ("small06b", "k5"),
    ("eagle3", "k5"),
    ("dspark", "k7"),
)


def _extract_paired_rows(
    raw_path: Path,
    valid_ids: set[str],
    tokenizer: OffsetTokenizer | None,
) -> tuple[str, list[dict[str, Any]]]:
    rows = load_jsonl_records(raw_path)
    if not rows:
        raise ValueError(f"Empty raw file: {raw_path}")
    config_id = str(rows[0]["config_id"])
    seen: set[str] = set()
    extracted: list[dict[str, Any]] = []
    for row in rows:
        if row.get("repeat_idx", 0) != 0 or row.get("http_status", 200) != 200:
            continue
        sid = str(row["sample_id"])
        if sid not in valid_ids or sid in seen:
            continue
        tau = row.get("mean_acceptance_length")
        if tau is None:
            continue
        seen.add(sid)
        out_text = str(row.get("output_text") or "")
        comp_toks = row.get("completion_tokens")
        if comp_toks is None:
            comp_toks = len(normalize_and_tokenize_vi(out_text))
        extracted.append(
            {
                "sample_id": sid,
                "tau": float(tau),
                "output_token_len": float(comp_toks),
                "numeric_ratio": compute_numeric_symbol_ratio(out_text),
                "frag_ratio": compute_vn_subword_frag_ratio(out_text, tokenizer),
            }
        )
    return config_id, extracted


def compare_en_vi_mgsm64(
    vi_64_path: Path = DEFAULT_VI_64,
    en_64_path: Path = DEFAULT_EN_64,
    raw_dir: Path = DEFAULT_RAW_DIR,
    fertility_csv: Path = DEFAULT_FERTILITY_CSV,
    tau_csv: Path = DEFAULT_TAU_CSV,
    tokenizer: OffsetTokenizer | None = None,
    tokenizer_id: str = TOKENIZER_ID,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run paired fertility and acceptance-length comparison for MGSM-VI-64 vs MGSM-EN-64."""
    if tokenizer is None:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(tokenizer_id, use_fast=True)

    vi_rows = load_jsonl(vi_64_path)
    en_rows = load_jsonl(en_64_path)
    vi_ids = {str(r["sample_id"]) for r in vi_rows}
    en_ids = {str(r["sample_id"]) for r in en_rows}
    paired_ids = vi_ids & en_ids
    if not paired_ids:
        raise ValueError("No overlapping sample_ids between VI-64 and EN-64 datasets.")

    f_vi, _ = analyze_dataset(
        dataset_name="mgsm_vi_64",
        records=vi_rows,
        fields=["question"],
        tokenizer=tokenizer,
        primary_field="question",
    )
    f_en, _ = analyze_dataset(
        dataset_name="mgsm_en_64",
        records=en_rows,
        fields=["question"],
        tokenizer=tokenizer,
        primary_field="question",
    )
    fertility_rows = f_vi + f_en
    write_csv(fertility_csv, FERTILITY_COLUMNS, fertility_rows)

    tau_rows: list[dict[str, Any]] = []
    for drafter, k_mode in PAIRED_DRAFTER_SPECS:
        vi_raw = raw_dir / f"bf16__{drafter}__{k_mode}__b1__ctxstd__cg__t0__math.jsonl.gz"
        en_raw = raw_dir / f"bf16__{drafter}__{k_mode}__b1__ctxstd__cg__t0__math_en.jsonl.gz"
        if not vi_raw.exists() or not en_raw.exists():
            continue

        vi_cid, vi_items = _extract_paired_rows(vi_raw, paired_ids, tokenizer)
        en_cid, en_items = _extract_paired_rows(en_raw, paired_ids, tokenizer)
        parse_config_id(vi_cid)
        parse_config_id(en_cid)

        vi_mean_tau = float(np.mean([x["tau"] for x in vi_items]))
        en_mean_tau = float(np.mean([x["tau"] for x in en_items]))
        delta_tau = round(en_mean_tau - vi_mean_tau, 4)

        for lang, cid, items in (("vi", vi_cid, vi_items), ("en", en_cid, en_items)):
            taus = [x["tau"] for x in items]
            out_lens = [x["output_token_len"] for x in items]
            num_ratios = [x["numeric_ratio"] for x in items]
            frag_ratios = [x["frag_ratio"] for x in items]
            tau_rows.append(
                {
                    "drafter": drafter,
                    "language": lang,
                    "config_id": cid,
                    "n_samples": len(items),
                    "mean_tau": round(float(np.mean(taus)), 4),
                    "median_tau": round(float(np.median(taus)), 4),
                    "mean_output_tokens": round(float(np.mean(out_lens)), 2),
                    "mean_frag_ratio": round(float(np.mean(frag_ratios)), 4),
                    "mean_numeric_ratio": round(float(np.mean(num_ratios)), 4),
                    "rho_output_token_len": compute_correlation_stats(out_lens, taus)["spearman_rho"],
                    "rho_numeric_ratio": compute_correlation_stats(num_ratios, taus)["spearman_rho"],
                    "rho_frag_ratio": compute_correlation_stats(frag_ratios, taus)["spearman_rho"],
                    "delta_tau_en_minus_vi": delta_tau if lang == "en" else "",
                }
            )

    write_csv(tau_csv, TAU_COMPARISON_COLUMNS, tau_rows)
    return fertility_rows, tau_rows


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare fertility and acceptance length between MGSM-EN-64 and MGSM-VI-64."
    )
    parser.add_argument("--vi-64", type=Path, default=DEFAULT_VI_64)
    parser.add_argument("--en-64", type=Path, default=DEFAULT_EN_64)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--fertility-csv", type=Path, default=DEFAULT_FERTILITY_CSV)
    parser.add_argument("--tau-csv", type=Path, default=DEFAULT_TAU_CSV)
    parser.add_argument("--tokenizer-id", type=str, default=TOKENIZER_ID)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    f_rows, t_rows = compare_en_vi_mgsm64(
        vi_64_path=args.vi_64,
        en_64_path=args.en_64,
        raw_dir=args.raw_dir,
        fertility_csv=args.fertility_csv,
        tau_csv=args.tau_csv,
        tokenizer_id=args.tokenizer_id,
    )
    print(f"[EN-VI] Wrote {len(f_rows)} fertility rows to {args.fertility_csv}")
    for row in f_rows:
        print(
            f"  {row['dataset']:10s} | {row['segment_type']:16s} | "
            f"units={row['total_words_or_syllables']:4d} | toks={row['total_qwen3_tokens']:4d} | "
            f"fertility={row['fertility']:.4f} | multi={row['multi_subword_ratio_pct']:.2f}%"
        )
    print(f"[EN-VI] Wrote {len(t_rows)} tau comparison rows to {args.tau_csv}")
    for row in t_rows:
        print(
            f"  {row['drafter']:8s} | {row['language']} | tau={row['mean_tau']:.4f} | "
            f"toks={row['mean_output_tokens']:6.1f} | frag={row['mean_frag_ratio']:.4f} | "
            f"delta={row['delta_tau_en_minus_vi']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
