"""Analyze correlation between Vietnamese linguistic features and SpecDecode acceptance length (tau).

Implements Section 7.6.2 of `docs/SCHEMA_CONTRACT.md`:
- Joins request-level `mean_acceptance_length` from Step 1 Full 550-sample runs
  (`results/raw/{config_id}.jsonl.gz`, B=1, T=0, repeat_idx==0) with frozen datasets.
- Computes task-specific features:
  - `sum`: `ngram_overlap_2`, `extractive_density`, `source_token_len`, `vn_subword_frag_ratio`
  - `math`: `numeric_symbol_token_ratio`, `output_token_len`, `vn_subword_frag_ratio`
- Computes Spearman rho/p, Pearson r, and quartile mean tau (`q1_tau_mean..q4_tau_mean`).
- Outputs `results/eval/vn_tau_correlation.csv`.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

from eval_nlp.sum_eval.rouge_vi import (
    load_jsonl_records,
    normalize_and_tokenize_vi,
    parse_config_id,
    strip_thinking_tags,
)
from eval_nlp.vn_analysis.tokenizer_fertility import (
    TOKENIZER_ID,
    OffsetTokenizer,
    count_unit_tokens_from_offsets,
    extract_lexical_units,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_XLSUM_PATH = REPO_ROOT / "data" / "frozen" / "xlsum_vi_300.jsonl"
DEFAULT_MGSM_PATH = REPO_ROOT / "data" / "frozen" / "global_mgsm_vi_250.jsonl"
DEFAULT_OUTPUT_CSV = REPO_ROOT / "results" / "eval" / "vn_tau_correlation.csv"

TAU_CORR_COLUMNS = [
    "config_id",
    "task",
    "drafter",
    "feature_name",
    "n_samples",
    "spearman_rho",
    "spearman_p",
    "pearson_r",
    "q1_tau_mean",
    "q2_tau_mean",
    "q3_tau_mean",
    "q4_tau_mean",
]


def compute_ngram_overlap_2(output_text: str, source_text: str) -> float:
    """Fraction of output Vietnamese syllable bigrams present in `source_text`."""
    out_toks = normalize_and_tokenize_vi(strip_thinking_tags(output_text))
    src_toks = normalize_and_tokenize_vi(source_text)
    if len(out_toks) < 2 or len(src_toks) < 2:
        return 0.0
    src_bigrams = {(src_toks[i], src_toks[i + 1]) for i in range(len(src_toks) - 1)}
    out_bigrams = [(out_toks[i], out_toks[i + 1]) for i in range(len(out_toks) - 1)]
    hits = sum(1 for bg in out_bigrams if bg in src_bigrams)
    return hits / len(out_bigrams)


def compute_extractive_density(output_text: str, source_text: str) -> float:
    """Newsroom extractive fragment density over Vietnamese syllables.

    Finds greedy longest-matching contiguous syllable spans from `source_text`
    inside `output_text` and returns `sum(|f|^2) / |output_syllables|`.
    """
    out_toks = normalize_and_tokenize_vi(strip_thinking_tags(output_text))
    src_toks = normalize_and_tokenize_vi(source_text)
    if not out_toks or not src_toks:
        return 0.0

    # Index positions of each token in source_text for fast greedy fragment search
    src_index: dict[str, list[int]] = {}
    for idx, tok in enumerate(src_toks):
        src_index.setdefault(tok, []).append(idx)

    sq_sum = 0
    i = 0
    n_out = len(out_toks)
    n_src = len(src_toks)
    while i < n_out:
        best_len = 0
        for s_idx in src_index.get(out_toks[i], ()):
            k = 0
            while i + k < n_out and s_idx + k < n_src and out_toks[i + k] == src_toks[s_idx + k]:
                k += 1
            best_len = max(best_len, k)
        if best_len > 0:
            sq_sum += best_len * best_len
            i += best_len
        else:
            i += 1
    return sq_sum / n_out


def compute_vn_subword_frag_ratio(text: str, tokenizer: OffsetTokenizer | None) -> float:
    """Fraction of `vi_text` words/syllables split into >1 subword token.

    If `tokenizer` is None (e.g. lightweight offline test), falls back to the
    fraction of `vi_text` syllables containing non-ASCII diacritics.
    """
    clean = strip_thinking_tags(text)
    if tokenizer is not None:
        _, unit_counts = count_unit_tokens_from_offsets(clean, tokenizer)
        vi_counts = [cnt for unit, cnt in unit_counts if unit.segment_type == "vi_text"]
        if not vi_counts:
            return 0.0
        return sum(1 for cnt in vi_counts if cnt > 1) / len(vi_counts)

    units = [u for u in extract_lexical_units(clean) if u.segment_type == "vi_text"]
    if not units:
        return 0.0
    return sum(1 for u in units if any(ord(ch) > 127 for ch in u.text)) / len(units)


def compute_numeric_symbol_ratio(text: str) -> float:
    """Fraction of lexical units in `text` classified as `math_expr_digits`."""
    units = extract_lexical_units(strip_thinking_tags(text))
    if not units:
        return 0.0
    math_units = sum(1 for u in units if u.segment_type == "math_expr_digits")
    return math_units / len(units)


def compute_correlation_stats(features: list[float], taus: list[float]) -> dict[str, float]:
    """Compute Spearman rho/p, Pearson r, and quartile mean tau values."""
    if len(features) < 4:
        raise ValueError(f"Need at least 4 samples for quartile correlation, got {len(features)}")

    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(taus, dtype=np.float64)

    if np.all(x == x[0]) or np.all(y == y[0]):
        spearman_rho, spearman_p, pearson_r = 0.0, 1.0, 0.0
    else:
        sp = stats.spearmanr(x, y)
        pr = stats.pearsonr(x, y)
        spearman_rho = float(sp.statistic) if np.isfinite(sp.statistic) else 0.0
        spearman_p = float(sp.pvalue) if np.isfinite(sp.pvalue) else 1.0
        pearson_r = float(pr.statistic) if np.isfinite(pr.statistic) else 0.0

    order = np.argsort(x, kind="mergesort")
    sorted_y = y[order]
    quartiles = np.array_split(sorted_y, 4)
    q_means = [float(np.mean(q)) if len(q) > 0 else 0.0 for q in quartiles]

    return {
        "spearman_rho": round(spearman_rho, 4),
        "spearman_p": round(spearman_p, 6),
        "pearson_r": round(pearson_r, 4),
        "q1_tau_mean": round(q_means[0], 4),
        "q2_tau_mean": round(q_means[1], 4),
        "q3_tau_mean": round(q_means[2], 4),
        "q4_tau_mean": round(q_means[3], 4),
    }


def analyze_raw_tau_correlations(
    raw_path: Path,
    xlsum_path: Path = DEFAULT_XLSUM_PATH,
    mgsm_path: Path = DEFAULT_MGSM_PATH,
    tokenizer: OffsetTokenizer | None = None,
) -> list[dict[str, Any]]:
    """Compute all required feature-vs-tau correlation rows for one raw run file."""
    raw_rows = load_jsonl_records(raw_path)
    if not raw_rows:
        raise ValueError(f"Empty raw file: {raw_path}")

    config_id = str(raw_rows[0]["config_id"])
    meta = parse_config_id(config_id)
    if meta.drafter == "base":
        raise ValueError(f"Cannot compute tau correlations for baseline config {config_id}")

    if meta.task == "sum":
        ref_rows = {r["sample_id"]: r for r in load_jsonl_records(xlsum_path)}
        feature_names = [
            "ngram_overlap_2",
            "extractive_density",
            "source_token_len",
            "vn_subword_frag_ratio",
        ]
    elif meta.task == "math":
        ref_rows = {r["sample_id"]: r for r in load_jsonl_records(mgsm_path)}
        feature_names = [
            "numeric_symbol_token_ratio",
            "output_token_len",
            "vn_subword_frag_ratio",
        ]
    else:
        raise ValueError(f"Unsupported task {meta.task!r} in {config_id}; expected 'sum' or 'math'")

    feature_values: dict[str, list[float]] = {name: [] for name in feature_names}
    taus: list[float] = []
    seen_ids: set[str] = set()

    for row in raw_rows:
        if row.get("repeat_idx", 0) != 0 or row.get("http_status", 200) != 200:
            continue
        tau = row.get("mean_acceptance_length")
        if tau is None:
            continue
        sid = str(row["sample_id"])
        if sid in seen_ids:
            continue
        seen_ids.add(sid)

        if sid not in ref_rows:
            raise KeyError(f"sample_id {sid!r} not found in frozen dataset for task={meta.task}")

        src = ref_rows[sid]
        out_text = str(row.get("output_text") or "")
        taus.append(float(tau))

        if meta.task == "sum":
            source_text = str(src["source_text"])
            feature_values["ngram_overlap_2"].append(compute_ngram_overlap_2(out_text, source_text))
            feature_values["extractive_density"].append(
                compute_extractive_density(out_text, source_text)
            )
            feature_values["source_token_len"].append(float(src["source_token_len"]))
            feature_values["vn_subword_frag_ratio"].append(
                compute_vn_subword_frag_ratio(out_text, tokenizer)
            )
        else:
            feature_values["numeric_symbol_token_ratio"].append(
                compute_numeric_symbol_ratio(out_text)
            )
            comp_toks = row.get("completion_tokens")
            if comp_toks is None:
                comp_toks = len(normalize_and_tokenize_vi(out_text))
            feature_values["output_token_len"].append(float(comp_toks))
            feature_values["vn_subword_frag_ratio"].append(
                compute_vn_subword_frag_ratio(out_text, tokenizer)
            )

    n_samples = len(taus)
    results: list[dict[str, Any]] = []
    for fname in feature_names:
        corr = compute_correlation_stats(feature_values[fname], taus)
        results.append(
            {
                "config_id": config_id,
                "task": meta.task,
                "drafter": meta.drafter,
                "feature_name": fname,
                "n_samples": n_samples,
                **corr,
            }
        )
    return results


def upsert_tau_correlations(
    new_rows: list[dict[str, Any]],
    output_csv: Path = DEFAULT_OUTPUT_CSV,
) -> None:
    """Upsert correlation rows keyed by `(config_id, feature_name)`."""
    existing: dict[tuple[str, str], dict[str, Any]] = {}
    if output_csv.exists():
        with output_csv.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                key = (row.get("config_id", ""), row.get("feature_name", ""))
                if key[0] and key[1]:
                    existing[key] = row

    for row in new_rows:
        existing[(str(row["config_id"]), str(row["feature_name"]))] = row

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8", newline="\n") as fh:
        writer = csv.DictWriter(fh, fieldnames=TAU_CORR_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for key in sorted(existing):
            writer.writerow({col: existing[key][col] for col in TAU_CORR_COLUMNS})


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compute Vietnamese linguistic feature correlations with acceptance length tau."
    )
    parser.add_argument("--raw-files", nargs="+", type=Path, required=True)
    parser.add_argument("--xlsum", type=Path, default=DEFAULT_XLSUM_PATH)
    parser.add_argument("--mgsm", type=Path, default=DEFAULT_MGSM_PATH)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_CSV)
    parser.add_argument("--tokenizer-id", type=str, default=TOKENIZER_ID)
    parser.add_argument("--no-hf-tokenizer", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    tokenizer: OffsetTokenizer | None = None
    if not args.no_hf_tokenizer:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_id, use_fast=True)

    all_rows: list[dict[str, Any]] = []
    for raw_path in args.raw_files:
        rows = analyze_raw_tau_correlations(
            raw_path=raw_path,
            xlsum_path=args.xlsum,
            mgsm_path=args.mgsm,
            tokenizer=tokenizer,
        )
        all_rows.extend(rows)

    upsert_tau_correlations(all_rows, args.output_csv)
    print(f"[VN-TAU] Saved {len(all_rows)} correlation rows to {args.output_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
