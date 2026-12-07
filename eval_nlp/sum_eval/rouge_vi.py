"""Vietnamese syllable-level ROUGE-1, ROUGE-2, and ROUGE-L evaluation.

Implements Section 7.4 and Section 8 of `docs/SCHEMA_CONTRACT.md`:
- Strictly NO external Vietnamese word segmentation libraries (e.g., underthesea, pyvi)
  to guarantee 100% deterministic reproducibility.
- Mandatory normalization pipeline:
  Unicode NFC -> lowercase -> replace all punctuation with spaces -> split by whitespace
  into a sequence of Vietnamese syllables.
- Computes ROUGE-1, ROUGE-2, and ROUGE-L F1 scores on the 0.0-100.0 scale.
- Reads raw benchmark outputs (`results/raw/{config_id}.jsonl.gz`) filtered to
  `repeat_idx == 0` and joins by `sample_id` against `data/frozen/xlsum_vi_300.jsonl`.
- Outputs `results/eval/sum_rouge_summary.csv` (UTF-8, LF).
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET_PATH = REPO_ROOT / "data" / "frozen" / "xlsum_vi_300.jsonl"
DEFAULT_OUTPUT_CSV = REPO_ROOT / "results" / "eval" / "sum_rouge_summary.csv"

ROUGE_SUMMARY_COLUMNS = [
    "config_id",
    "target_quant",
    "drafter",
    "n_samples",
    "rouge1_f1",
    "rouge2_f1",
    "rougel_f1",
    "truncation_pct",
    "mean_completion_tokens",
]

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL)


@dataclass(frozen=True)
class ConfigMeta:
    """Parsed fields from an 8-segment `config_id`."""

    config_id: str
    target_quant: str
    drafter: str
    k_mode: str
    batch: str
    ctx: str
    cg: str
    temp: str
    task: str


def parse_config_id(config_id: str) -> ConfigMeta:
    """Parse an 8-segment `config_id` defined in SCHEMA_CONTRACT.md Section 1."""
    parts = config_id.split("__")
    if len(parts) != 8:
        raise ValueError(
            f"Invalid config_id {config_id!r}: expected 8 '__'-separated segments, got {len(parts)}"
        )
    return ConfigMeta(
        config_id=config_id,
        target_quant=parts[0],
        drafter=parts[1],
        k_mode=parts[2],
        batch=parts[3],
        ctx=parts[4],
        cg=parts[5],
        temp=parts[6],
        task=parts[7],
    )


def strip_thinking_tags(text: str) -> str:
    """Remove any `<think>...</think>` span if present in raw output_text."""
    cleaned = _THINK_BLOCK_RE.sub("", text)
    return cleaned.strip()


def normalize_and_tokenize_vi(text: str) -> list[str]:
    """Normalize Vietnamese text and split into syllable tokens.

    Pipeline (SCHEMA_CONTRACT.md Section 7.4):
      1. Unicode NFC normalization
      2. Lowercase
      3. Replace all Unicode punctuation characters (category 'P*') with spaces
      4. Split on whitespace into syllables
    """
    if not text:
        return []
    nfc = unicodedata.normalize("NFC", text).lower()
    no_punct = "".join(" " if unicodedata.category(ch).startswith("P") else ch for ch in nfc)
    return no_punct.split()


def _f1_from_overlap(overlap: int, pred_len: int, ref_len: int) -> float:
    """Compute F1 percentage (0.0-100.0) from overlap count."""
    if overlap <= 0 or pred_len <= 0 or ref_len <= 0:
        return 0.0
    precision = overlap / pred_len
    recall = overlap / ref_len
    return (2.0 * precision * recall / (precision + recall)) * 100.0


def rouge_n_f1(pred_tokens: list[str], ref_tokens: list[str], n: int) -> float:
    """Compute ROUGE-N F1 score (0.0-100.0) over syllable token lists."""
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    if len(pred_tokens) < n or len(ref_tokens) < n:
        return 0.0
    pred_ngrams = [tuple(pred_tokens[i : i + n]) for i in range(len(pred_tokens) - n + 1)]
    ref_ngrams = [tuple(ref_tokens[i : i + n]) for i in range(len(ref_tokens) - n + 1)]
    pred_counts = Counter(pred_ngrams)
    ref_counts = Counter(ref_ngrams)
    overlap = sum((pred_counts & ref_counts).values())
    return _f1_from_overlap(overlap, len(pred_ngrams), len(ref_ngrams))


def _lcs_length(a: list[str], b: list[str]) -> int:
    """Compute Longest Common Subsequence length in O(min(len(a), len(b))) space."""
    if not a or not b:
        return 0
    if len(a) < len(b):
        short, long = a, b
    else:
        short, long = b, a
    prev = [0] * (len(short) + 1)
    for token_long in long:
        curr = [0] * (len(short) + 1)
        for j, token_short in enumerate(short, start=1):
            if token_long == token_short:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = max(prev[j], curr[j - 1])
        prev = curr
    return prev[-1]


def rouge_l_f1(pred_tokens: list[str], ref_tokens: list[str]) -> float:
    """Compute ROUGE-L F1 score (0.0-100.0) using syllable-level LCS."""
    lcs = _lcs_length(pred_tokens, ref_tokens)
    return _f1_from_overlap(lcs, len(pred_tokens), len(ref_tokens))


def score_summary_pair(prediction: str, reference: str) -> dict[str, float]:
    """Score a single `(prediction, reference)` Vietnamese summary pair."""
    pred_tokens = normalize_and_tokenize_vi(strip_thinking_tags(prediction))
    ref_tokens = normalize_and_tokenize_vi(reference)
    return {
        "rouge1_f1": rouge_n_f1(pred_tokens, ref_tokens, 1),
        "rouge2_f1": rouge_n_f1(pred_tokens, ref_tokens, 2),
        "rougel_f1": rouge_l_f1(pred_tokens, ref_tokens),
    }


def load_jsonl_records(path: Path) -> list[dict[str, Any]]:
    """Load records from `.jsonl` or `.jsonl.gz` (UTF-8)."""
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")
    open_fn = gzip.open if path.suffix == ".gz" else Path.open
    records: list[dict[str, Any]] = []
    with open_fn(path, "rt", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                records.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}") from exc
    return records


def evaluate_raw_file(
    raw_path: Path,
    dataset_path: Path = DEFAULT_DATASET_PATH,
    config_id: str | None = None,
    per_sample_out: Path | None = None,
) -> dict[str, Any]:
    """Evaluate one `results/raw/{config_id}.jsonl.gz` file and return summary row."""
    ref_rows = load_jsonl_records(dataset_path)
    refs_by_id: dict[str, dict[str, Any]] = {r["sample_id"]: r for r in ref_rows}

    raw_rows = load_jsonl_records(raw_path)
    if not raw_rows:
        raise ValueError(f"No records found in {raw_path}")

    resolved_config_id = config_id or str(raw_rows[0].get("config_id", "")).strip()
    if not resolved_config_id:
        name = raw_path.name
        if name.endswith(".jsonl.gz"):
            resolved_config_id = name[: -len(".jsonl.gz")]
        elif name.endswith(".jsonl"):
            resolved_config_id = name[: -len(".jsonl")]
    meta = parse_config_id(resolved_config_id)

    # Contract §4: NLP eval runs on repeat_idx == 0 (single pass) with http_status == 200
    seen_sample_ids: set[str] = set()
    r1_scores: list[float] = []
    r2_scores: list[float] = []
    rl_scores: list[float] = []
    truncated_flags: list[int] = []
    completion_tokens_list: list[int] = []
    per_sample_rows: list[dict[str, Any]] = []

    for row in raw_rows:
        if row.get("repeat_idx", 0) != 0:
            continue
        if row.get("http_status", 200) != 200:
            continue
        sample_id = str(row["sample_id"])
        if sample_id in seen_sample_ids:
            continue
        seen_sample_ids.add(sample_id)

        if sample_id not in refs_by_id:
            raise KeyError(f"sample_id {sample_id!r} missing from reference dataset {dataset_path}")

        pred_text = str(row.get("output_text") or "")
        ref_text = str(refs_by_id[sample_id]["reference_summary"])
        scores = score_summary_pair(pred_text, ref_text)

        is_truncated = 1 if row.get("finish_reason") == "length" else 0
        comp_tokens = row.get("completion_tokens")
        if comp_tokens is None:
            comp_tokens = len(normalize_and_tokenize_vi(pred_text))

        r1_scores.append(scores["rouge1_f1"])
        r2_scores.append(scores["rouge2_f1"])
        rl_scores.append(scores["rougel_f1"])
        truncated_flags.append(is_truncated)
        completion_tokens_list.append(int(comp_tokens))

        per_sample_rows.append(
            {
                "config_id": resolved_config_id,
                "sample_id": sample_id,
                "rouge1_f1": round(scores["rouge1_f1"], 4),
                "rouge2_f1": round(scores["rouge2_f1"], 4),
                "rougel_f1": round(scores["rougel_f1"], 4),
                "is_truncated": bool(is_truncated),
                "completion_tokens": int(comp_tokens),
            }
        )

    n_samples = len(r1_scores)
    if n_samples == 0:
        raise ValueError(f"No valid repeat_idx==0, http_status==200 rows in {raw_path}")

    if per_sample_out is not None:
        per_sample_out.parent.mkdir(parents=True, exist_ok=True)
        with per_sample_out.open("w", encoding="utf-8", newline="\n") as fh:
            for item in per_sample_rows:
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    return {
        "config_id": resolved_config_id,
        "target_quant": meta.target_quant,
        "drafter": meta.drafter,
        "n_samples": n_samples,
        "rouge1_f1": round(sum(r1_scores) / n_samples, 4),
        "rouge2_f1": round(sum(r2_scores) / n_samples, 4),
        "rougel_f1": round(sum(rl_scores) / n_samples, 4),
        "truncation_pct": round(100.0 * sum(truncated_flags) / n_samples, 4),
        "mean_completion_tokens": round(sum(completion_tokens_list) / n_samples, 2),
    }


def upsert_rouge_summary(rows: list[dict[str, Any]], output_csv: Path = DEFAULT_OUTPUT_CSV) -> None:
    """Upsert summary rows keyed by `config_id` into `sum_rouge_summary.csv`."""
    existing: dict[str, dict[str, Any]] = {}
    if output_csv.exists():
        with output_csv.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                cid = row.get("config_id", "")
                if cid:
                    existing[cid] = row

    for row in rows:
        existing[str(row["config_id"])] = row

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8", newline="\n") as fh:
        writer = csv.DictWriter(fh, fieldnames=ROUGE_SUMMARY_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for cid in sorted(existing):
            writer.writerow({col: existing[cid][col] for col in ROUGE_SUMMARY_COLUMNS})


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate Vietnamese summarization outputs with syllable-level ROUGE-1/2/L."
    )
    parser.add_argument(
        "--raw-files",
        nargs="+",
        type=Path,
        required=True,
        help="One or more raw output `.jsonl.gz` (or `.jsonl`) files.",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help=f"Frozen reference dataset path (default: {DEFAULT_DATASET_PATH}).",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=DEFAULT_OUTPUT_CSV,
        help=f"Summary CSV output path (default: {DEFAULT_OUTPUT_CSV}).",
    )
    parser.add_argument(
        "--per-sample-dir",
        type=Path,
        default=None,
        help="Optional directory to write per-sample ROUGE JSONL files.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    summary_rows: list[dict[str, Any]] = []
    for raw_path in args.raw_files:
        per_sample_out = None
        if args.per_sample_dir is not None:
            stem = raw_path.name.replace(".jsonl.gz", "").replace(".jsonl", "")
            per_sample_out = args.per_sample_dir / f"{stem}_rouge.jsonl"
        row = evaluate_raw_file(
            raw_path=raw_path,
            dataset_path=args.dataset,
            per_sample_out=per_sample_out,
        )
        summary_rows.append(row)
        print(
            f"[ROUGE-VI] {row['config_id']} (n={row['n_samples']}): "
            f"R1={row['rouge1_f1']:.2f}, R2={row['rouge2_f1']:.2f}, RL={row['rougel_f1']:.2f}, "
            f"trunc={row['truncation_pct']:.2f}%, mean_tok={row['mean_completion_tokens']:.1f}"
        )

    upsert_rouge_summary(summary_rows, args.output_csv)
    print(f"[ROUGE-VI] Saved summary CSV to {args.output_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
