"""Analyze Qwen/Qwen3-8B tokenizer fertility and length distributions on Vietnamese datasets.

Implements Section 7.6.1 of `docs/SCHEMA_CONTRACT.md` and Week 1 requirements:
- Evaluates `Qwen/Qwen3-8B` tokenizer on `data/frozen/xlsum_vi_300.jsonl` and
  `data/frozen/global_mgsm_vi_250.jsonl`.
- Separates segments into `vi_text` (Vietnamese/alphabetic words/syllables),
  `math_expr_digits` (numbers, decimals, currencies, percentages, arithmetic symbols),
  and `overall`.
- Outputs:
  1. `results/eval/vn_fertility_summary.csv` (exact schema in SCHEMA_CONTRACT.md §7.6.1)
  2. `results/eval/vn_token_length_stats.csv` (min, median, mean, P95, max token lengths)
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_XLSUM_PATH = REPO_ROOT / "data" / "frozen" / "xlsum_vi_300.jsonl"
DEFAULT_MGSM_PATH = REPO_ROOT / "data" / "frozen" / "global_mgsm_vi_250.jsonl"
DEFAULT_FERTILITY_CSV = REPO_ROOT / "results" / "eval" / "vn_fertility_summary.csv"
DEFAULT_LENGTH_STATS_CSV = REPO_ROOT / "results" / "eval" / "vn_token_length_stats.csv"

TOKENIZER_ID = "Qwen/Qwen3-8B"

FERTILITY_COLUMNS = [
    "dataset",
    "segment_type",
    "n_samples",
    "total_words_or_syllables",
    "total_qwen3_tokens",
    "fertility",
    "multi_subword_ratio_pct",
]

LENGTH_STATS_COLUMNS = [
    "dataset",
    "field",
    "segment_type",
    "n_samples",
    "min_tokens",
    "median_tokens",
    "mean_tokens",
    "p95_tokens",
    "max_tokens",
]

# Partition non-whitespace lexical units into math/numeric expressions vs. Vietnamese/alpha words
_UNIT_RE = re.compile(
    r"(?P<math>[$€£₫¥]?\d+(?:[.,:/\-]\d+)*%?|(?<!\w)[+\-×÷*/=<>]+(?!\w))"
    r"|(?P<vi>[A-Za-zÀ-ỹ]+)",
    flags=re.UNICODE,
)


@dataclass(frozen=True)
class LexicalUnit:
    """A typed lexical span in NFC-normalized text."""

    segment_type: str  # "vi_text" | "math_expr_digits"
    text: str
    start: int
    end: int


class OffsetTokenizer(Protocol):
    """Minimal protocol compatible with HuggingFace Fast Tokenizers."""

    def __call__(
        self,
        text: str,
        *,
        add_special_tokens: bool = False,
        return_offsets_mapping: bool = True,
    ) -> dict[str, Any]:
        """Tokenize text and return `input_ids` and `offset_mapping`."""


def extract_lexical_units(text: str) -> list[LexicalUnit]:
    """Extract ordered `vi_text` and `math_expr_digits` spans from NFC-normalized text."""
    nfc = unicodedata.normalize("NFC", text)
    units: list[LexicalUnit] = []
    for match in _UNIT_RE.finditer(nfc):
        if match.group("math") is not None:
            units.append(
                LexicalUnit(
                    segment_type="math_expr_digits",
                    text=match.group("math"),
                    start=match.start("math"),
                    end=match.end("math"),
                )
            )
        elif match.group("vi") is not None:
            units.append(
                LexicalUnit(
                    segment_type="vi_text",
                    text=match.group("vi"),
                    start=match.start("vi"),
                    end=match.end("vi"),
                )
            )
    return units


def count_unit_tokens_from_offsets(
    text: str,
    tokenizer: OffsetTokenizer,
) -> tuple[int, list[tuple[LexicalUnit, int]]]:
    """Tokenize full text with offset mapping and assign tokens to each lexical unit.

    Strips leading/trailing whitespace from each token's character span so BPE
    leading-space tokens (e.g., `Ġtiếng`) map cleanly onto the corresponding word.
    """
    nfc = unicodedata.normalize("NFC", text)
    if not nfc.strip():
        return 0, []

    encoded = tokenizer(nfc, add_special_tokens=False, return_offsets_mapping=True)
    input_ids = encoded["input_ids"]
    offsets = encoded["offset_mapping"]
    units = extract_lexical_units(nfc)
    if not units:
        return len(input_ids), []

    # Clean each token's span by trimming whitespace characters inside [start, end)
    token_spans: list[tuple[int, int]] = []
    for start, end in offsets:
        if end <= start:
            continue
        s, e = start, end
        while s < e and nfc[s].isspace():
            s += 1
        while e > s and nfc[e - 1].isspace():
            e -= 1
        if s < e:
            token_spans.append((s, e))

    # Count tokens overlapping each unit (two-pointer sweep since units and tokens are sorted)
    counts = [0] * len(units)
    u_idx = 0
    for t_start, t_end in token_spans:
        while u_idx < len(units) and units[u_idx].end <= t_start:
            u_idx += 1
        scan = u_idx
        while scan < len(units) and units[scan].start < t_end:
            if t_start < units[scan].end and t_end > units[scan].start:
                counts[scan] += 1
            scan += 1

    return len(input_ids), list(zip(units, counts, strict=True))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load all JSON records from a UTF-8 `.jsonl` file."""
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


def compute_length_stats(values: list[int]) -> dict[str, float | int]:
    """Compute min, median, mean, P95, and max over a non-empty list of integers."""
    if not values:
        return {
            "min_tokens": 0,
            "median_tokens": 0.0,
            "mean_tokens": 0.0,
            "p95_tokens": 0.0,
            "max_tokens": 0,
        }
    arr = np.asarray(values, dtype=np.float64)
    return {
        "min_tokens": int(np.min(arr)),
        "median_tokens": round(float(np.median(arr)), 2),
        "mean_tokens": round(float(np.mean(arr)), 2),
        "p95_tokens": round(float(np.percentile(arr, 95)), 2),
        "max_tokens": int(np.max(arr)),
    }


def analyze_dataset(
    dataset_name: str,
    records: list[dict[str, Any]],
    fields: list[str],
    tokenizer: OffsetTokenizer,
    primary_field: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Compute fertility rows and token-length distribution rows for one dataset."""
    fertility_rows: list[dict[str, Any]] = []
    length_rows: list[dict[str, Any]] = []

    # Primary field drives `vn_fertility_summary.csv` (source_text for xlsum, question for mgsm)
    seg_units: dict[str, int] = {"vi_text": 0, "math_expr_digits": 0}
    seg_tokens: dict[str, int] = {"vi_text": 0, "math_expr_digits": 0}
    seg_multi: dict[str, int] = {"vi_text": 0, "math_expr_digits": 0}
    seg_sample_counts: dict[str, int] = {"vi_text": 0, "math_expr_digits": 0}

    for field in fields:
        full_lens: list[int] = []
        vi_lens: list[int] = []
        math_lens: list[int] = []

        for rec in records:
            text = str(rec.get(field) or "")
            total_tok, unit_counts = count_unit_tokens_from_offsets(text, tokenizer)
            full_lens.append(total_tok)

            sample_vi_tok = 0
            sample_math_tok = 0
            has_vi = False
            has_math = False
            for unit, tok_cnt in unit_counts:
                if unit.segment_type == "vi_text":
                    has_vi = True
                    sample_vi_tok += tok_cnt
                    if field == primary_field:
                        seg_units["vi_text"] += 1
                        seg_tokens["vi_text"] += tok_cnt
                        if tok_cnt > 1:
                            seg_multi["vi_text"] += 1
                else:
                    has_math = True
                    sample_math_tok += tok_cnt
                    if field == primary_field:
                        seg_units["math_expr_digits"] += 1
                        seg_tokens["math_expr_digits"] += tok_cnt
                        if tok_cnt > 1:
                            seg_multi["math_expr_digits"] += 1

            vi_lens.append(sample_vi_tok)
            math_lens.append(sample_math_tok)
            if field == primary_field:
                if has_vi:
                    seg_sample_counts["vi_text"] += 1
                if has_math:
                    seg_sample_counts["math_expr_digits"] += 1

        for seg_name, lens in (
            ("overall", full_lens),
            ("vi_text", vi_lens),
            ("math_expr_digits", math_lens),
        ):
            stats = compute_length_stats(lens)
            length_rows.append(
                {
                    "dataset": dataset_name,
                    "field": field,
                    "segment_type": seg_name,
                    "n_samples": len(records),
                    **stats,
                }
            )

    # Build the 3 required segment_type rows for vn_fertility_summary.csv
    for seg_type in ("vi_text", "math_expr_digits"):
        n_units = seg_units[seg_type]
        n_toks = seg_tokens[seg_type]
        fertility = round(n_toks / n_units, 4) if n_units > 0 else 0.0
        multi_pct = round(100.0 * seg_multi[seg_type] / n_units, 2) if n_units > 0 else 0.0
        fertility_rows.append(
            {
                "dataset": dataset_name,
                "segment_type": seg_type,
                "n_samples": seg_sample_counts[seg_type],
                "total_words_or_syllables": n_units,
                "total_qwen3_tokens": n_toks,
                "fertility": fertility,
                "multi_subword_ratio_pct": multi_pct,
            }
        )

    overall_units = seg_units["vi_text"] + seg_units["math_expr_digits"]
    overall_tokens = seg_tokens["vi_text"] + seg_tokens["math_expr_digits"]
    overall_multi = seg_multi["vi_text"] + seg_multi["math_expr_digits"]
    fertility_rows.append(
        {
            "dataset": dataset_name,
            "segment_type": "overall",
            "n_samples": len(records),
            "total_words_or_syllables": overall_units,
            "total_qwen3_tokens": overall_tokens,
            "fertility": round(overall_tokens / overall_units, 4) if overall_units > 0 else 0.0,
            "multi_subword_ratio_pct": (
                round(100.0 * overall_multi / overall_units, 2) if overall_units > 0 else 0.0
            ),
        }
    )

    return fertility_rows, length_rows


def write_csv(path: Path, columns: list[str], rows: list[dict[str, Any]]) -> None:
    """Write rows to CSV using UTF-8 and LF line endings."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row[col] for col in columns})


def run_analysis(
    xlsum_path: Path = DEFAULT_XLSUM_PATH,
    mgsm_path: Path = DEFAULT_MGSM_PATH,
    fertility_csv: Path = DEFAULT_FERTILITY_CSV,
    length_stats_csv: Path = DEFAULT_LENGTH_STATS_CSV,
    tokenizer: OffsetTokenizer | None = None,
    tokenizer_id: str = TOKENIZER_ID,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run fertility & length analysis on both frozen Vietnamese datasets."""
    if tokenizer is None:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(tokenizer_id, use_fast=True)

    xlsum_rows = load_jsonl(xlsum_path)
    mgsm_rows = load_jsonl(mgsm_path)

    f_xlsum, l_xlsum = analyze_dataset(
        dataset_name="xlsum",
        records=xlsum_rows,
        fields=["source_text", "reference_summary"],
        tokenizer=tokenizer,
        primary_field="source_text",
    )
    f_mgsm, l_mgsm = analyze_dataset(
        dataset_name="global_mgsm",
        records=mgsm_rows,
        fields=["question"],
        tokenizer=tokenizer,
        primary_field="question",
    )

    all_fertility = f_xlsum + f_mgsm
    all_lengths = l_xlsum + l_mgsm
    write_csv(fertility_csv, FERTILITY_COLUMNS, all_fertility)
    write_csv(length_stats_csv, LENGTH_STATS_COLUMNS, all_lengths)
    return all_fertility, all_lengths


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Analyze Qwen/Qwen3-8B tokenizer fertility on frozen Vietnamese datasets."
    )
    parser.add_argument("--xlsum", type=Path, default=DEFAULT_XLSUM_PATH)
    parser.add_argument("--mgsm", type=Path, default=DEFAULT_MGSM_PATH)
    parser.add_argument("--fertility-csv", type=Path, default=DEFAULT_FERTILITY_CSV)
    parser.add_argument("--length-stats-csv", type=Path, default=DEFAULT_LENGTH_STATS_CSV)
    parser.add_argument("--tokenizer-id", type=str, default=TOKENIZER_ID)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    fertility_rows, length_rows = run_analysis(
        xlsum_path=args.xlsum,
        mgsm_path=args.mgsm,
        fertility_csv=args.fertility_csv,
        length_stats_csv=args.length_stats_csv,
        tokenizer_id=args.tokenizer_id,
    )
    print(f"[VN-TOKENIZER] Wrote {len(fertility_rows)} rows to {args.fertility_csv}")
    for row in fertility_rows:
        print(
            f"  {row['dataset']:11s} | {row['segment_type']:16s} | n={row['n_samples']:3d} | "
            f"units={row['total_words_or_syllables']:6d} | toks={row['total_qwen3_tokens']:6d} | "
            f"fertility={row['fertility']:.4f} | multi={row['multi_subword_ratio_pct']:.2f}%"
        )
    print(f"[VN-TOKENIZER] Wrote {len(length_rows)} rows to {args.length_stats_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
