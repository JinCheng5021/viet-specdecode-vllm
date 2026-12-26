"""Automatic Vietnamese math evaluator for Phần 3B (docs/SCHEMA_CONTRACT.md §7.3).

Reads benchmark raw outputs (`results/raw/{config_id}.jsonl.gz`, filtered to `repeat_idx == 0`)
and a frozen math dataset (`data/frozen/global_mgsm_vi_250.jsonl` or `pilot_vigsm8k_50.jsonl`),
then outputs:
  - `results/eval/math_eval_per_sample.jsonl`
  - `results/eval/math_eval_summary.csv` (exact 9 columns, UTF-8, LF)
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import re
import unicodedata
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

MATH_SUMMARY_COLUMNS: tuple[str, ...] = (
    "config_id",
    "target_quant",
    "drafter",
    "n_samples",
    "pass_at_1_pct",
    "cjk_leakage_pct",
    "repetition_loop_pct",
    "truncation_pct",
    "mean_completion_tokens",
)

THINK_CLOSED_RE = re.compile(r"<think>.*?</think>", flags=re.IGNORECASE | re.DOTALL)
THINK_UNCLOSED_RE = re.compile(r"<think>.*$", flags=re.IGNORECASE | re.DOTALL)
CJK_RE = re.compile(r"[\u4e00-\u9fff]")
WORD_PUNCT_TOKEN_RE = re.compile(r"[^\W_]+|[^\s\w]", flags=re.UNICODE)

# Matches numbers with optional sign and optional thousands/decimal separators
NUM_CANDIDATE_RE = re.compile(
    r"(?<![A-Za-zÀ-ỹ\d])"
    r"([+\-−–]?(?:\d{1,3}(?:[., ]\d{3})+(?:[.,]\d+)?|\d+(?:[.,]\d+)?))"
    r"(?![\d])"
)

PRIMARY_PREFIX_RE = re.compile(
    r"(?:\*{1,2}|_{1,2})?\s*(?:đáp\s*án\s*cuối\s*cùng|final\s*answer)\s*(?:\*{1,2}|_{1,2})?\s*:?\s*(?:\*{1,2}|_{1,2})?\s*(.+)",
    flags=re.IGNORECASE,
)
HASH_PREFIX_RE = re.compile(r"####\s*(.+)")
SECONDARY_PREFIX_RE = re.compile(
    r"(?:\*{1,2}|_{1,2})?\s*(?:đáp\s*án|kết\s*quả|answer)\s*(?:\*{1,2}|_{1,2})?\s*:\s*(?:\*{1,2}|_{1,2})?\s*(.+)",
    flags=re.IGNORECASE,
)


def parse_config_id(config_id: str) -> dict[str, str]:
    """Parse an 8-segment config_id per docs/SCHEMA_CONTRACT.md §1."""
    parts = config_id.split("__")
    if len(parts) != 8:
        raise ValueError(
            f"Invalid config_id {config_id!r}: expected 8 '__'-separated segments, got {len(parts)}"
        )
    return {
        "target_quant": parts[0],
        "drafter": parts[1],
        "k_mode": parts[2],
        "batch": parts[3],
        "ctx": parts[4],
        "cg": parts[5],
        "temp": parts[6],
        "task": parts[7],
    }


def strip_thinking(text: str) -> str:
    """Remove `<think>...</think>` blocks (and any truncated unclosed `<think>...`)."""
    s = unicodedata.normalize("NFC", text)
    s = THINK_CLOSED_RE.sub("", s)
    s = THINK_UNCLOSED_RE.sub("", s)
    return s.strip()


def normalize_number(raw: str | float | None) -> str | None:
    """Normalize a Vietnamese or international numeric string to canonical Decimal form.

    Handles:
      - Vietnamese thousands & decimals: `1.200.000`, `1.200`, `12,5`, `1.250,5`, `0,125`
      - International thousands & decimals: `1,200,000`, `70,000`, `3.5`, `1,250.5`, `0.125`
      - Space-separated thousands: `1 200 000`, `25 000,50`
      - Negatives & Unicode minus signs: `-42`, `−7.25`, `–12,5`
      - Surrounding formatting: `$70.000$`, `**42**`, trailing `.` / `,`
    """
    if raw is None:
        return None
    s = unicodedata.normalize("NFC", str(raw)).strip()
    if not s:
        return None

    s = s.replace("\u2212", "-").replace("\u2013", "-").replace("\u2014", "-")
    s = s.replace("\u00a0", " ").replace("\u202f", " ")
    s = s.strip(" $*`_")
    # Strip LaTeX brace grouping inside numbers, e.g. 1{,}250 -> 1,250
    s = re.sub(r"\{([.,])\}", r"\1", s)
    # Strip trailing sentence punctuation
    s = s.rstrip(".,;:!?")
    s = re.sub(r"\s+", " ", s).strip()
    if not s:
        return None

    # Space-separated thousands, e.g. "1 200 000" or "25 000,50"
    if re.fullmatch(r"[+-]?\d{1,3}(?: \d{3})+(?:[.,]\d+)?", s):
        s = s.replace(" ", "").replace(",", ".")
    elif " " in s:
        return None
    # Both '.' and ',' present
    elif "." in s and "," in s:
        if re.fullmatch(r"[+-]?\d{1,3}(?:\.\d{3})+,\d+", s):
            # Vietnamese style: 1.250,5 / 1.200.000,75
            s = s.replace(".", "").replace(",", ".")
        elif re.fullmatch(r"[+-]?\d{1,3}(?:,\d{3})+\.\d+", s):
            # International style: 1,250.5 / 1,200,000.75
            s = s.replace(",", "")
        else:
            return None
    # Multiple dots -> unambiguous thousands (e.g. 1.200.000)
    elif s.count(".") >= 2:
        if re.fullmatch(r"[+-]?\d{1,3}(?:\.\d{3}){2,}", s):
            s = s.replace(".", "")
        else:
            return None
    # Multiple commas -> unambiguous thousands (e.g. 1,200,000)
    elif s.count(",") >= 2:
        if re.fullmatch(r"[+-]?\d{1,3}(?:,\d{3}){2,}", s):
            s = s.replace(",", "")
        else:
            return None
    # Single comma
    elif "," in s:
        if re.fullmatch(r"[+-]?[1-9]\d{0,2},\d{3}", s):
            s = s.replace(",", "")
        elif re.fullmatch(r"[+-]?\d+,\d+", s):
            s = s.replace(",", ".")
        else:
            return None
    # Single dot
    elif "." in s:
        if re.fullmatch(r"[+-]?[1-9]\d{0,2}\.\d{3}", s):
            # Vietnamese thousands separator (e.g. 1.200, 70.000); 0.125 and 3.5 stay decimal
            s = s.replace(".", "")
        elif not re.fullmatch(r"[+-]?\d+\.\d+", s):
            return None
    elif not re.fullmatch(r"[+-]?\d+", s):
        return None

    try:
        dec = Decimal(s)
    except InvalidOperation:
        return None

    if not dec.is_finite():
        return None

    normalized = format(dec.normalize(), "f")
    if "." in normalized:
        normalized = normalized.rstrip("0").rstrip(".")
    if normalized in ("-0", "+0", ""):
        normalized = "0"
    return normalized


def _extract_all_boxed(text: str) -> list[str]:
    """Extract contents of all `\\boxed{...}` expressions, supporting nested braces."""
    results: list[str] = []
    marker = "\\boxed{"
    idx = 0
    while True:
        start = text.find(marker, idx)
        if start == -1:
            break
        pos = start + len(marker)
        depth = 1
        while pos < len(text) and depth > 0:
            ch = text[pos]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            pos += 1
        if depth == 0:
            results.append(text[start + len(marker) : pos - 1])
            idx = pos
        else:
            break
    return results


def _first_valid_number(segment: str) -> str | None:
    """Return the first parseable number in a short answer segment."""
    boxed = _extract_all_boxed(segment)
    for item in reversed(boxed):
        cleaned = re.sub(r"\{([.,])\}", r"\1", item)
        for match in NUM_CANDIDATE_RE.finditer(cleaned):
            norm = normalize_number(match.group(1))
            if norm is not None:
                return norm
    if "=" in segment:
        rhs = segment.rsplit("=", 1)[1]
        for match in NUM_CANDIDATE_RE.finditer(rhs):
            norm = normalize_number(match.group(1))
            if norm is not None:
                return norm
    for match in NUM_CANDIDATE_RE.finditer(segment):
        norm = normalize_number(match.group(1))
        if norm is not None:
            return norm
    return None


def _last_valid_number(text: str) -> str | None:
    """Return the last parseable number in a block of text."""
    candidates = [m.group(1) for m in NUM_CANDIDATE_RE.finditer(text)]
    for raw in reversed(candidates):
        norm = normalize_number(raw)
        if norm is not None:
            return norm
    return None


def extract_final_answer_with_method(output_text: str | None) -> tuple[str | None, str]:
    """Extract the final numeric answer and the extraction tier method name.

    Priority after stripping `<think>...</think>`:
      1. `primary_prefix`: Last explicit `Đáp án cuối cùng:` line
      2. `hash_prefix`: Last `####` line (GSM8K convention)
      3. `boxed`: Last `\\boxed{...}` expression
      4. `secondary_prefix`: Last `Đáp án:` / `Kết quả:` line
      5. `last_number`: Last numeric token in the remaining text
      6. `none`: No parseable number found
    """
    if not output_text:
        return None, "none"
    text = strip_thinking(output_text)
    if not text:
        return None, "none"

    # 1. Standardized Vietnamese answer prefix
    primary_matches = list(PRIMARY_PREFIX_RE.finditer(text))
    for match in reversed(primary_matches):
        ans = _first_valid_number(match.group(1))
        if ans is not None:
            return ans, "primary_prefix"

    # 2. GSM8K #### fallback
    hash_matches = list(HASH_PREFIX_RE.finditer(text))
    for match in reversed(hash_matches):
        ans = _first_valid_number(match.group(1))
        if ans is not None:
            return ans, "hash_prefix"

    # 3. LaTeX \boxed{...} fallback
    boxed_items = _extract_all_boxed(text)
    for item in reversed(boxed_items):
        ans = _first_valid_number(item)
        if ans is not None:
            return ans, "boxed"

    # 4. Secondary Vietnamese prefix fallback
    secondary_matches = list(SECONDARY_PREFIX_RE.finditer(text))
    for match in reversed(secondary_matches):
        ans = _first_valid_number(match.group(1))
        if ans is not None:
            return ans, "secondary_prefix"

    # 5. Final fallback: last numeric token
    last_num = _last_valid_number(text)
    if last_num is not None:
        return last_num, "last_number"
    return None, "none"


def extract_final_answer(output_text: str | None) -> str | None:
    """Extract and normalize the final numeric answer from a model output."""
    return extract_final_answer_with_method(output_text)[0]


def numbers_equal(pred: str | None, ground_truth: str | None) -> bool:
    """Compare two normalized numeric strings via Decimal equality."""
    if pred is None or ground_truth is None:
        return False
    pred_norm = normalize_number(pred)
    truth_norm = normalize_number(ground_truth)
    if pred_norm is None or truth_norm is None:
        return False
    try:
        return Decimal(pred_norm) == Decimal(truth_norm)
    except InvalidOperation:
        return False


def has_cjk(text: str | None) -> bool:
    """Detect CJK Unified Ideograph leakage (`[\\u4e00-\\u9fff]`) in full output_text."""
    if not text:
        return False
    return bool(CJK_RE.search(unicodedata.normalize("NFC", text)))


def has_rep_loop(
    text: str | None,
    ngram_size: int = 8,
    min_consecutive: int = 3,
) -> bool:
    """Detect consecutive repetition loops of any contiguous span of length >= ngram_size.

    Per docs/SCHEMA_CONTRACT.md §7.3, returns True when a token/word n-gram of length
    >= `ngram_size` (default 8) repeats consecutively >= `min_consecutive` (default 3) times.
    Runs in O(N) on non-repetitive text by indexing 8-gram anchor positions.
    """
    if not text:
        return False
    norm = unicodedata.normalize("NFC", text).lower()
    tokens = WORD_PUNCT_TOKEN_RE.findall(norm)
    n_tok = len(tokens)
    if n_tok < ngram_size * min_consecutive:
        return False

    positions: dict[tuple[str, ...], list[int]] = defaultdict(list)
    for idx in range(n_tok - ngram_size + 1):
        anchor = tuple(tokens[idx : idx + ngram_size])
        prev_list = positions[anchor]
        for prev_idx in prev_list:
            period = idx - prev_idx
            if period < ngram_size:
                continue
            end_needed = prev_idx + period * min_consecutive
            if end_needed > n_tok:
                continue
            unit = tokens[prev_idx : prev_idx + period]
            if all(
                tokens[prev_idx + r * period : prev_idx + (r + 1) * period] == unit
                for r in range(1, min_consecutive)
            ):
                return True
        prev_list.append(idx)
    return False


def is_truncated(record: dict[str, Any]) -> bool:
    """Return True if the request hit max_tokens (`finish_reason == 'length'`)."""
    return record.get("finish_reason") == "length"


def load_jsonl_records(path: Path) -> list[dict[str, Any]]:
    """Read a `.jsonl` or `.jsonl.gz` file into a list of dicts."""
    records: list[dict[str, Any]] = []
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if stripped:
                    records.append(json.loads(stripped))
    else:
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if stripped:
                    records.append(json.loads(stripped))
    return records


def evaluate_math_run(
    raw_path: Path,
    dataset_path: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Evaluate one raw benchmark `.jsonl.gz` file against a frozen math dataset."""
    dataset_rows = load_jsonl_records(dataset_path)
    truth_by_id: dict[str, str] = {}
    for row in dataset_rows:
        sample_id = str(row["sample_id"])
        truth_by_id[sample_id] = str(row["ground_truth_num"])

    raw_rows = load_jsonl_records(raw_path)
    filtered_raw = [r for r in raw_rows if int(r.get("repeat_idx", 0)) == 0]
    if not filtered_raw:
        raise ValueError(f"No repeat_idx == 0 records found in {raw_path}")

    # Infer config_id from records or filename
    config_ids = {str(r["config_id"]) for r in filtered_raw if r.get("config_id")}
    if len(config_ids) > 1:
        raise ValueError(f"Multiple config_ids found in {raw_path}: {sorted(config_ids)}")
    if config_ids:
        config_id = next(iter(config_ids))
    else:
        stem = raw_path.name
        for suffix in (".jsonl.gz", ".jsonl"):
            if stem.endswith(suffix):
                stem = stem[: -len(suffix)]
                break
        config_id = stem

    meta = parse_config_id(config_id)

    # Deduplicate by sample_id within repeat_idx == 0 (fail loudly on duplicates)
    seen_ids: set[str] = set()
    ordered_raw: list[dict[str, Any]] = []
    for row in filtered_raw:
        sid = str(row["sample_id"])
        if sid in seen_ids:
            raise ValueError(f"Duplicate sample_id {sid!r} with repeat_idx == 0 in {raw_path}")
        if sid not in truth_by_id:
            raise ValueError(f"sample_id {sid!r} from {raw_path} not found in {dataset_path}")
        seen_ids.add(sid)
        ordered_raw.append(row)
    ordered_raw.sort(key=lambda r: str(r["sample_id"]))

    per_sample: list[dict[str, Any]] = []
    n_correct = 0
    n_cjk = 0
    n_rep = 0
    n_trunc = 0
    completion_tokens_vals: list[float] = []

    for row in ordered_raw:
        sid = str(row["sample_id"])
        output_text = row.get("output_text")
        truth_num = truth_by_id[sid]
        pred_num = extract_final_answer(output_text)
        correct = numbers_equal(pred_num, truth_num)
        cjk = has_cjk(output_text)
        rep = has_rep_loop(output_text)
        trunc = is_truncated(row)

        n_correct += int(correct)
        n_cjk += int(cjk)
        n_rep += int(rep)
        n_trunc += int(trunc)
        if row.get("completion_tokens") is not None:
            completion_tokens_vals.append(float(row["completion_tokens"]))

        per_sample.append(
            {
                "config_id": config_id,
                "sample_id": sid,
                "pred_num": pred_num,
                "ground_truth_num": truth_num,
                "is_correct": correct,
                "has_cjk": cjk,
                "has_rep_loop": rep,
                "is_truncated": trunc,
            }
        )

    n_samples = len(per_sample)
    mean_comp_tok: float | None = (
        round(sum(completion_tokens_vals) / len(completion_tokens_vals), 4)
        if completion_tokens_vals
        else None
    )

    summary: dict[str, Any] = {
        "config_id": config_id,
        "target_quant": meta["target_quant"],
        "drafter": meta["drafter"],
        "n_samples": n_samples,
        "pass_at_1_pct": round(100.0 * n_correct / n_samples, 4),
        "cjk_leakage_pct": round(100.0 * n_cjk / n_samples, 4),
        "repetition_loop_pct": round(100.0 * n_rep / n_samples, 4),
        "truncation_pct": round(100.0 * n_trunc / n_samples, 4),
        "mean_completion_tokens": mean_comp_tok,
    }
    return per_sample, summary


def write_per_sample_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    """Write per-sample JSONL in UTF-8 with LF endings."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def write_summary_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write math_eval_summary.csv with exact 9 columns, UTF-8, LF, empty string for None."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(MATH_SUMMARY_COLUMNS), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            formatted = {
                col: ("" if row.get(col) is None else row[col]) for col in MATH_SUMMARY_COLUMNS
            }
            writer.writerow(formatted)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate Vietnamese math reasoning outputs per SCHEMA_CONTRACT.md §7.3."
    )
    parser.add_argument(
        "--raw",
        nargs="+",
        required=True,
        type=Path,
        help="One or more results/raw/{config_id}.jsonl.gz (or .jsonl) files.",
    )
    parser.add_argument(
        "--dataset",
        required=True,
        type=Path,
        help="Frozen math JSONL dataset (e.g. data/frozen/global_mgsm_vi_250.jsonl).",
    )
    parser.add_argument(
        "--per-sample-out",
        type=Path,
        default=Path("results/eval/math_eval_per_sample.jsonl"),
        help="Output path for per-sample JSONL.",
    )
    parser.add_argument(
        "--summary-out",
        type=Path,
        default=Path("results/eval/math_eval_summary.csv"),
        help="Output path for 9-column summary CSV.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    all_per_sample: list[dict[str, Any]] = []
    all_summaries: list[dict[str, Any]] = []
    for raw_path in args.raw:
        per_sample, summary = evaluate_math_run(raw_path, args.dataset)
        all_per_sample.extend(per_sample)
        all_summaries.append(summary)

    write_per_sample_jsonl(args.per_sample_out, all_per_sample)
    write_summary_csv(args.summary_out, all_summaries)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
