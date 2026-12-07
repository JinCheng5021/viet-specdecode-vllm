"""Token-level lossless exact match evaluator for Phần 3A (docs/SCHEMA_CONTRACT.md §7.2).

Compares Speculative Decoding raw outputs against Target-only reference outputs
(`.jsonl.gz`, filtered to `repeat_idx == 0`) with optional `--sweep64-only` filtering
for Quantization 64-sample checks.

Dual-branch token ID handling (§7.2):
  - `vllm_api`: when both files provide non-null `output_token_ids` for every matched sample
  - `retokenized`: fallback using `Qwen/Qwen3-8B` (`add_special_tokens=False`) on `output_text`

Outputs `results/eval/exact_match_summary.csv` (exact 11 columns, UTF-8, LF).
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import statistics
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

DEFAULT_TOKENIZER_ID = "Qwen/Qwen3-8B"

EXACT_MATCH_COLUMNS: tuple[str, ...] = (
    "spec_config_id",
    "ref_config_id",
    "task",
    "target_quant",
    "drafter",
    "n_samples",
    "token_id_source",
    "seq_exact_match_pct",
    "token_match_pct",
    "mean_first_div_pos",
    "median_first_div_pos",
)


class TokenizerLike(Protocol):
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]: ...


@dataclass(frozen=True)
class SequenceComparison:
    """Result of comparing two token ID sequences."""

    is_exact: bool
    first_div_pos: int | None
    matched_tokens: int
    max_tokens: int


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


def _infer_config_id(records: list[dict[str, Any]], path: Path) -> str:
    config_ids = {str(r["config_id"]) for r in records if r.get("config_id")}
    if len(config_ids) > 1:
        raise ValueError(f"Multiple config_ids found in {path}: {sorted(config_ids)}")
    if config_ids:
        return next(iter(config_ids))
    stem = path.name
    for suffix in (".jsonl.gz", ".jsonl"):
        if stem.endswith(suffix):
            return stem[: -len(suffix)]
    return stem


def _index_by_sample_id(
    records: list[dict[str, Any]],
    path: Path,
    *,
    sweep64_only: bool,
) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}
    for row in records:
        if int(row.get("repeat_idx", 0)) != 0:
            continue
        if sweep64_only and not bool(row.get("in_sweep64")):
            continue
        sid = str(row["sample_id"])
        if sid in indexed:
            raise ValueError(f"Duplicate sample_id {sid!r} with repeat_idx == 0 in {path}")
        indexed[sid] = row
    return indexed


def compare_token_sequences(
    spec_ids: Sequence[int],
    ref_ids: Sequence[int],
) -> SequenceComparison:
    """Compare two token ID sequences at token granularity."""
    n_spec = len(spec_ids)
    n_ref = len(ref_ids)
    min_len = min(n_spec, n_ref)
    max_len = max(n_spec, n_ref)

    first_div: int | None = None
    matched = 0
    for idx in range(min_len):
        if spec_ids[idx] == ref_ids[idx]:
            matched += 1
        elif first_div is None:
            first_div = idx

    if first_div is None and n_spec != n_ref:
        first_div = min_len

    is_exact = first_div is None
    return SequenceComparison(
        is_exact=is_exact,
        first_div_pos=first_div,
        matched_tokens=matched,
        max_tokens=max_len,
    )


def _load_hf_tokenizer(tokenizer_id: str) -> TokenizerLike:
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(tokenizer_id)


def _encode_text(
    text: str,
    tokenizer: TokenizerLike | Callable[[str], list[int]],
) -> list[int]:
    if hasattr(tokenizer, "encode"):
        return list(tokenizer.encode(text, add_special_tokens=False))
    return list(tokenizer(text))


def evaluate_exact_match_pair(
    spec_path: Path,
    ref_path: Path,
    *,
    sweep64_only: bool = False,
    tokenizer: TokenizerLike | Callable[[str], list[int]] | None = None,
    tokenizer_id: str = DEFAULT_TOKENIZER_ID,
) -> dict[str, Any]:
    """Compare one SpecDecode `.jsonl.gz` run against a Target-only reference run."""
    spec_raw = load_jsonl_records(spec_path)
    ref_raw = load_jsonl_records(ref_path)

    spec_by_id = _index_by_sample_id(spec_raw, spec_path, sweep64_only=sweep64_only)
    ref_by_id = _index_by_sample_id(ref_raw, ref_path, sweep64_only=sweep64_only)

    if not spec_by_id or not ref_by_id:
        raise ValueError(
            f"No eligible records to compare (spec={len(spec_by_id)}, ref={len(ref_by_id)}, "
            f"sweep64_only={sweep64_only})"
        )

    spec_ids_set = set(spec_by_id.keys())
    ref_ids_set = set(ref_by_id.keys())
    if spec_ids_set != ref_ids_set:
        only_spec = sorted(spec_ids_set - ref_ids_set)[:5]
        only_ref = sorted(ref_ids_set - spec_ids_set)[:5]
        raise ValueError(
            f"sample_id mismatch between {spec_path.name} ({len(spec_ids_set)}) and "
            f"{ref_path.name} ({len(ref_ids_set)}): only_in_spec={only_spec}, only_in_ref={only_ref}"
        )

    ordered_ids = sorted(spec_ids_set)
    spec_config_id = _infer_config_id(list(spec_by_id.values()), spec_path)
    ref_config_id = _infer_config_id(list(ref_by_id.values()), ref_path)
    spec_meta = parse_config_id(spec_config_id)
    parse_config_id(ref_config_id)

    # Dual-branch decision (§7.2): use vllm_api iff EVERY matched sample in BOTH files
    # has a non-null list in `output_token_ids`.
    both_have_api_ids = all(
        isinstance(spec_by_id[sid].get("output_token_ids"), list)
        and isinstance(ref_by_id[sid].get("output_token_ids"), list)
        for sid in ordered_ids
    )

    if both_have_api_ids:
        token_id_source = "vllm_api"
        active_tokenizer = None
    else:
        token_id_source = "retokenized"
        active_tokenizer = tokenizer if tokenizer is not None else _load_hf_tokenizer(tokenizer_id)

    n_exact = 0
    total_matched = 0
    total_max = 0
    div_positions: list[int] = []

    for sid in ordered_ids:
        spec_row = spec_by_id[sid]
        ref_row = ref_by_id[sid]

        if token_id_source == "vllm_api":
            spec_tok_ids = [int(t) for t in spec_row["output_token_ids"]]
            ref_tok_ids = [int(t) for t in ref_row["output_token_ids"]]
        else:
            assert active_tokenizer is not None
            spec_tok_ids = _encode_text(str(spec_row.get("output_text") or ""), active_tokenizer)
            ref_tok_ids = _encode_text(str(ref_row.get("output_text") or ""), active_tokenizer)

        comp = compare_token_sequences(spec_tok_ids, ref_tok_ids)
        if comp.is_exact:
            n_exact += 1
        elif comp.first_div_pos is not None:
            div_positions.append(comp.first_div_pos)
        total_matched += comp.matched_tokens
        total_max += comp.max_tokens

    n_samples = len(ordered_ids)
    seq_exact_match_pct = round(100.0 * n_exact / n_samples, 4)
    token_match_pct = round(100.0 * total_matched / total_max, 4) if total_max > 0 else 100.0
    mean_first_div_pos = round(statistics.mean(div_positions), 4) if div_positions else None
    median_first_div_pos = round(statistics.median(div_positions), 4) if div_positions else None

    return {
        "spec_config_id": spec_config_id,
        "ref_config_id": ref_config_id,
        "task": spec_meta["task"],
        "target_quant": spec_meta["target_quant"],
        "drafter": spec_meta["drafter"],
        "n_samples": n_samples,
        "token_id_source": token_id_source,
        "seq_exact_match_pct": seq_exact_match_pct,
        "token_match_pct": token_match_pct,
        "mean_first_div_pos": mean_first_div_pos,
        "median_first_div_pos": median_first_div_pos,
    }


def write_summary_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write exact_match_summary.csv with exact 11 columns, UTF-8, LF, empty string for None."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(EXACT_MATCH_COLUMNS), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            formatted = {
                col: ("" if row.get(col) is None else row[col]) for col in EXACT_MATCH_COLUMNS
            }
            writer.writerow(formatted)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Token-level lossless exact match evaluator per SCHEMA_CONTRACT.md §7.2."
    )
    parser.add_argument(
        "--pair",
        action="append",
        nargs=2,
        metavar=("SPEC_RAW", "REF_RAW"),
        required=True,
        help="Pair of (spec_raw.jsonl.gz, ref_raw.jsonl.gz) files to compare (repeatable).",
    )
    parser.add_argument(
        "--sweep64-only",
        action="store_true",
        help="Filter both files to in_sweep64 == true before joining on sample_id.",
    )
    parser.add_argument(
        "--tokenizer",
        default=DEFAULT_TOKENIZER_ID,
        help=f"HuggingFace tokenizer ID for retokenized fallback (default: {DEFAULT_TOKENIZER_ID}).",
    )
    parser.add_argument(
        "--summary-out",
        type=Path,
        default=Path("results/eval/exact_match_summary.csv"),
        help="Output path for 11-column exact_match_summary.csv.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    cached_tokenizer: TokenizerLike | None = None

    def _lazy_encode(text: str) -> list[int]:
        nonlocal cached_tokenizer
        if cached_tokenizer is None:
            cached_tokenizer = _load_hf_tokenizer(args.tokenizer)
        return list(cached_tokenizer.encode(text, add_special_tokens=False))

    summaries: list[dict[str, Any]] = []
    for spec_str, ref_str in args.pair:
        summary = evaluate_exact_match_pair(
            Path(spec_str),
            Path(ref_str),
            sweep64_only=args.sweep64_only,
            tokenizer=_lazy_encode,
            tokenizer_id=args.tokenizer,
        )
        summaries.append(summary)

    write_summary_csv(args.summary_out, summaries)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
