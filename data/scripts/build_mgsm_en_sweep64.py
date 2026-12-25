"""Build frozen English control dataset `data/frozen/global_mgsm_en_sweep64.jsonl`.

Aligns 1-to-1 with `data/frozen/global_mgsm_vi_sweep64.jsonl` by `orig_id` using
`CohereLabs/global-mgsm` (`en`, split `test`), preserving `sample_id`, `length_bin`,
`in_sweep64`, `ground_truth_num`, and `orig_id` for paired EN vs. VI comparisons.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

# Avoid hf_xet hangs on Windows and silence symlink cache warnings
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from build_datasets import (  # noqa: E402
    TOKENIZER_ID,
    clean_nfc_text,
    normalize_numeric_answer,
    write_jsonl,
)

DEFAULT_VI_SWEEP64 = REPO_ROOT / "data" / "frozen" / "global_mgsm_vi_sweep64.jsonl"
DEFAULT_OUTPUT = REPO_ROOT / "data" / "frozen" / "global_mgsm_en_sweep64.jsonl"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_qwen_tokenizer(tokenizer_id: str) -> Any:
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(tokenizer_id, local_files_only=True)
    except OSError:
        return AutoTokenizer.from_pretrained(tokenizer_id)


def build_en_records(
    vi_rows: list[dict[str, Any]],
    en_ds: Any,
    tokenizer: Any,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    n_en = len(en_ds)
    for vi_row in vi_rows:
        orig_id_str = str(vi_row["orig_id"])
        if not orig_id_str.isdigit():
            raise ValueError(
                f"Expected numeric orig_id for {vi_row['sample_id']}, got {orig_id_str!r}"
            )
        idx = int(orig_id_str)
        if idx < 0 or idx >= n_en:
            raise IndexError(
                f"orig_id={idx} for {vi_row['sample_id']} out of range for EN split (len={n_en})"
            )

        en_row = en_ds[idx]
        en_question = clean_nfc_text(str(en_row["question"]))
        en_gt = normalize_numeric_answer(en_row["answer"])
        vi_gt = str(vi_row["ground_truth_num"])
        if en_gt != vi_gt:
            raise ValueError(
                f"Ground-truth mismatch for {vi_row['sample_id']} (orig_id={idx}): "
                f"EN={en_gt!r} != VI={vi_gt!r}"
            )

        tok_len = len(tokenizer.encode(en_question, add_special_tokens=False))
        records.append(
            {
                "sample_id": vi_row["sample_id"],
                "task": "math_en",
                "in_sweep64": True,
                "length_bin": vi_row["length_bin"],
                "question": en_question,
                "ground_truth_num": vi_gt,
                "reference_solution": None,
                "question_token_len": tok_len,
                "orig_id": orig_id_str,
            }
        )
    return records


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build frozen global_mgsm_en_sweep64.jsonl aligned with VI sweep64."
    )
    parser.add_argument("--vi-sweep64", type=Path, default=DEFAULT_VI_SWEEP64)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--tokenizer-id", type=str, default=TOKENIZER_ID)
    args = parser.parse_args(argv)

    import datasets

    vi_rows = load_jsonl(args.vi_sweep64)
    if len(vi_rows) != 64:
        raise ValueError(f"Expected 64 rows in {args.vi_sweep64}, got {len(vi_rows)}")

    en_ds = datasets.load_dataset("CohereLabs/global-mgsm", "en", split="test")
    tokenizer = load_qwen_tokenizer(args.tokenizer_id)
    en_records = build_en_records(vi_rows, en_ds, tokenizer)
    write_jsonl(args.output, en_records)
    print(f"[Global-MGSM-EN] Wrote {len(en_records)} aligned rows -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
