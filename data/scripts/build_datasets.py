"""Build and freeze the 5 Vietnamese benchmark datasets into data/frozen/.

Produces reproducible JSONL datasets (seed=42, UTF-8, LF, Unicode NFC) strictly
conforming to docs/SCHEMA_CONTRACT.md (Section 3):
  1. data/frozen/xlsum_vi_300.jsonl         (300 stratified samples, 64 in_sweep64)
  2. data/frozen/xlsum_vi_sweep64.jsonl     (exact copy of the 64 in_sweep64 rows)
  3. data/frozen/global_mgsm_vi_250.jsonl   (full 250 test samples, 64 in_sweep64)
  4. data/frozen/global_mgsm_vi_sweep64.jsonl (exact copy of the 64 in_sweep64 rows)
  5. data/frozen/pilot_vigsm8k_50.jsonl     (50 pilot samples, 0% overlap with MGSM)
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import unicodedata
from collections import Counter
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

# Avoid hf_xet hangs on Windows and silence symlink cache warnings
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import datasets
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
FROZEN_DIR = REPO_ROOT / "data" / "frozen"

SEED = 42
TOKENIZER_ID = "Qwen/Qwen3-8B"
XLSUM_PARQUET_TEST_URL = (
    "hf://datasets/csebuetnlp/xlsum@refs/convert/parquet/vietnamese/test/0000.parquet"
)

URL_OR_EMAIL_RE = re.compile(r"(?:https?://\S+|\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b)")
VN_UNDERSCORE_RE = re.compile(r"[A-Za-zÀ-ỹ]+_[A-Za-zÀ-ỹ]+")
NUMBER_EXTRACT_RE = re.compile(r"\d+(?:[.,]\d+)?")


def clean_nfc_text(text: str) -> str:
    """Normalize Vietnamese text to Unicode NFC and clean irregular whitespace."""
    s = unicodedata.normalize("NFC", text)
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def has_underscore_artifact(text: str) -> bool:
    stripped = URL_OR_EMAIL_RE.sub(" ", text)
    return bool(VN_UNDERSCORE_RE.search(stripped))


def normalize_numeric_answer(raw: Any) -> str:
    """Normalize a ground-truth numeric answer to plain international format."""
    s = unicodedata.normalize("NFC", str(raw)).strip()
    s = s.replace("−", "-").replace(" ", "")
    # Remove international thousands commas (e.g. "2,125", "1,450,000")
    if re.fullmatch(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?", s):
        s = s.replace(",", "")
    elif re.fullmatch(r"-?\d+,\d+", s):
        # Single comma decimal (e.g. "12,5")
        s = s.replace(",", ".")
    try:
        dec = Decimal(s)
    except InvalidOperation as exc:
        raise ValueError(f"Unparseable ground-truth numeric answer: {raw!r}") from exc
    normalized = format(dec.normalize(), "f")
    if "." in normalized:
        normalized = normalized.rstrip("0").rstrip(".")
    if normalized == "-0":
        normalized = "0"
    return normalized


def normalize_for_dedup(text: str) -> str:
    s = unicodedata.normalize("NFC", text).lower()
    s = re.sub(r"[^\w\s]", " ", s, flags=re.UNICODE)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def char_ngrams(text: str, n: int = 4) -> set[str]:
    norm = normalize_for_dedup(text)
    if len(norm) < n:
        return {norm}
    return {norm[i : i + n] for i in range(len(norm) - n + 1)}


def word_set(text: str) -> set[str]:
    return set(normalize_for_dedup(text).split())


def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def extract_number_signature(text: str) -> tuple[str, ...]:
    nums = NUMBER_EXTRACT_RE.findall(text)
    cleaned: list[str] = []
    for num in nums:
        if re.fullmatch(r"\d{1,3}(?:[.,]\d{3})+", num):
            cleaned.append(re.sub(r"[.,]", "", num))
        else:
            cleaned.append(num.replace(",", "."))
    return tuple(cleaned)


def assign_tertile_bins(lengths: list[int]) -> list[str]:
    """Assign 'short', 'medium', 'long' bins using deterministic tertile thresholds."""
    sorted_lens = sorted(lengths)
    n = len(sorted_lens)
    q1 = sorted_lens[n // 3]
    q2 = sorted_lens[(2 * n) // 3]
    bins: list[str] = []
    for length in lengths:
        if length <= q1:
            bins.append("short")
        elif length <= q2:
            bins.append("medium")
        else:
            bins.append("long")
    return bins


def allocate_quotas(bin_counts: dict[str, int], target_n: int) -> dict[str, int]:
    """Proportional largest-remainder allocation across ('short', 'medium', 'long')."""
    ordered_bins = ["short", "medium", "long"]
    total = sum(bin_counts.values())
    if target_n > total:
        raise ValueError(f"Cannot sample {target_n} from only {total} items")
    raw_quotas = {b: (bin_counts.get(b, 0) * target_n) / total for b in ordered_bins}
    quotas = {b: min(bin_counts.get(b, 0), int(raw_quotas[b])) for b in ordered_bins}
    remainder = target_n - sum(quotas.values())
    remainders = sorted(
        ordered_bins,
        key=lambda b: (raw_quotas[b] - int(raw_quotas[b]), bin_counts.get(b, 0)),
        reverse=True,
    )
    for b in remainders:
        if remainder == 0:
            break
        if quotas[b] < bin_counts.get(b, 0):
            quotas[b] += 1
            remainder -= 1
    return quotas


def stratified_sample_indices(
    items: list[dict[str, Any]],
    target_n: int,
    seed: int,
) -> list[int]:
    """Deterministically sample indices stratified by length_bin."""
    rng = random.Random(seed)
    by_bin: dict[str, list[int]] = {"short": [], "medium": [], "long": []}
    for idx, item in enumerate(items):
        by_bin[item["length_bin"]].append(idx)

    quotas = allocate_quotas({b: len(v) for b, v in by_bin.items()}, target_n)
    selected: list[int] = []
    for b in ("short", "medium", "long"):
        pool = list(by_bin[b])
        rng.shuffle(pool)
        selected.extend(pool[: quotas[b]])
    selected.sort()
    return selected


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def build_xlsum(tokenizer: Any, seed: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    ds = datasets.load_dataset("parquet", data_files={"test": [XLSUM_PARQUET_TEST_URL]}, split="test")
    candidates: list[dict[str, Any]] = []
    seen_orig_ids: set[str] = set()
    seen_texts: set[str] = set()
    skipped_underscore = 0
    skipped_short_or_empty = 0

    for row in ds:
        orig_id = clean_nfc_text(str(row["id"]))
        title = clean_nfc_text(str(row["title"]))
        source_text = clean_nfc_text(str(row["text"]))
        ref_summary = clean_nfc_text(str(row["summary"]))

        if not orig_id or not title or not source_text or not ref_summary:
            skipped_short_or_empty += 1
            continue
        if orig_id in seen_orig_ids:
            continue
        norm_src = normalize_for_dedup(source_text)
        if norm_src in seen_texts:
            continue
        if (
            has_underscore_artifact(title)
            or has_underscore_artifact(source_text)
            or has_underscore_artifact(ref_summary)
        ):
            skipped_underscore += 1
            continue

        tok_len = len(tokenizer.encode(source_text, add_special_tokens=False))
        if tok_len < 50:
            skipped_short_or_empty += 1
            continue

        seen_orig_ids.add(orig_id)
        seen_texts.add(norm_src)
        candidates.append(
            {
                "orig_id": orig_id,
                "title": title,
                "source_text": source_text,
                "reference_summary": ref_summary,
                "source_char_len": len(source_text),
                "source_token_len": tok_len,
            }
        )

    # Sort deterministically by orig_id before assigning bins and sampling
    candidates.sort(key=lambda r: r["orig_id"])
    bins = assign_tertile_bins([r["source_token_len"] for r in candidates])
    for rec, lb in zip(candidates, bins, strict=True):
        rec["length_bin"] = lb

    picked_indices = stratified_sample_indices(candidates, target_n=300, seed=seed)
    picked = [candidates[i] for i in picked_indices]

    # Re-bin the 300 selected articles so short/medium/long are cleanly balanced on the frozen set
    picked_bins = assign_tertile_bins([r["source_token_len"] for r in picked])
    for rec, lb in zip(picked, picked_bins, strict=True):
        rec["length_bin"] = lb

    sweep_indices = set(stratified_sample_indices(picked, target_n=64, seed=seed))

    full_records: list[dict[str, Any]] = []
    sweep_records: list[dict[str, Any]] = []
    for i, rec in enumerate(picked, start=1):
        in_sweep = (i - 1) in sweep_indices
        out = {
            "sample_id": f"xlsum_{i:04d}",
            "task": "sum",
            "in_sweep64": in_sweep,
            "length_bin": rec["length_bin"],
            "title": rec["title"],
            "source_text": rec["source_text"],
            "reference_summary": rec["reference_summary"],
            "source_char_len": rec["source_char_len"],
            "source_token_len": rec["source_token_len"],
            "orig_id": rec["orig_id"],
        }
        full_records.append(out)
        if in_sweep:
            sweep_records.append(out)

    print(
        f"[XL-Sum] raw={len(ds)} clean={len(candidates)} "
        f"(skipped_empty_short={skipped_short_or_empty}, skipped_underscore={skipped_underscore}) "
        f"-> full=300 bins={dict(Counter(r['length_bin'] for r in full_records))} "
        f"sweep64={len(sweep_records)} bins={dict(Counter(r['length_bin'] for r in sweep_records))}"
    )
    return full_records, sweep_records


def build_global_mgsm(
    tokenizer: Any, seed: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    ds = datasets.load_dataset("CohereLabs/global-mgsm", "vi", split="test")
    rows: list[dict[str, Any]] = []
    for idx, row in enumerate(ds):
        question = clean_nfc_text(str(row["question"]))
        gt_num = normalize_numeric_answer(row["answer"])
        tok_len = len(tokenizer.encode(question, add_special_tokens=False))
        rows.append(
            {
                "orig_id": str(idx),
                "question": question,
                "ground_truth_num": gt_num,
                "reference_solution": None,
                "question_token_len": tok_len,
            }
        )

    bins = assign_tertile_bins([r["question_token_len"] for r in rows])
    for rec, lb in zip(rows, bins, strict=True):
        rec["length_bin"] = lb

    sweep_indices = set(stratified_sample_indices(rows, target_n=64, seed=seed))

    full_records: list[dict[str, Any]] = []
    sweep_records: list[dict[str, Any]] = []
    for i, rec in enumerate(rows, start=1):
        in_sweep = (i - 1) in sweep_indices
        out = {
            "sample_id": f"mgsm_{i:04d}",
            "task": "math",
            "in_sweep64": in_sweep,
            "length_bin": rec["length_bin"],
            "question": rec["question"],
            "ground_truth_num": rec["ground_truth_num"],
            "reference_solution": rec["reference_solution"],
            "question_token_len": rec["question_token_len"],
            "orig_id": rec["orig_id"],
        }
        full_records.append(out)
        if in_sweep:
            sweep_records.append(out)

    print(
        f"[Global-MGSM] full={len(full_records)} "
        f"bins={dict(Counter(r['length_bin'] for r in full_records))} "
        f"sweep64={len(sweep_records)} bins={dict(Counter(r['length_bin'] for r in sweep_records))}"
    )
    return full_records, sweep_records


def build_pilot_vigsm8k(
    tokenizer: Any,
    mgsm_records: list[dict[str, Any]],
    seed: int,
) -> list[dict[str, Any]]:
    ds = datasets.load_dataset("hllj/vi_gsm8k", split="test")

    mgsm_norm_set = {normalize_for_dedup(r["question"]) for r in mgsm_records}
    mgsm_fingerprints = [
        (
            r["ground_truth_num"],
            char_ngrams(r["question"], 4),
            word_set(r["question"]),
            extract_number_signature(r["question"]),
        )
        for r in mgsm_records
    ]

    disjoint_pool: list[dict[str, Any]] = []
    dedup_reasons: Counter[str] = Counter()
    seen_norm: set[str] = set()

    for idx, row in enumerate(ds):
        question = clean_nfc_text(str(row["question"]))
        if not question:
            dedup_reasons["empty"] += 1
            continue
        try:
            gt_num = normalize_numeric_answer(row["answer"])
        except ValueError:
            dedup_reasons["bad_answer"] += 1
            continue

        norm_q = normalize_for_dedup(question)
        if norm_q in mgsm_norm_set:
            dedup_reasons["exact_match_mgsm"] += 1
            continue
        if norm_q in seen_norm:
            dedup_reasons["internal_dup"] += 1
            continue

        cng = char_ngrams(question, 4)
        words = word_set(question)
        nums = extract_number_signature(question)

        is_overlap = False
        for m_ans, m_cng, m_words, m_nums in mgsm_fingerprints:
            cj = jaccard(cng, m_cng)
            wj = jaccard(words, m_words)
            if cj >= 0.35 or wj >= 0.40:
                dedup_reasons["fuzzy_text_overlap"] += 1
                is_overlap = True
                break
            if gt_num == m_ans and len(nums) >= 2 and nums == m_nums:
                dedup_reasons["same_numbers_and_answer"] += 1
                is_overlap = True
                break
            if gt_num == m_ans and len(nums) >= 1 and (cj >= 0.18 or wj >= 0.22):
                dedup_reasons["answer_plus_partial_text"] += 1
                is_overlap = True
                break
        if is_overlap:
            continue

        seen_norm.add(norm_q)
        explanation = row.get("explanation")
        ref_sol = clean_nfc_text(str(explanation)) if explanation else None
        orig_id = str(row["index"]) if row.get("index") is not None else str(idx)
        tok_len = len(tokenizer.encode(question, add_special_tokens=False))
        disjoint_pool.append(
            {
                "orig_id": orig_id,
                "question": question,
                "ground_truth_num": gt_num,
                "reference_solution": ref_sol,
                "question_token_len": tok_len,
            }
        )

    bins = assign_tertile_bins([r["question_token_len"] for r in disjoint_pool])
    for rec, lb in zip(disjoint_pool, bins, strict=True):
        rec["length_bin"] = lb

    picked_indices = stratified_sample_indices(disjoint_pool, target_n=50, seed=seed)
    picked = [disjoint_pool[i] for i in picked_indices]
    picked_bins = assign_tertile_bins([r["question_token_len"] for r in picked])

    pilot_records: list[dict[str, Any]] = []
    for i, (rec, lb) in enumerate(zip(picked, picked_bins, strict=True), start=1):
        pilot_records.append(
            {
                "sample_id": f"pilot_{i:04d}",
                "task": "pilot_math",
                "in_sweep64": False,
                "length_bin": lb,
                "question": rec["question"],
                "ground_truth_num": rec["ground_truth_num"],
                "reference_solution": rec["reference_solution"],
                "question_token_len": rec["question_token_len"],
                "orig_id": rec["orig_id"],
            }
        )

    print(
        f"[Pilot vi_gsm8k] raw={len(ds)} disjoint={len(disjoint_pool)} "
        f"removed={dict(dedup_reasons)} -> pilot=50 "
        f"bins={dict(Counter(r['length_bin'] for r in pilot_records))}"
    )
    return pilot_records


def main() -> None:
    parser = argparse.ArgumentParser(description="Build and freeze TV4 Vietnamese datasets.")
    parser.add_argument("--output-dir", type=Path, default=FROZEN_DIR)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    print(f"Loading tokenizer: {TOKENIZER_ID}")
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_ID)

    xlsum_full, xlsum_sweep = build_xlsum(tokenizer, seed=args.seed)
    mgsm_full, mgsm_sweep = build_global_mgsm(tokenizer, seed=args.seed)
    pilot = build_pilot_vigsm8k(tokenizer, mgsm_records=mgsm_full, seed=args.seed)

    write_jsonl(args.output_dir / "xlsum_vi_300.jsonl", xlsum_full)
    write_jsonl(args.output_dir / "xlsum_vi_sweep64.jsonl", xlsum_sweep)
    write_jsonl(args.output_dir / "global_mgsm_vi_250.jsonl", mgsm_full)
    write_jsonl(args.output_dir / "global_mgsm_vi_sweep64.jsonl", mgsm_sweep)
    write_jsonl(args.output_dir / "pilot_vigsm8k_50.jsonl", pilot)
    print(f"Successfully froze all 5 datasets into {args.output_dir}")


if __name__ == "__main__":
    main()
