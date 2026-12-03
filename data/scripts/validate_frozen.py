"""Validate all frozen datasets in data/frozen/ and prompt templates in configs/prompts/.

Checks every invariant required by docs/SCHEMA_CONTRACT.md (Sections 0, 3, and 8):
- UTF-8 encoding, LF line endings (no CRLF), and Unicode NFC normalization
- Exact row counts, required schema keys, and field types
- Exact subset & record identity for sweep64 files
- Zero text/semantic overlap between pilot_vigsm8k_50.jsonl and global_mgsm_vi_250.jsonl
- Clean Vietnamese text (no segmentation underscore artifacts, no chat-template markers)
- Valid prompt YAML files under configs/prompts/
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
FROZEN_DIR = REPO_ROOT / "data" / "frozen"
PROMPTS_DIR = REPO_ROOT / "configs" / "prompts"

XLSUM_KEYS = {
    "sample_id",
    "task",
    "in_sweep64",
    "length_bin",
    "title",
    "source_text",
    "reference_summary",
    "source_char_len",
    "source_token_len",
    "orig_id",
}

MATH_KEYS = {
    "sample_id",
    "task",
    "in_sweep64",
    "length_bin",
    "question",
    "ground_truth_num",
    "reference_solution",
    "question_token_len",
    "orig_id",
}

VALID_LENGTH_BINS = {"short", "medium", "long"}
NUMERIC_STR_RE = re.compile(r"^-?\d+(\.\d+)?$")
CHAT_TEMPLATE_MARKERS = ("<|im_start|>", "<|im_end|>", "<think>", "</think>")
# Detect Vietnamese word-segmentation underscore artifacts (e.g. "Việt_Nam", "kinh_tế")
# while ignoring URLs and snake_case ASCII technical identifiers if any.
VN_UNDERSCORE_ARTIFACT_RE = re.compile(
    r"(?<!https://)(?<!http://)(?<![/\w])"
    r"[A-Za-zÀ-ỹ]+_[A-Za-zÀ-ỹ]+"
)
URL_RE = re.compile(r"(?:https?://\S+|\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b)")
NUMBER_EXTRACT_RE = re.compile(r"\d+(?:[.,]\d+)?")


def is_nfc(text: str) -> bool:
    return text == unicodedata.normalize("NFC", text)


def check_text_file_encoding(path: Path) -> bytes:
    if not path.exists():
        raise AssertionError(f"Missing required file: {path}")
    raw = path.read_bytes()
    if b"\r\n" in raw:
        raise AssertionError(f"CRLF line endings found in {path} (must be LF)")
    text = raw.decode("utf-8")
    if not is_nfc(text):
        raise AssertionError(f"File content is not Unicode NFC normalized: {path}")
    return raw


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    raw = check_text_file_encoding(path)
    lines = raw.decode("utf-8").splitlines()
    records: list[dict[str, Any]] = []
    for idx, line in enumerate(lines, start=1):
        if not line.strip():
            raise AssertionError(f"Empty line at {path}:{idx}")
        rec = json.loads(line)
        if not isinstance(rec, dict):
            raise TypeError(f"Line {idx} in {path} is not a JSON object")
        records.append(rec)
    return records


def normalize_for_dedup(text: str) -> str:
    text = unicodedata.normalize("NFC", text).lower()
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    text = re.sub(r"\s+", " ", text).strip()
    return text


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
        # Normalize thousands separators lightly for signature comparison
        if re.fullmatch(r"\d{1,3}(?:[.,]\d{3})+", num):
            cleaned.append(re.sub(r"[.,]", "", num))
        else:
            cleaned.append(num.replace(",", "."))
    return tuple(cleaned)


def assert_clean_strings(rec: dict[str, Any], path: Path, idx: int, check_underscores: bool) -> None:
    for key, val in rec.items():
        if isinstance(val, str):
            if not is_nfc(val):
                raise AssertionError(f"Non-NFC string in {path}:{idx} field '{key}'")
            for marker in CHAT_TEMPLATE_MARKERS:
                if marker in val:
                    raise AssertionError(
                        f"Chat template marker '{marker}' leaked in {path}:{idx} field '{key}'"
                    )
            if check_underscores and key in {"title", "source_text", "reference_summary"}:
                stripped = URL_RE.sub(" ", val)
                match = VN_UNDERSCORE_ARTIFACT_RE.search(stripped)
                if match:
                    raise AssertionError(
                        f"Underscore artifact '{match.group(0)}' in {path}:{idx} field '{key}'"
                    )


def validate_xlsum(records: list[dict[str, Any]], path: Path, expected_count: int) -> None:
    if len(records) != expected_count:
        raise AssertionError(f"{path}: expected {expected_count} rows, got {len(records)}")
    seen_ids: set[str] = set()
    for idx, rec in enumerate(records, start=1):
        if set(rec.keys()) != XLSUM_KEYS:
            raise AssertionError(
                f"{path}:{idx} schema mismatch: diff={set(rec.keys()) ^ XLSUM_KEYS}"
            )
        sid = rec["sample_id"]
        if not isinstance(sid, str) or not re.fullmatch(r"xlsum_\d{4}", sid):
            raise AssertionError(f"{path}:{idx} invalid sample_id: {sid!r}")
        if sid in seen_ids:
            raise AssertionError(f"{path}:{idx} duplicate sample_id: {sid}")
        seen_ids.add(sid)

        if rec["task"] != "sum":
            raise AssertionError(f"{path}:{idx} invalid task: {rec['task']!r}")
        if not isinstance(rec["in_sweep64"], bool):
            raise TypeError(f"{path}:{idx} in_sweep64 must be bool")
        if rec["length_bin"] not in VALID_LENGTH_BINS:
            raise AssertionError(f"{path}:{idx} invalid length_bin: {rec['length_bin']!r}")
        for field in ("title", "source_text", "reference_summary", "orig_id"):
            if not isinstance(rec[field], str) or not rec[field].strip():
                raise AssertionError(f"{path}:{idx} empty/invalid field '{field}'")
        if rec["source_char_len"] != len(rec["source_text"]):
            raise AssertionError(
                f"{path}:{idx} source_char_len={rec['source_char_len']} "
                f"!= len(source_text)={len(rec['source_text'])}"
            )
        if not isinstance(rec["source_token_len"], int) or rec["source_token_len"] <= 0:
            raise AssertionError(f"{path}:{idx} invalid source_token_len")

        assert_clean_strings(rec, path, idx, check_underscores=True)


def validate_math(
    records: list[dict[str, Any]],
    path: Path,
    expected_count: int,
    expected_task: str,
    id_prefix: str,
) -> None:
    if len(records) != expected_count:
        raise AssertionError(f"{path}: expected {expected_count} rows, got {len(records)}")
    seen_ids: set[str] = set()
    for idx, rec in enumerate(records, start=1):
        if set(rec.keys()) != MATH_KEYS:
            raise AssertionError(
                f"{path}:{idx} schema mismatch: diff={set(rec.keys()) ^ MATH_KEYS}"
            )
        sid = rec["sample_id"]
        if not isinstance(sid, str) or not re.fullmatch(rf"{id_prefix}_\d{{4}}", sid):
            raise AssertionError(f"{path}:{idx} invalid sample_id: {sid!r}")
        if sid in seen_ids:
            raise AssertionError(f"{path}:{idx} duplicate sample_id: {sid}")
        seen_ids.add(sid)

        if rec["task"] != expected_task:
            raise AssertionError(f"{path}:{idx} invalid task: {rec['task']!r}")
        if not isinstance(rec["in_sweep64"], bool):
            raise TypeError(f"{path}:{idx} in_sweep64 must be bool")
        if rec["length_bin"] not in VALID_LENGTH_BINS:
            raise AssertionError(f"{path}:{idx} invalid length_bin: {rec['length_bin']!r}")
        if not isinstance(rec["question"], str) or not rec["question"].strip():
            raise AssertionError(f"{path}:{idx} empty/invalid question")
        if not isinstance(rec["ground_truth_num"], str) or not NUMERIC_STR_RE.fullmatch(
            rec["ground_truth_num"]
        ):
            raise AssertionError(
                f"{path}:{idx} invalid ground_truth_num: {rec['ground_truth_num']!r}"
            )
        if rec["reference_solution"] is not None and not isinstance(rec["reference_solution"], str):
            raise AssertionError(f"{path}:{idx} reference_solution must be str or null")
        if not isinstance(rec["question_token_len"], int) or rec["question_token_len"] <= 0:
            raise AssertionError(f"{path}:{idx} invalid question_token_len")
        if not isinstance(rec["orig_id"], str) or not rec["orig_id"].strip():
            raise AssertionError(f"{path}:{idx} empty/invalid orig_id")

        assert_clean_strings(rec, path, idx, check_underscores=False)


def validate_sweep_subset(
    full_records: list[dict[str, Any]],
    sweep_records: list[dict[str, Any]],
    name: str,
) -> None:
    flagged = [r for r in full_records if r["in_sweep64"]]
    if len(flagged) != 64:
        raise AssertionError(f"{name}: expected 64 in_sweep64=true rows in full, got {len(flagged)}")
    if not all(r["in_sweep64"] for r in sweep_records):
        raise AssertionError(f"{name}: sweep64 file contains row with in_sweep64=false")

    full_ids = {r["sample_id"] for r in full_records}
    sweep_ids = {r["sample_id"] for r in sweep_records}
    if not sweep_ids.issubset(full_ids):
        raise AssertionError(f"{name}: sweep64 sample_id is not a subset of full sample_id")
    if sweep_records != flagged:
        raise AssertionError(f"{name}: sweep64 records do not match in_sweep64=true rows in full")


def validate_zero_pilot_overlap(
    mgsm_records: list[dict[str, Any]],
    pilot_records: list[dict[str, Any]],
) -> dict[str, float]:
    mgsm_norm = {normalize_for_dedup(r["question"]) for r in mgsm_records}
    mgsm_meta = [
        (
            r["sample_id"],
            r["ground_truth_num"],
            char_ngrams(r["question"], 4),
            word_set(r["question"]),
            extract_number_signature(r["question"]),
        )
        for r in mgsm_records
    ]

    max_char_jaccard = 0.0
    max_word_jaccard = 0.0

    for p in pilot_records:
        p_norm = normalize_for_dedup(p["question"])
        if p_norm in mgsm_norm:
            raise AssertionError(f"Exact overlap with global-mgsm for {p['sample_id']}")
        p_cng = char_ngrams(p["question"], 4)
        p_words = word_set(p["question"])
        p_nums = extract_number_signature(p["question"])
        p_ans = p["ground_truth_num"]

        for m_id, m_ans, m_cng, m_words, m_nums in mgsm_meta:
            cj = jaccard(p_cng, m_cng)
            wj = jaccard(p_words, m_words)
            max_char_jaccard = max(max_char_jaccard, cj)
            max_word_jaccard = max(max_word_jaccard, wj)

            if cj >= 0.45 or wj >= 0.50:
                raise AssertionError(
                    f"High text similarity between {p['sample_id']} and {m_id} "
                    f"(char_jaccard={cj:.3f}, word_jaccard={wj:.3f})"
                )
            if p_ans == m_ans and len(p_nums) >= 2 and p_nums == m_nums and (cj >= 0.20 or wj >= 0.25):
                raise AssertionError(
                    f"Probable translated duplicate between {p['sample_id']} and {m_id} "
                    f"(same nums={p_nums}, ans={p_ans}, cj={cj:.3f}, wj={wj:.3f})"
                )

    return {
        "max_char_4gram_jaccard": max_char_jaccard,
        "max_word_jaccard": max_word_jaccard,
    }


def validate_prompts(prompts_dir: Path) -> list[str]:
    expected_files = [
        "summarization.yaml",
        "longctx_summarization.yaml",
        "math_cot.yaml",
        "math_thinking.yaml",
    ]
    required_keys = {
        "name",
        "task",
        "enable_thinking",
        "chat_template_kwargs",
        "recommended_max_tokens",
        "required_fields",
        "system",
        "user_template",
    }
    validated: list[str] = []
    for fname in expected_files:
        path = prompts_dir / fname
        raw = check_text_file_encoding(path)
        data = yaml.safe_load(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise TypeError(f"Prompt file {path} must parse to a dict")
        missing = required_keys - set(data.keys())
        if missing:
            raise AssertionError(f"Prompt file {path} missing keys: {sorted(missing)}")
        if data["chat_template_kwargs"].get("enable_thinking") != data["enable_thinking"]:
            raise AssertionError(f"enable_thinking mismatch in {path}")
        for field in data["required_fields"]:
            placeholder = "{" + field + "}"
            if placeholder not in data["user_template"]:
                raise AssertionError(f"Missing placeholder {placeholder} in {path}")
        validated.append(fname)
    return validated


def run_all_validations(frozen_dir: Path = FROZEN_DIR, prompts_dir: Path = PROMPTS_DIR) -> dict[str, Any]:
    xlsum_full = load_jsonl(frozen_dir / "xlsum_vi_300.jsonl")
    xlsum_sweep = load_jsonl(frozen_dir / "xlsum_vi_sweep64.jsonl")
    mgsm_full = load_jsonl(frozen_dir / "global_mgsm_vi_250.jsonl")
    mgsm_sweep = load_jsonl(frozen_dir / "global_mgsm_vi_sweep64.jsonl")
    pilot = load_jsonl(frozen_dir / "pilot_vigsm8k_50.jsonl")

    validate_xlsum(xlsum_full, frozen_dir / "xlsum_vi_300.jsonl", expected_count=300)
    validate_xlsum(xlsum_sweep, frozen_dir / "xlsum_vi_sweep64.jsonl", expected_count=64)
    validate_sweep_subset(xlsum_full, xlsum_sweep, "xlsum_vi")

    validate_math(
        mgsm_full,
        frozen_dir / "global_mgsm_vi_250.jsonl",
        expected_count=250,
        expected_task="math",
        id_prefix="mgsm",
    )
    validate_math(
        mgsm_sweep,
        frozen_dir / "global_mgsm_vi_sweep64.jsonl",
        expected_count=64,
        expected_task="math",
        id_prefix="mgsm",
    )
    validate_sweep_subset(mgsm_full, mgsm_sweep, "global_mgsm_vi")

    validate_math(
        pilot,
        frozen_dir / "pilot_vigsm8k_50.jsonl",
        expected_count=50,
        expected_task="pilot_math",
        id_prefix="pilot",
    )
    if any(r["in_sweep64"] for r in pilot):
        raise AssertionError("pilot_vigsm8k_50.jsonl must have in_sweep64=false for all rows")

    overlap_stats = validate_zero_pilot_overlap(mgsm_full, pilot)
    prompt_files = validate_prompts(prompts_dir)

    return {
        "counts": {
            "xlsum_vi_300": len(xlsum_full),
            "xlsum_vi_sweep64": len(xlsum_sweep),
            "global_mgsm_vi_250": len(mgsm_full),
            "global_mgsm_vi_sweep64": len(mgsm_sweep),
            "pilot_vigsm8k_50": len(pilot),
        },
        "overlap_stats": overlap_stats,
        "prompts_validated": prompt_files,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate frozen datasets and prompts.")
    parser.add_argument("--frozen-dir", type=Path, default=FROZEN_DIR)
    parser.add_argument("--prompts-dir", type=Path, default=PROMPTS_DIR)
    args = parser.parse_args()

    summary = run_all_validations(args.frozen_dir, args.prompts_dir)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("ALL VALIDATION CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
