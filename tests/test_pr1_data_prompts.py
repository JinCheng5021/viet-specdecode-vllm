"""Test suite for PR 1: frozen Vietnamese datasets and standardized prompt templates."""

from __future__ import annotations

import importlib.util
import json
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
FROZEN_DIR = REPO_ROOT / "data" / "frozen"
PROMPTS_DIR = REPO_ROOT / "configs" / "prompts"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


validate_frozen = _load_module("validate_frozen", REPO_ROOT / "data" / "scripts" / "validate_frozen.py")
build_datasets = _load_module("build_datasets", REPO_ROOT / "data" / "scripts" / "build_datasets.py")


def test_all_frozen_invariants_and_prompts():
    summary = validate_frozen.run_all_validations(FROZEN_DIR, PROMPTS_DIR)
    assert summary["counts"] == {
        "xlsum_vi_300": 300,
        "xlsum_vi_sweep64": 64,
        "global_mgsm_vi_250": 250,
        "global_mgsm_vi_sweep64": 64,
        "pilot_vigsm8k_50": 50,
    }
    assert summary["overlap_stats"]["max_char_4gram_jaccard"] < 0.45
    assert summary["overlap_stats"]["max_word_jaccard"] < 0.50


def test_sweep64_stratified_balance():
    for fname in ("xlsum_vi_sweep64.jsonl", "global_mgsm_vi_sweep64.jsonl"):
        rows = validate_frozen.load_jsonl(FROZEN_DIR / fname)
        bins = Counter(r["length_bin"] for r in rows)
        assert set(bins.keys()) == {"short", "medium", "long"}
        for count in bins.values():
            assert 18 <= count <= 25, f"Unbalanced bins in {fname}: {bins}"


def test_prompts_format_with_frozen_samples():
    xlsum_sample = json.loads(
        (FROZEN_DIR / "xlsum_vi_300.jsonl").read_text(encoding="utf-8").splitlines()[0]
    )
    mgsm_sample = json.loads(
        (FROZEN_DIR / "global_mgsm_vi_250.jsonl").read_text(encoding="utf-8").splitlines()[0]
    )
    pilot_sample = json.loads(
        (FROZEN_DIR / "pilot_vigsm8k_50.jsonl").read_text(encoding="utf-8").splitlines()[0]
    )

    sum_cfg = yaml.safe_load((PROMPTS_DIR / "summarization.yaml").read_text(encoding="utf-8"))
    rendered_sum = sum_cfg["user_template"].format(
        title=xlsum_sample["title"], source_text=xlsum_sample["source_text"]
    )
    assert xlsum_sample["title"] in rendered_sum
    assert xlsum_sample["source_text"] in rendered_sum
    assert sum_cfg["enable_thinking"] is False

    longctx_cfg = yaml.safe_load(
        (PROMPTS_DIR / "longctx_summarization.yaml").read_text(encoding="utf-8")
    )
    rendered_long = longctx_cfg["user_template"].format(source_text=xlsum_sample["source_text"])
    assert xlsum_sample["source_text"] in rendered_long
    assert longctx_cfg["enable_thinking"] is False

    cot_cfg = yaml.safe_load((PROMPTS_DIR / "math_cot.yaml").read_text(encoding="utf-8"))
    rendered_cot = cot_cfg["user_template"].format(question=mgsm_sample["question"])
    assert mgsm_sample["question"] in rendered_cot
    assert cot_cfg["answer_prefix"] in rendered_cot
    assert cot_cfg["enable_thinking"] is False

    think_cfg = yaml.safe_load((PROMPTS_DIR / "math_thinking.yaml").read_text(encoding="utf-8"))
    rendered_think = think_cfg["user_template"].format(question=pilot_sample["question"])
    assert pilot_sample["question"] in rendered_think
    assert think_cfg["answer_prefix"] in rendered_think
    assert think_cfg["enable_thinking"] is True


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("18", "18"),
        ("2,125", "2125"),
        ("1,450,000", "1450000"),
        ("3.50", "3.5"),
        ("12,5", "12.5"),
        ("-42", "-42"),
        ("−7.25", "-7.25"),
        ("0.00", "0"),
    ],
)
def test_normalize_numeric_answer(raw: str, expected: str):
    assert build_datasets.normalize_numeric_answer(raw) == expected


def test_clean_nfc_text_converts_nfd():
    nfd = unicodedata.normalize("NFD", "Tiếng Việt có dấu thanh chuẩn NFC")
    cleaned = build_datasets.clean_nfc_text(f"  {nfd}\r\n\r\n\r\n  dòng 2  ")
    assert cleaned == unicodedata.normalize("NFC", cleaned)
    assert "\r" not in cleaned
    assert "\n\n\n" not in cleaned


def test_underscore_artifact_detection():
    assert build_datasets.has_underscore_artifact("Chính_phủ Việt_Nam công bố") is True
    assert build_datasets.has_underscore_artifact("Xem tại https://bbc.com/vi_vn/test_1") is False
    assert build_datasets.has_underscore_artifact("Liên hệ pbcxbtt_sotttt@gov.vn") is False
    assert build_datasets.has_underscore_artifact("Bài báo tiếng Việt sạch bình thường.") is False
