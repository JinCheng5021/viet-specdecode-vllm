"""Unit and integration tests for eval_nlp.math_eval (TV4 Phần 3B)."""

from __future__ import annotations

import csv
import gzip
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval_nlp.math_eval import (
    MATH_SUMMARY_COLUMNS,
    evaluate_math_run,
    extract_final_answer,
    extract_final_answer_with_method,
    has_cjk,
    has_rep_loop,
    is_truncated,
    normalize_number,
    numbers_equal,
    parse_config_id,
    strip_thinking,
)
from eval_nlp.math_eval.math_eval import main as math_eval_main


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("42", "42"),
        ("0", "0"),
        ("-0", "0"),
        ("-42", "-42"),
        ("−7.25", "-7.25"),
        ("–12,5", "-12.5"),
        ("3.5", "3.5"),
        ("3.50", "3.5"),
        ("12,5", "12.5"),
        ("0.125", "0.125"),
        ("0,125", "0.125"),
        ("1.200.000", "1200000"),
        ("1,200,000", "1200000"),
        ("1.250,5", "1250.5"),
        ("1,250.5", "1250.5"),
        ("1.200", "1200"),
        ("70.000", "70000"),
        ("70,000", "70000"),
        ("1 200 000", "1200000"),
        ("25 000,50", "25000.5"),
        ("42.0", "42"),
        ("42.", "42"),
        ("+18", "18"),
    ],
)
def test_normalize_number_vietnamese_and_international(raw: str, expected: str):
    assert normalize_number(raw) == expected


@pytest.mark.parametrize("bad", ["", "không có số", "abc", "--5", "1.2.3"])
def test_normalize_number_invalid_returns_none(bad: str):
    assert normalize_number(bad) is None


def test_strip_thinking_closed_and_unclosed():
    closed = "<think>Nháp: 999 là sai.\nThử lại: 42</think>\nĐáp án cuối cùng: 42"
    assert strip_thinking(closed) == "Đáp án cuối cùng: 42"

    unclosed = "<think>Đang suy luận 123 + 456 = 579 nhưng bị cắt..."
    assert strip_thinking(unclosed) == ""


@pytest.mark.parametrize(
    ("output_text", "expected"),
    [
        # Primary Vietnamese prefix (with markdown, units, punctuation)
        ("Bước 1: 10 + 5 = 15.\nĐáp án cuối cùng: 15", "15"),
        ("Lời giải chi tiết.\n**Đáp án cuối cùng:** 1.250,5 đồng.", "1250.5"),
        ("Tính ra âm 7,5.\nĐáp án cuối cùng: −7,5 km", "-7.5"),
        ("Đáp án cuối cùng: $70.000$ VND", "70000"),
        ("Đáp án cuối cùng: \\boxed{1,250.5}", "1250.5"),
        # Strip <think> so draft numbers inside thinking are ignored
        (
            "<think>Đáp án cuối cùng: 999 (sai, thử lại)</think>\nBước 1: 6 * 7 = 42.\nĐáp án cuối cùng: 42",
            "42",
        ),
        # Unclosed <think> (truncated mid-thought) should NOT extract draft numbers
        ("<think>Ta có 10 + 20 = 30. Đáp án cuối cùng: 30", None),
        # Fallbacks: ####, \boxed{...}, last number
        ("Tính 20 + 22 = 42.\n#### 42", "42"),
        ("Vậy kết quả là \\boxed{-12.5}.", "-12.5"),
        ("Tổng số tiền phải trả là 1.200.000 đồng.", "1200000"),
        ("Tỷ lệ tăng trưởng là 3.5 phần trăm.", "3.5"),
        # Multiple occurrences: take the last explicit answer
        ("Đáp án cuối cùng: 10\nKiểm tra lại thấy nhầm.\nĐáp án cuối cùng: 20", "20"),
        # No numeric content at all
        ("Xin lỗi, tôi không thể giải bài toán này.", None),
    ],
)
def test_extract_final_answer_priority_and_edge_cases(output_text: str, expected: str | None):
    assert extract_final_answer(output_text) == expected


def test_numbers_equal_uses_decimal_equivalence():
    assert numbers_equal("42", "42") is True
    assert numbers_equal("42.0", "42") is True
    assert numbers_equal("3.50", "3.5") is True
    assert numbers_equal("-7.25", "-7.25") is True
    assert numbers_equal("1200000", "1200000") is True
    assert numbers_equal("3.5", "35") is False
    assert numbers_equal(None, "42") is False


def test_error_detectors_cjk_rep_loop_truncation():
    # CJK detection (including inside <think>)
    assert has_cjk("Lời giải bình thường bằng tiếng Việt 100%.") is False
    assert has_cjk("Bước 1: 计算 tổng số táo là 5.") is True
    assert has_cjk("<think>我们需要计算</think>\nĐáp án cuối cùng: 5") is True

    # Repetition loop: consecutive 8-gram repeated >= 3 times
    phrase_8 = "ta có số quả táo của bạn an"
    assert has_rep_loop(f"{phrase_8} {phrase_8}") is False  # only 2x
    assert has_rep_loop(f"Mở đầu. {phrase_8} {phrase_8} {phrase_8} kết thúc.") is True  # 3x
    assert has_rep_loop(f"{phrase_8} {phrase_8} {phrase_8} {phrase_8}") is True  # 4x

    # Longer sentence (>= 8 words) repeated 3x consecutively should also trigger
    sentence = "Vậy tổng số tiền An phải trả là hai mươi nghìn đồng."
    assert has_rep_loop(f"{sentence} {sentence} {sentence}") is True

    # Non-consecutive 8-gram repeated 3 times across different paragraphs is NOT a consecutive loop
    assert (
        has_rep_loop(
            f"{phrase_8} khác một chút. {phrase_8} thêm phần mới. {phrase_8}"
        )
        is False
    )

    # Truncation check
    assert is_truncated({"finish_reason": "length"}) is True
    assert is_truncated({"finish_reason": "stop"}) is False
    assert is_truncated({"finish_reason": None}) is False


def _write_jsonl_gz(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def test_evaluate_math_run_and_cli_schema(tmp_path: Path):
    config_id = "bf16__dspark__k6__b1__ctxstd__cg__t0__math"
    frozen_path = tmp_path / "global_mgsm_vi_250.jsonl"
    raw_path = tmp_path / f"{config_id}.jsonl.gz"

    _write_jsonl(
        frozen_path,
        [
            {"sample_id": "mgsm_0001", "task": "math", "ground_truth_num": "1200000"},
            {"sample_id": "mgsm_0002", "task": "math", "ground_truth_num": "3.5"},
            {"sample_id": "mgsm_0003", "task": "math", "ground_truth_num": "-12.5"},
            {"sample_id": "mgsm_0004", "task": "math", "ground_truth_num": "42"},
        ],
    )

    loop_8 = "bước tiếp theo ta cộng thêm năm đơn vị"
    _write_jsonl_gz(
        raw_path,
        [
            {
                "req_uid": "mgsm_0001__r0",
                "sample_id": "mgsm_0001",
                "repeat_idx": 0,
                "config_id": config_id,
                "output_text": "Ta tính được tổng là 1.200.000.\nĐáp án cuối cùng: 1.200.000",
                "finish_reason": "stop",
                "completion_tokens": 100,
                "http_status": 200,
            },
            # Duplicate repeat_idx=1 must be ignored by math_eval
            {
                "req_uid": "mgsm_0001__r1",
                "sample_id": "mgsm_0001",
                "repeat_idx": 1,
                "config_id": config_id,
                "output_text": "Đáp án cuối cùng: 0",
                "finish_reason": "stop",
                "completion_tokens": 999,
                "http_status": 200,
            },
            {
                "req_uid": "mgsm_0002__r0",
                "sample_id": "mgsm_0002",
                "repeat_idx": 0,
                "config_id": config_id,
                "output_text": "Kết quả 最终 là 3,5.\nĐáp án cuối cùng: 3,5",
                "finish_reason": "stop",
                "completion_tokens": 120,
                "http_status": 200,
            },
            {
                "req_uid": "mgsm_0003__r0",
                "sample_id": "mgsm_0003",
                "repeat_idx": 0,
                "config_id": config_id,
                "output_text": f"{loop_8} {loop_8} {loop_8}",
                "finish_reason": "length",
                "completion_tokens": 1024,
                "http_status": 200,
            },
            {
                "req_uid": "mgsm_0004__r0",
                "sample_id": "mgsm_0004",
                "repeat_idx": 0,
                "config_id": config_id,
                "output_text": "Đáp án cuối cùng: 41",
                "finish_reason": "stop",
                "completion_tokens": 80,
                "http_status": 200,
            },
        ],
    )

    per_sample, summary = evaluate_math_run(raw_path, frozen_path)
    assert len(per_sample) == 4
    assert summary["config_id"] == config_id
    assert summary["target_quant"] == "bf16"
    assert summary["drafter"] == "dspark"
    assert summary["n_samples"] == 4
    assert summary["pass_at_1_pct"] == pytest.approx(50.0)
    assert summary["cjk_leakage_pct"] == pytest.approx(25.0)
    assert summary["repetition_loop_pct"] == pytest.approx(25.0)
    assert summary["truncation_pct"] == pytest.approx(25.0)
    assert summary["mean_completion_tokens"] == pytest.approx((100 + 120 + 1024 + 80) / 4)

    # Verify CLI writes exact SCHEMA_CONTRACT.md Section 7.3 files with LF endings
    out_per_sample = tmp_path / "eval" / "math_eval_per_sample.jsonl"
    out_summary = tmp_path / "eval" / "math_eval_summary.csv"
    rc = math_eval_main(
        [
            "--raw",
            str(raw_path),
            "--dataset",
            str(frozen_path),
            "--per-sample-out",
            str(out_per_sample),
            "--summary-out",
            str(out_summary),
        ]
    )
    assert rc == 0

    # Check LF line endings
    assert b"\r\n" not in out_per_sample.read_bytes()
    assert b"\r\n" not in out_summary.read_bytes()

    # Check per-sample JSONL keys
    expected_keys = {
        "config_id",
        "sample_id",
        "pred_num",
        "ground_truth_num",
        "is_correct",
        "has_cjk",
        "has_rep_loop",
        "is_truncated",
    }
    loaded_rows = [
        json.loads(line) for line in out_per_sample.read_text(encoding="utf-8").splitlines()
    ]
    assert len(loaded_rows) == 4
    for row in loaded_rows:
        assert set(row.keys()) == expected_keys

    # Check summary CSV exact 9 columns
    with out_summary.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == list(MATH_SUMMARY_COLUMNS)
        csv_rows = list(reader)
    assert len(csv_rows) == 1
    assert csv_rows[0]["config_id"] == config_id
    assert float(csv_rows[0]["pass_at_1_pct"]) == pytest.approx(50.0)


def test_parse_config_id_validation():
    parsed = parse_config_id("w4a16__dspark__adapt__b1__ctxstd__cg__t0__math")
    assert parsed["target_quant"] == "w4a16"
    assert parsed["drafter"] == "dspark"
    assert parsed["task"] == "math"

    with pytest.raises(ValueError, match="expected 8"):
        parse_config_id("invalid__config")


@pytest.mark.parametrize(
    ("output_text", "expected"),
    [
        ("Đáp án cuối cùng: 5 + 3 = 8", "8"),
        ("Đáp án cuối cùng: x = 42", "42"),
        ("Đáp án cuối cùng: 100 / 4 = 25 đồng", "25"),
        ("Đáp án cuối cùng: 5 + 3 = không rõ", "5"),
    ],
)
def test_extract_final_answer_equation_in_answer_line(output_text: str, expected: str):
    assert extract_final_answer(output_text) == expected


@pytest.mark.parametrize(
    ("output_text", "expected_val", "expected_method"),
    [
        ("Đáp án cuối cùng: 42", "42", "primary_prefix"),
        ("Final Answer: 70000", "70000", "primary_prefix"),
        ("**Final Answer:** 1,250.5", "1250.5", "primary_prefix"),
        ("Final Answer: 200,000 - 130,000 = 70,000", "70000", "primary_prefix"),
        ("Suy ra\n#### 15", "15", "hash_prefix"),
        ("Vậy kết quả là \\boxed{7.5}.", "7.5", "boxed"),
        ("Kết quả: 120", "120", "secondary_prefix"),
        ("Answer: 42", "42", "secondary_prefix"),
        ("Tổng cộng có 9 quả cam.", "9", "last_number"),
        ("Không có con số nào.", None, "none"),
        ("<think>Chỉ có nháp 99 chưa đóng", None, "none"),
    ],
)
def test_extract_final_answer_with_method_all_tiers(
    output_text: str,
    expected_val: str | None,
    expected_method: str,
):
    val, method = extract_final_answer_with_method(output_text)
    assert val == expected_val
    assert method == expected_method

