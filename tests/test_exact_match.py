"""Unit and integration tests for eval_nlp.exact_match (TV4 Phần 3A)."""

from __future__ import annotations

import csv
import gzip
import json
import os
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval_nlp.exact_match import (
    EXACT_MATCH_COLUMNS,
    compare_token_sequences,
    evaluate_exact_match_pair,
    evaluate_exact_match_pair_detailed,
)
from eval_nlp.exact_match.exact_match import main as exact_match_main


class _FakeTokenizer:
    """Fast deterministic mock tokenizer exposing `.encode(text, add_special_tokens=False)`."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, bool]] = []
        self._vocab: dict[str, int] = {}

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        self.calls.append((text, add_special_tokens))
        ids: list[int] = []
        for tok in text.split():
            if tok not in self._vocab:
                self._vocab[tok] = len(self._vocab) + 1
            ids.append(self._vocab[tok])
        return ids


def _write_jsonl_gz(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def test_compare_token_sequences_exact_mid_divergence_and_length_mismatch():
    # Exact match
    res_exact = compare_token_sequences([10, 20, 30], [10, 20, 30])
    assert res_exact.is_exact is True
    assert res_exact.first_div_pos is None
    assert res_exact.matched_tokens == 3
    assert res_exact.max_tokens == 3

    # Single mid-sequence token divergence (index 2)
    res_mid = compare_token_sequences([10, 20, 99, 40, 50], [10, 20, 30, 40, 50])
    assert res_mid.is_exact is False
    assert res_mid.first_div_pos == 2
    assert res_mid.matched_tokens == 4
    assert res_mid.max_tokens == 5

    # Length mismatch where prefix matches -> divergence at index min(len)
    res_len = compare_token_sequences([10, 20, 30], [10, 20, 30, 40, 50])
    assert res_len.is_exact is False
    assert res_len.first_div_pos == 3
    assert res_len.matched_tokens == 3
    assert res_len.max_tokens == 5

    # Divergence at index 0
    res_first = compare_token_sequences([99, 20], [10, 20])
    assert res_first.is_exact is False
    assert res_first.first_div_pos == 0
    assert res_first.matched_tokens == 1
    assert res_first.max_tokens == 2

    # Empty vs empty and empty vs non-empty
    res_empty = compare_token_sequences([], [])
    assert res_empty.is_exact is True
    assert res_empty.first_div_pos is None

    res_empty_diff = compare_token_sequences([], [10, 20])
    assert res_empty_diff.is_exact is False
    assert res_empty_diff.first_div_pos == 0
    assert res_empty_diff.matched_tokens == 0
    assert res_empty_diff.max_tokens == 2


def test_vllm_api_branch_100pct_exact_match_and_empty_div_positions(tmp_path: Path):
    spec_cid = "bf16__dspark__k6__b1__ctxstd__cg__t0__sum"
    ref_cid = "bf16__base__k0__b1__ctxstd__cg__t0__sum"
    spec_path = tmp_path / f"{spec_cid}.jsonl.gz"
    ref_path = tmp_path / f"{ref_cid}.jsonl.gz"

    rows_base = [
        {
            "req_uid": "xlsum_0001__r0",
            "sample_id": "xlsum_0001",
            "repeat_idx": 0,
            "in_sweep64": True,
            "config_id": ref_cid,
            "output_text": "Tóm tắt bài báo thứ nhất.",
            "output_token_ids": [101, 202, 303, 404],
        },
        {
            "req_uid": "xlsum_0002__r0",
            "sample_id": "xlsum_0002",
            "repeat_idx": 0,
            "in_sweep64": False,
            "config_id": ref_cid,
            "output_text": "Tóm tắt bài báo thứ hai.",
            "output_token_ids": [505, 606, 707],
        },
    ]
    rows_spec = [{**r, "config_id": spec_cid} for r in rows_base]
    _write_jsonl_gz(spec_path, rows_spec)
    _write_jsonl_gz(ref_path, rows_base)

    fake_tok = _FakeTokenizer()
    summary = evaluate_exact_match_pair(spec_path, ref_path, tokenizer=fake_tok)

    # Must NOT touch tokenizer when both files have output_token_ids
    assert fake_tok.calls == []
    assert summary["spec_config_id"] == spec_cid
    assert summary["ref_config_id"] == ref_cid
    assert summary["task"] == "sum"
    assert summary["target_quant"] == "bf16"
    assert summary["drafter"] == "dspark"
    assert summary["n_samples"] == 2
    assert summary["token_id_source"] == "vllm_api"
    assert summary["seq_exact_match_pct"] == pytest.approx(100.0)
    assert summary["token_match_pct"] == pytest.approx(100.0)
    assert summary["mean_first_div_pos"] is None
    assert summary["median_first_div_pos"] is None


def test_vllm_api_branch_with_divergence_stats(tmp_path: Path):
    spec_cid = "bf16__eagle3__k5__b1__ctxstd__cg__t0__math"
    ref_cid = "bf16__base__k0__b1__ctxstd__cg__t0__math"
    spec_path = tmp_path / f"{spec_cid}.jsonl.gz"
    ref_path = tmp_path / f"{ref_cid}.jsonl.gz"

    _write_jsonl_gz(
        ref_path,
        [
            {
                "sample_id": "mgsm_0001",
                "repeat_idx": 0,
                "config_id": ref_cid,
                "output_text": "a",
                "output_token_ids": [1, 2, 3, 4],
            },
            {
                "sample_id": "mgsm_0002",
                "repeat_idx": 0,
                "config_id": ref_cid,
                "output_text": "b",
                "output_token_ids": [10, 20, 30, 40, 50],
            },
            {
                "sample_id": "mgsm_0003",
                "repeat_idx": 0,
                "config_id": ref_cid,
                "output_text": "c",
                "output_token_ids": [7, 8, 9, 10, 11],
            },
            {
                "sample_id": "mgsm_0004",
                "repeat_idx": 0,
                "config_id": ref_cid,
                "output_text": "d",
                "output_token_ids": [100, 200, 300],
            },
        ],
    )
    _write_jsonl_gz(
        spec_path,
        [
            # Exact match (4/4)
            {
                "sample_id": "mgsm_0001",
                "repeat_idx": 0,
                "config_id": spec_cid,
                "output_text": "a",
                "output_token_ids": [1, 2, 3, 4],
            },
            # 1-token divergence at index 2 (4/5)
            {
                "sample_id": "mgsm_0002",
                "repeat_idx": 0,
                "config_id": spec_cid,
                "output_text": "b",
                "output_token_ids": [10, 20, 99, 40, 50],
            },
            # Length mismatch: prefix 3 tokens match, div at index 3 (3/5)
            {
                "sample_id": "mgsm_0003",
                "repeat_idx": 0,
                "config_id": spec_cid,
                "output_text": "c",
                "output_token_ids": [7, 8, 9],
            },
            # Divergence at index 1 (1/3)
            {
                "sample_id": "mgsm_0004",
                "repeat_idx": 0,
                "config_id": spec_cid,
                "output_text": "d",
                "output_token_ids": [100, 999, 888],
            },
        ],
    )

    summary = evaluate_exact_match_pair(spec_path, ref_path)
    assert summary["token_id_source"] == "vllm_api"
    assert summary["n_samples"] == 4
    assert summary["seq_exact_match_pct"] == pytest.approx(25.0)
    # Matched tokens: 4 + 4 + 3 + 1 = 12 out of 4 + 5 + 5 + 3 = 17
    assert summary["token_match_pct"] == pytest.approx(100.0 * 12 / 17, rel=1e-4)
    # Divergent positions: [2, 3, 1] -> mean = 2.0, median = 2.0
    assert summary["mean_first_div_pos"] == pytest.approx(2.0)
    assert summary["median_first_div_pos"] == pytest.approx(2.0)


def test_retokenized_fallback_branch_uses_add_special_tokens_false(tmp_path: Path):
    spec_cid = "bf16__dflash__k7__b1__ctxstd__cg__t0__sum"
    ref_cid = "bf16__base__k0__b1__ctxstd__cg__t0__sum"
    spec_path = tmp_path / f"{spec_cid}.jsonl.gz"
    ref_path = tmp_path / f"{ref_cid}.jsonl.gz"

    _write_jsonl_gz(
        ref_path,
        [
            {
                "sample_id": "xlsum_0001",
                "repeat_idx": 0,
                "config_id": ref_cid,
                "output_text": "Hà Nội mưa lớn chiều nay",
                "output_token_ids": [1, 2, 3, 4, 5, 6],
            },
            {
                "sample_id": "xlsum_0002",
                "repeat_idx": 0,
                "config_id": ref_cid,
                "output_text": "Giá vàng tăng mạnh sáng nay",
                "output_token_ids": [7, 8, 9, 10, 11, 12],
            },
        ],
    )
    # spec has output_token_ids=None -> must trigger retokenized fallback on BOTH sides
    _write_jsonl_gz(
        spec_path,
        [
            {
                "sample_id": "xlsum_0001",
                "repeat_idx": 0,
                "config_id": spec_cid,
                "output_text": "Hà Nội mưa lớn chiều nay",
                "output_token_ids": None,
            },
            {
                "sample_id": "xlsum_0002",
                "repeat_idx": 0,
                "config_id": spec_cid,
                "output_text": "Giá vàng giảm mạnh sáng nay",
                "output_token_ids": None,
            },
        ],
    )

    fake_tok = _FakeTokenizer()
    summary = evaluate_exact_match_pair(spec_path, ref_path, tokenizer=fake_tok)
    assert summary["token_id_source"] == "retokenized"
    assert len(fake_tok.calls) == 4
    assert all(add_special is False for _, add_special in fake_tok.calls)
    assert summary["seq_exact_match_pct"] == pytest.approx(50.0)
    # Second sample diverges at word index 2 ("tăng" vs "giảm")
    assert summary["mean_first_div_pos"] == pytest.approx(2.0)
    assert summary["median_first_div_pos"] == pytest.approx(2.0)


def test_sweep64_only_filters_full_spec_and_joins_by_sample_id(tmp_path: Path):
    spec_cid = "w4a16__dspark__adapt__b1__ctxstd__cg__t0__math"
    ref_cid = "w4a16__base__k0__b1__ctxstd__cg__t0__math"
    spec_path = tmp_path / f"{spec_cid}.jsonl.gz"
    ref_path = tmp_path / f"{ref_cid}.jsonl.gz"

    # Full spec file has 4 samples (2 with in_sweep64=True, 2 False) + repeat_idx=1 noise
    _write_jsonl_gz(
        spec_path,
        [
            {
                "sample_id": "mgsm_0001",
                "repeat_idx": 0,
                "in_sweep64": True,
                "config_id": spec_cid,
                "output_text": "ok1",
                "output_token_ids": [1, 2, 3],
            },
            {
                "sample_id": "mgsm_0001",
                "repeat_idx": 1,
                "in_sweep64": True,
                "config_id": spec_cid,
                "output_text": "bad_repeat",
                "output_token_ids": [999],
            },
            {
                "sample_id": "mgsm_0002",
                "repeat_idx": 0,
                "in_sweep64": False,
                "config_id": spec_cid,
                "output_text": "not_in_sweep",
                "output_token_ids": [4, 5],
            },
            {
                "sample_id": "mgsm_0003",
                "repeat_idx": 0,
                "in_sweep64": True,
                "config_id": spec_cid,
                "output_text": "ok3",
                "output_token_ids": [10, 20, 30],
            },
            {
                "sample_id": "mgsm_0004",
                "repeat_idx": 0,
                "in_sweep64": False,
                "config_id": spec_cid,
                "output_text": "not_in_sweep2",
                "output_token_ids": [6, 7],
            },
        ],
    )
    # Sweep64 target-only ref file has ONLY the 2 in_sweep64=True samples
    _write_jsonl_gz(
        ref_path,
        [
            {
                "sample_id": "mgsm_0001",
                "repeat_idx": 0,
                "in_sweep64": True,
                "config_id": ref_cid,
                "output_text": "ok1",
                "output_token_ids": [1, 2, 3],
            },
            {
                "sample_id": "mgsm_0003",
                "repeat_idx": 0,
                "in_sweep64": True,
                "config_id": ref_cid,
                "output_text": "ok3",
                "output_token_ids": [10, 20, 30],
            },
        ],
    )

    summary = evaluate_exact_match_pair(spec_path, ref_path, sweep64_only=True)
    assert summary["target_quant"] == "w4a16"
    assert summary["drafter"] == "dspark"
    assert summary["n_samples"] == 2
    assert summary["seq_exact_match_pct"] == pytest.approx(100.0)
    assert summary["mean_first_div_pos"] is None

    # Without sweep64_only, mismatched sample_id sets must fail loudly
    with pytest.raises(ValueError, match="sample_id mismatch"):
        evaluate_exact_match_pair(spec_path, ref_path, sweep64_only=False)


def test_cli_writes_exact_11_column_csv_with_lf_and_empty_cells(tmp_path: Path):
    spec_cid = "bf16__small06b__k5__b1__ctxstd__cg__t0__sum"
    ref_cid = "bf16__base__k0__b1__ctxstd__cg__t0__sum"
    spec_path = tmp_path / f"{spec_cid}.jsonl.gz"
    ref_path = tmp_path / f"{ref_cid}.jsonl.gz"
    out_csv = tmp_path / "eval" / "exact_match_summary.csv"

    _write_jsonl_gz(
        spec_path,
        [
            {
                "sample_id": "xlsum_0001",
                "repeat_idx": 0,
                "in_sweep64": True,
                "config_id": spec_cid,
                "output_text": "Một câu tiếng Việt.",
                "output_token_ids": [11, 22, 33],
            }
        ],
    )
    _write_jsonl_gz(
        ref_path,
        [
            {
                "sample_id": "xlsum_0001",
                "repeat_idx": 0,
                "in_sweep64": True,
                "config_id": ref_cid,
                "output_text": "Một câu tiếng Việt.",
                "output_token_ids": [11, 22, 33],
            }
        ],
    )

    rc = exact_match_main(
        [
            "--pair",
            str(spec_path),
            str(ref_path),
            "--summary-out",
            str(out_csv),
        ]
    )
    assert rc == 0
    assert b"\r\n" not in out_csv.read_bytes()

    with out_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == list(EXACT_MATCH_COLUMNS)
        rows = list(reader)

    assert len(rows) == 1
    assert rows[0]["spec_config_id"] == spec_cid
    assert rows[0]["ref_config_id"] == ref_cid
    assert rows[0]["token_id_source"] == "vllm_api"
    assert float(rows[0]["seq_exact_match_pct"]) == pytest.approx(100.0)
    assert rows[0]["mean_first_div_pos"] == ""
    assert rows[0]["median_first_div_pos"] == ""


def test_real_cached_qwen3_tokenizer_retokenization(tmp_path: Path):
    """Integration check using the locally cached Qwen/Qwen3-8B tokenizer."""
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    from transformers import AutoTokenizer

    try:
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", local_files_only=True)
    except OSError:
        pytest.skip("Qwen/Qwen3-8B tokenizer not cached locally")

    spec_cid = "bf16__dspark__k6__b1__ctxstd__cg__t0__sum"
    ref_cid = "bf16__base__k0__b1__ctxstd__cg__t0__sum"
    spec_path = tmp_path / f"{spec_cid}.jsonl.gz"
    ref_path = tmp_path / f"{ref_cid}.jsonl.gz"

    _write_jsonl_gz(
        ref_path,
        [
            {
                "sample_id": "xlsum_0001",
                "repeat_idx": 0,
                "config_id": ref_cid,
                "output_text": "Việt Nam đặt mục tiêu tăng trưởng kinh tế bền vững.",
                "output_token_ids": None,
            }
        ],
    )
    _write_jsonl_gz(
        spec_path,
        [
            {
                "sample_id": "xlsum_0001",
                "repeat_idx": 0,
                "config_id": spec_cid,
                "output_text": "Việt Nam đặt mục tiêu tăng trưởng kinh tế bền vững.",
                "output_token_ids": None,
            }
        ],
    )

    summary = evaluate_exact_match_pair(spec_path, ref_path, tokenizer=tok)
    assert summary["token_id_source"] == "retokenized"
    assert summary["seq_exact_match_pct"] == pytest.approx(100.0)
    assert summary["token_match_pct"] == pytest.approx(100.0)
    assert summary["mean_first_div_pos"] is None


def test_evaluate_exact_match_pair_detailed_reports_divergences_and_answer_changed(tmp_path: Path):
    # Exact match pair yields empty divergence list
    sum_spec_cid = "bf16__dspark__k7__b1__ctxstd__cg__t0__sum"
    sum_ref_cid = "bf16__base__k0__b1__ctxstd__cg__t0__sum"
    sum_spec_path = tmp_path / f"{sum_spec_cid}.jsonl.gz"
    sum_ref_path = tmp_path / f"{sum_ref_cid}.jsonl.gz"
    _write_jsonl_gz(
        sum_ref_path,
        [
            {
                "sample_id": "xlsum_0001",
                "repeat_idx": 0,
                "config_id": sum_ref_cid,
                "output_text": "Bản tóm tắt chuẩn xác.",
                "output_token_ids": [1, 2, 3],
            }
        ],
    )
    _write_jsonl_gz(
        sum_spec_path,
        [
            {
                "sample_id": "xlsum_0001",
                "repeat_idx": 0,
                "config_id": sum_spec_cid,
                "output_text": "Bản tóm tắt chuẩn xác.",
                "output_token_ids": [1, 2, 3],
            }
        ],
    )
    sum_summary, sum_divs = evaluate_exact_match_pair_detailed(sum_spec_path, sum_ref_path)
    assert sum_summary["seq_exact_match_pct"] == pytest.approx(100.0)
    assert sum_divs == []

    # Math pair with 2 divergent samples: 1 answer-preserving, 1 answer-changing
    math_spec_cid = "bf16__eagle3__k5__b1__ctxstd__cg__t0__math"
    math_ref_cid = "bf16__base__k0__b1__ctxstd__cg__t0__math"
    math_spec_path = tmp_path / f"{math_spec_cid}.jsonl.gz"
    math_ref_path = tmp_path / f"{math_ref_cid}.jsonl.gz"
    div_out = tmp_path / "divergent.jsonl"
    out_csv = tmp_path / "exact_match_summary.csv"

    _write_jsonl_gz(
        math_ref_path,
        [
            {
                "sample_id": "mgsm_0001",
                "repeat_idx": 0,
                "config_id": math_ref_cid,
                "output_text": "Ta có 2 + 2 = 4.\nĐáp án cuối cùng: 4",
                "output_token_ids": [10, 20, 30, 40],
            },
            {
                "sample_id": "mgsm_0002",
                "repeat_idx": 0,
                "config_id": math_ref_cid,
                "output_text": "Ta có 5 * 3 = 15.\nĐáp án cuối cùng: 15",
                "output_token_ids": [11, 22, 33, 44],
            },
        ],
    )
    _write_jsonl_gz(
        math_spec_path,
        [
            # Word choice difference only -> answer_changed=False
            {
                "sample_id": "mgsm_0001",
                "repeat_idx": 0,
                "config_id": math_spec_cid,
                "output_text": "Tính được 2 + 2 = 4.\nĐáp án cuối cùng: 4",
                "output_token_ids": [10, 99, 30, 40],
            },
            # Final number changed -> answer_changed=True
            {
                "sample_id": "mgsm_0002",
                "repeat_idx": 0,
                "config_id": math_spec_cid,
                "output_text": "Ta có 5 * 3 = 16.\nĐáp án cuối cùng: 16",
                "output_token_ids": [11, 22, 99, 44],
            },
        ],
    )

    rc = exact_match_main(
        [
            "--pair",
            str(math_spec_path),
            str(math_ref_path),
            "--summary-out",
            str(out_csv),
            "--divergent-out",
            str(div_out),
        ]
    )
    assert rc == 0
    assert b"\r\n" not in div_out.read_bytes()
    div_rows = [json.loads(line) for line in div_out.read_text(encoding="utf-8").splitlines()]
    assert len(div_rows) == 2

    by_sid = {r["sample_id"]: r for r in div_rows}
    assert by_sid["mgsm_0001"]["first_div_pos"] == 1
    assert by_sid["mgsm_0001"]["spec_div_token_id"] == 99
    assert by_sid["mgsm_0001"]["ref_div_token_id"] == 20
    assert by_sid["mgsm_0001"]["spec_pred_num"] == "4"
    assert by_sid["mgsm_0001"]["ref_pred_num"] == "4"
    assert by_sid["mgsm_0001"]["answer_changed"] is False

    assert by_sid["mgsm_0002"]["first_div_pos"] == 2
    assert by_sid["mgsm_0002"]["spec_pred_num"] == "16"
    assert by_sid["mgsm_0002"]["ref_pred_num"] == "15"
    assert by_sid["mgsm_0002"]["answer_changed"] is True
