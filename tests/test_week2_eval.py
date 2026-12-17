"""End-to-end tests for eval_nlp.run_week2_eval (TV4 Week 2 pipeline)."""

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

from eval_nlp.exact_match import EXACT_MATCH_COLUMNS
from eval_nlp.math_eval import MATH_SUMMARY_COLUMNS
from eval_nlp.run_week2_eval import main as run_week2_main

FROZEN_DIR = REPO_ROOT / "data" / "frozen"


def _load_frozen(name: str) -> list[dict]:
    path = FROZEN_DIR / name
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_raw_gz(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def test_pilot_thinking_end_to_end(tmp_path: Path):
    raw_dir = tmp_path / "raw"
    eval_dir = tmp_path / "eval"
    pilot_rows = _load_frozen("pilot_vigsm8k_50.jsonl")
    assert len(pilot_rows) == 50

    think_cid = "bf16__dspark__k7__b1__ctxstd__cg__t0__pilot_math_think"
    nothink_cid = "bf16__dspark__k7__b1__ctxstd__cg__t0__pilot_math_nothink"

    think_raw: list[dict] = []
    nothink_raw: list[dict] = []
    for idx, row in enumerate(pilot_rows):
        sid = row["sample_id"]
        gt = row["ground_truth_num"]
        # Simulate thinking hitting max_tokens truncation on 6 samples and lower tau
        if idx < 6:
            t_text = "<think>Đang suy luận dài dòng..."
            t_finish = "length"
            t_comp_tok = 2048
        else:
            t_text = f"<think>Kiểm tra nhanh.</think>\nĐáp án cuối cùng: {gt}"
            t_finish = "stop"
            t_comp_tok = 320
        think_raw.append(
            {
                "req_uid": f"{sid}__r0",
                "sample_id": sid,
                "repeat_idx": 0,
                "in_sweep64": False,
                "config_id": think_cid,
                "output_text": t_text,
                "output_token_ids": [1, 2, 3],
                "finish_reason": t_finish,
                "completion_tokens": t_comp_tok,
                "mean_acceptance_length": 2.1,
                "acceptance_rate": 0.3,
            }
        )

        # Simulate non-thinking CoT: 48/50 correct, 0 truncation, higher tau
        n_ans = gt if idx < 48 else "999999"
        nothink_raw.append(
            {
                "req_uid": f"{sid}__r0",
                "sample_id": sid,
                "repeat_idx": 0,
                "in_sweep64": False,
                "config_id": nothink_cid,
                "output_text": f"Bước 1: Tính toán.\nĐáp án cuối cùng: {n_ans}",
                "output_token_ids": [1, 2, 3],
                "finish_reason": "stop",
                "completion_tokens": 140,
                "mean_acceptance_length": 2.8,
                "acceptance_rate": 0.4,
            }
        )

    _write_raw_gz(raw_dir / f"{think_cid}.jsonl.gz", think_raw)
    _write_raw_gz(raw_dir / f"{nothink_cid}.jsonl.gz", nothink_raw)

    rc = run_week2_main(
        [
            "--phase",
            "pilot",
            "--raw-dir",
            str(raw_dir),
            "--frozen-dir",
            str(FROZEN_DIR),
            "--eval-dir",
            str(eval_dir),
        ]
    )
    assert rc == 0

    summary_csv = eval_dir / "pilot_thinking_summary.csv"
    per_sample_jsonl = eval_dir / "pilot_thinking_per_sample.jsonl"
    report_md = eval_dir / "pilot_thinking_report.md"
    assert summary_csv.exists()
    assert per_sample_jsonl.exists()
    assert report_md.exists()

    for p in (summary_csv, per_sample_jsonl, report_md):
        assert b"\r\n" not in p.read_bytes()

    with summary_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == list(MATH_SUMMARY_COLUMNS)
        csv_rows = list(reader)
    assert len(csv_rows) == 2
    by_cid = {r["config_id"]: r for r in csv_rows}
    assert float(by_cid[think_cid]["pass_at_1_pct"]) == pytest.approx(88.0)
    assert float(by_cid[think_cid]["truncation_pct"]) == pytest.approx(12.0)
    assert float(by_cid[nothink_cid]["pass_at_1_pct"]) == pytest.approx(96.0)
    assert float(by_cid[nothink_cid]["truncation_pct"]) == pytest.approx(0.0)

    loaded_per_sample = [
        json.loads(line) for line in per_sample_jsonl.read_text(encoding="utf-8").splitlines()
    ]
    assert len(loaded_per_sample) == 100

    report_text = report_md.read_text(encoding="utf-8")
    assert "enable_thinking: false" in report_text
    assert "Paired Sample Comparison" in report_text
    assert "2.10" in report_text
    assert "2.80" in report_text


def test_step1_exact_match_8_pairs_end_to_end(tmp_path: Path):
    raw_dir = tmp_path / "raw"
    eval_dir = tmp_path / "eval"
    xlsum_rows = _load_frozen("xlsum_vi_300.jsonl")
    mgsm_rows = _load_frozen("global_mgsm_vi_250.jsonl")

    drafters = [
        ("base", "k0"),
        ("small06b", "k5"),
        ("eagle3", "k5"),
        ("dflash", "k7"),
        ("dspark", "k7"),
    ]

    for task, dataset_rows in (("sum", xlsum_rows), ("math", mgsm_rows)):
        for drafter, k_mode in drafters:
            cid = f"bf16__{drafter}__{k_mode}__b1__ctxstd__cg__t0__{task}"
            records: list[dict] = []
            for idx, row in enumerate(dataset_rows):
                sid = row["sample_id"]
                if task == "sum":
                    tok_ids = [100, 200, 300, 400]
                    out_text = "Bản tóm tắt ngắn gọn và chính xác."
                    if drafter == "dspark" and idx == 0:
                        tok_ids = [100, 200, 999, 400]
                        out_text = "Bản tóm tắt gọn gàng và chính xác."
                else:
                    gt = row["ground_truth_num"]
                    tok_ids = [10, 20, 30, 40, 50]
                    out_text = f"Bước 1: Tính.\nĐáp án cuối cùng: {gt}"
                    if drafter == "eagle3" and idx == 1:
                        tok_ids = [10, 20, 30, 999, 50]
                        out_text = f"Bước 1: Giải.\nĐáp án cuối cùng: {gt}"
                    elif drafter == "eagle3" and idx == 2:
                        tok_ids = [10, 998, 30, 40, 50]
                        out_text = "Bước 1: Nhầm.\nĐáp án cuối cùng: 987654"
                records.append(
                    {
                        "req_uid": f"{sid}__r0",
                        "sample_id": sid,
                        "repeat_idx": 0,
                        "in_sweep64": bool(row["in_sweep64"]),
                        "config_id": cid,
                        "output_text": out_text,
                        "output_token_ids": tok_ids,
                    }
                )
            _write_raw_gz(raw_dir / f"{cid}.jsonl.gz", records)

    rc = run_week2_main(
        [
            "--phase",
            "step1_exact",
            "--raw-dir",
            str(raw_dir),
            "--frozen-dir",
            str(FROZEN_DIR),
            "--eval-dir",
            str(eval_dir),
        ]
    )
    assert rc == 0

    summary_csv = eval_dir / "exact_match_summary.csv"
    audit_md = eval_dir / "exact_match_divergence_audit.md"
    assert summary_csv.exists()
    assert audit_md.exists()
    assert b"\r\n" not in summary_csv.read_bytes()
    assert b"\r\n" not in audit_md.read_bytes()

    with summary_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == list(EXACT_MATCH_COLUMNS)
        rows = list(reader)
    assert len(rows) == 8
    assert all(r["token_id_source"] == "vllm_api" for r in rows)

    by_pair = {(r["task"], r["drafter"]): r for r in rows}
    assert int(by_pair[("sum", "dspark")]["n_samples"]) == 300
    assert float(by_pair[("sum", "dspark")]["mean_first_div_pos"]) == pytest.approx(2.0)
    assert int(by_pair[("math", "eagle3")]["n_samples"]) == 250
    assert float(by_pair[("math", "eagle3")]["mean_first_div_pos"]) == pytest.approx(2.0)
    assert by_pair[("sum", "small06b")]["mean_first_div_pos"] == ""

    audit_text = audit_md.read_text(encoding="utf-8")
    assert "answer_changed=True" in audit_text
    assert "answer_changed=False" in audit_text
    assert "first_div_pos=2" in audit_text


def test_step1_math_eval_and_error_audit_end_to_end(tmp_path: Path):
    raw_dir = tmp_path / "raw"
    eval_dir = tmp_path / "eval"
    mgsm_rows = _load_frozen("global_mgsm_vi_250.jsonl")

    drafters = [
        ("base", "k0"),
        ("small06b", "k5"),
        ("eagle3", "k5"),
        ("dflash", "k7"),
        ("dspark", "k7"),
    ]
    for drafter, k_mode in drafters:
        cid = f"bf16__{drafter}__{k_mode}__b1__ctxstd__cg__t0__math"
        records: list[dict] = []
        for idx, row in enumerate(mgsm_rows):
            sid = row["sample_id"]
            gt = row["ground_truth_num"]
            if idx < 7:
                out_text = "Lời giải bị sai bước cuối.\nĐáp án cuối cùng: 999999"
            else:
                out_text = f"Lời giải đúng.\nĐáp án cuối cùng: {gt}"
            records.append(
                {
                    "req_uid": f"{sid}__r0",
                    "sample_id": sid,
                    "repeat_idx": 0,
                    "in_sweep64": bool(row["in_sweep64"]),
                    "config_id": cid,
                    "output_text": out_text,
                    "output_token_ids": [1, 2, 3],
                    "finish_reason": "stop",
                    "completion_tokens": 110,
                }
            )
        _write_raw_gz(raw_dir / f"{cid}.jsonl.gz", records)

    rc = run_week2_main(
        [
            "--phase",
            "step1_math",
            "--raw-dir",
            str(raw_dir),
            "--frozen-dir",
            str(FROZEN_DIR),
            "--eval-dir",
            str(eval_dir),
            "--max-audit-examples",
            "5",
        ]
    )
    assert rc == 0

    summary_csv = eval_dir / "math_eval_summary.csv"
    per_sample_jsonl = eval_dir / "math_eval_per_sample.jsonl"
    audit_md = eval_dir / "math_error_audit.md"
    for p in (summary_csv, per_sample_jsonl, audit_md):
        assert p.exists()
        assert b"\r\n" not in p.read_bytes()

    with summary_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == list(MATH_SUMMARY_COLUMNS)
        csv_rows = list(reader)
    assert len(csv_rows) == 5
    assert csv_rows[0]["drafter"] == "base"
    assert float(csv_rows[0]["pass_at_1_pct"]) == pytest.approx(243 / 250 * 100.0)

    loaded_per_sample = [
        json.loads(line) for line in per_sample_jsonl.read_text(encoding="utf-8").splitlines()
    ]
    assert len(loaded_per_sample) == 1250

    audit_text = audit_md.read_text(encoding="utf-8")
    assert "tổng 7 mẫu sai, hiển thị tối đa 5" in audit_text
    assert "method=primary_prefix" in audit_text
    assert "mgsm_0001" in audit_text


def test_missing_raw_files_fails_cleanly_without_writing_fake_csvs(tmp_path: Path):
    raw_dir = tmp_path / "empty_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    eval_dir = tmp_path / "eval"

    rc = run_week2_main(
        [
            "--phase",
            "all",
            "--raw-dir",
            str(raw_dir),
            "--frozen-dir",
            str(FROZEN_DIR),
            "--eval-dir",
            str(eval_dir),
        ]
    )
    assert rc != 0
    assert not eval_dir.exists() or list(eval_dir.glob("*")) == []
