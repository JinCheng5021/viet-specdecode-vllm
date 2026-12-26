"""End-to-end tests for eval_nlp.run_week3_eval and canonical Step 1 discovery."""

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
from eval_nlp.run_week2_eval import _discover_raw_files
from eval_nlp.run_week3_eval import main as run_week3_main

FROZEN_DIR = REPO_ROOT / "data" / "frozen"


def _load_frozen(name: str) -> list[dict]:
    path = FROZEN_DIR / name
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_raw_gz(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def test_discover_raw_files_prefers_canonical_step1_k_mode(tmp_path: Path):
    for k_mode in ("k3", "k5", "k7"):
        cid = f"bf16__small06b__{k_mode}__b1__ctxstd__cg__t0__sum"
        _write_raw_gz(
            tmp_path / f"{cid}.jsonl.gz",
            [{"sample_id": "xlsum_0001", "repeat_idx": 0, "config_id": cid}],
        )
    for k_mode in ("k7", "k7triton", "adapt"):
        cid = f"bf16__dspark__{k_mode}__b1__ctxstd__cg__t0__math"
        _write_raw_gz(
            tmp_path / f"{cid}.jsonl.gz",
            [{"sample_id": "mgsm_0001", "repeat_idx": 0, "config_id": cid}],
        )

    discovered = _discover_raw_files(tmp_path, target_quant="bf16")
    assert discovered[("small06b", "sum")].name == "bf16__small06b__k5__b1__ctxstd__cg__t0__sum.jsonl.gz"
    assert discovered[("dspark", "math")].name == "bf16__dspark__k7__b1__ctxstd__cg__t0__math.jsonl.gz"


def test_week3_exact_match_16_pairs_end_to_end(tmp_path: Path):
    raw_dir = tmp_path / "raw"
    eval_dir = tmp_path / "eval"
    xlsum_rows = _load_frozen("xlsum_vi_300.jsonl")
    mgsm_rows = _load_frozen("global_mgsm_vi_250.jsonl")

    bf16_drafters = [
        ("base", "k0"),
        ("small06b", "k5"),
        ("eagle3", "k5"),
        ("dflash", "k7"),
        ("dspark", "k7"),
    ]
    quant_drafters = [("base", "k0"), ("dspark", "k7"), ("small06b", "k5")]

    for task, dataset_rows in (("sum", xlsum_rows), ("math", mgsm_rows)):
        # BF16 Full
        for drafter, k_mode in bf16_drafters:
            cid = f"bf16__{drafter}__{k_mode}__b1__ctxstd__cg__t0__{task}"
            records = []
            for idx, row in enumerate(dataset_rows):
                sid = row["sample_id"]
                tok_ids = [10, 20, 30, 40]
                out_text = (
                    "Bản tóm tắt ngắn."
                    if task == "sum"
                    else f"Đáp án cuối cùng: {row['ground_truth_num']}"
                )
                if drafter != "base" and idx == 0:
                    tok_ids = [10, 99, 30, 40]
                    out_text = (
                        "Bản tóm tắt gọn."
                        if task == "sum"
                        else f"Đáp án cuối cùng: {row['ground_truth_num']}"
                    )
                records.append(
                    {
                        "req_uid": f"{sid}__r0",
                        "sample_id": sid,
                        "repeat_idx": 0,
                        "in_sweep64": bool(row["in_sweep64"]),
                        "config_id": cid,
                        "output_text": out_text,
                        "output_token_ids": tok_ids,
                        "finish_reason": "stop",
                    }
                )
            _write_raw_gz(raw_dir / f"{cid}.jsonl.gz", records)

        # W4A16 and W8A8 (base & small06b are sweep64 only; dspark is full 300/250)
        for quant in ("w4a16", "w8a8"):
            for drafter, k_mode in quant_drafters:
                cid = f"{quant}__{drafter}__{k_mode}__b1__ctxstd__cg__t0__{task}"
                subset = dataset_rows if drafter == "dspark" else [r for r in dataset_rows if r["in_sweep64"]]
                records = []
                for idx, row in enumerate(subset):
                    sid = row["sample_id"]
                    tok_ids = [11, 22, 33, 44]
                    out_text = (
                        "Tóm tắt chuẩn."
                        if task == "sum"
                        else f"Đáp án cuối cùng: {row['ground_truth_num']}"
                    )
                    if quant == "w8a8" and drafter != "base":
                        tok_ids = [11, 88, 33, 44]
                        out_text = (
                            "Tóm tắt khác."
                            if task == "sum"
                            else f"Đáp án cuối cùng: {row['ground_truth_num']}"
                        )
                    elif quant == "w4a16" and drafter != "base" and idx == 0:
                        tok_ids = [11, 22, 77, 44]
                    records.append(
                        {
                            "req_uid": f"{sid}__r0",
                            "sample_id": sid,
                            "repeat_idx": 0,
                            "in_sweep64": bool(row["in_sweep64"]),
                            "config_id": cid,
                            "output_text": out_text,
                            "output_token_ids": tok_ids,
                            "finish_reason": "stop",
                        }
                    )
                _write_raw_gz(raw_dir / f"{cid}.jsonl.gz", records)

    rc = run_week3_main(
        [
            "--phase",
            "exact",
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
    assert len(rows) == 16
    assert all(r["token_id_source"] == "vllm_api" for r in rows)

    by_key = {(r["target_quant"], r["task"], r["drafter"]): r for r in rows}
    assert int(by_key[("bf16", "sum", "dspark")]["n_samples"]) == 300
    assert int(by_key[("bf16", "math", "dspark")]["n_samples"]) == 250
    assert int(by_key[("w4a16", "sum", "dspark")]["n_samples"]) == 64
    assert int(by_key[("w8a8", "math", "small06b")]["n_samples"]) == 64
    assert float(by_key[("w8a8", "sum", "dspark")]["seq_exact_match_pct"]) == pytest.approx(0.0)

    audit_text = audit_md.read_text(encoding="utf-8")
    assert "Đối chiếu liên Drafter" in audit_text
    assert "`W4A16`" in audit_text
    assert "`W8A8`" in audit_text


def test_week3_math_eval_7_configs_end_to_end(tmp_path: Path):
    raw_dir = tmp_path / "raw"
    eval_dir = tmp_path / "eval"
    mgsm_rows = _load_frozen("global_mgsm_vi_250.jsonl")

    full_configs = [
        ("bf16", "base", "k0", 0),
        ("bf16", "small06b", "k5", 1),
        ("bf16", "eagle3", "k5", 1),
        ("bf16", "dflash", "k7", 1),
        ("bf16", "dspark", "k7", 1),
        ("w4a16", "dspark", "k7", 3),
        ("w8a8", "dspark", "k7", 2),
    ]
    for quant, drafter, k_mode, n_wrong in full_configs:
        cid = f"{quant}__{drafter}__{k_mode}__b1__ctxstd__cg__t0__math"
        records = []
        for idx, row in enumerate(mgsm_rows):
            sid = row["sample_id"]
            gt = row["ground_truth_num"]
            out_text = (
                "Sai bước cuối.\nĐáp án cuối cùng: 999999"
                if idx < n_wrong
                else f"Lời giải đúng.\nĐáp án cuối cùng: {gt}"
            )
            records.append(
                {
                    "req_uid": f"{sid}__r0",
                    "sample_id": sid,
                    "repeat_idx": 0,
                    "in_sweep64": bool(row["in_sweep64"]),
                    "config_id": cid,
                    "output_text": out_text,
                    "finish_reason": "stop",
                    "completion_tokens": 200,
                }
            )
        _write_raw_gz(raw_dir / f"{cid}.jsonl.gz", records)

    # Also write sweep64 base/small06b files to ensure they populate Section 4 sanity check
    # and NEVER leak into math_eval_summary.csv
    sweep_rows = [r for r in mgsm_rows if r["in_sweep64"]]
    for quant in ("w4a16", "w8a8"):
        for drafter, k_mode in (("base", "k0"), ("small06b", "k5")):
            cid = f"{quant}__{drafter}__{k_mode}__b1__ctxstd__cg__t0__math"
            _write_raw_gz(
                raw_dir / f"{cid}.jsonl.gz",
                [
                    {
                        "req_uid": f"{r['sample_id']}__r0",
                        "sample_id": r["sample_id"],
                        "repeat_idx": 0,
                        "in_sweep64": True,
                        "config_id": cid,
                        "output_text": f"Đáp án cuối cùng: {r['ground_truth_num']}",
                        "finish_reason": "stop",
                        "completion_tokens": 180,
                    }
                    for r in sweep_rows
                ],
            )

    rc = run_week3_main(
        [
            "--phase",
            "math",
            "--raw-dir",
            str(raw_dir),
            "--frozen-dir",
            str(FROZEN_DIR),
            "--eval-dir",
            str(eval_dir),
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
        rows = list(reader)
    assert len(rows) == 7
    assert all(int(r["n_samples"]) == 250 for r in rows)

    by_cid = {r["config_id"]: r for r in rows}
    assert float(by_cid["w4a16__dspark__k7__b1__ctxstd__cg__t0__math"]["pass_at_1_pct"]) == pytest.approx(
        247 / 250 * 100.0
    )
    assert float(by_cid["w8a8__dspark__k7__b1__ctxstd__cg__t0__math"]["pass_at_1_pct"]) == pytest.approx(
        248 / 250 * 100.0
    )

    loaded_ps = [
        json.loads(line) for line in per_sample_jsonl.read_text(encoding="utf-8").splitlines()
    ]
    assert len(loaded_ps) == 1750

    audit_text = audit_md.read_text(encoding="utf-8")
    assert "Phân tích đối cặp từng mẫu" in audit_text
    assert "Đối chiếu phụ trên tập `sweep64`" in audit_text
    assert "primary_prefix=250" in audit_text


def test_mgsm_en_control_eval_4_configs_end_to_end(tmp_path: Path):
    raw_dir = tmp_path / "raw"
    eval_dir = tmp_path / "eval"
    en_rows = _load_frozen("global_mgsm_en_sweep64.jsonl")
    vi_rows = _load_frozen("global_mgsm_vi_250.jsonl")
    assert len(en_rows) == 64

    en_configs = [
        ("base", "k0", None),
        ("small06b", "k5", 4.13),
        ("eagle3", "k5", 3.53),
        ("dspark", "k7", 4.19),
    ]
    for drafter, k_mode, tau in en_configs:
        en_cid = f"bf16__{drafter}__{k_mode}__b1__ctxstd__cg__t0__math_en"
        en_records = []
        for idx, row in enumerate(en_rows):
            sid = row["sample_id"]
            gt = row["ground_truth_num"]
            if idx < 3:
                out_text = "<think>Thinking too long..."
                finish = "length"
                comp_tok = 2048
                tok_ids = [1, 2, 3]
            else:
                out_text = f"<think>Done.</think>\nFinal Answer: {gt}"
                finish = "stop"
                comp_tok = 900
                tok_ids = [10, 20, 30] if drafter == "base" else [10, 99, 30]
            en_records.append(
                {
                    "req_uid": f"{sid}__r0",
                    "sample_id": sid,
                    "repeat_idx": 0,
                    "in_sweep64": True,
                    "config_id": en_cid,
                    "output_text": out_text,
                    "output_token_ids": tok_ids,
                    "finish_reason": finish,
                    "completion_tokens": comp_tok,
                    "mean_acceptance_length": tau,
                    "acceptance_rate": 0.5 if tau is not None else None,
                }
            )
        _write_raw_gz(raw_dir / f"{en_cid}.jsonl.gz", en_records)

        # Also populate paired VI runs for Section 2 comparison
        vi_cid = f"bf16__{drafter}__{k_mode}__b1__ctxstd__cg__t0__math"
        _write_raw_gz(
            raw_dir / f"{vi_cid}.jsonl.gz",
            [
                {
                    "req_uid": f"{r['sample_id']}__r0",
                    "sample_id": r["sample_id"],
                    "repeat_idx": 0,
                    "in_sweep64": bool(r["in_sweep64"]),
                    "config_id": vi_cid,
                    "output_text": f"Đáp án cuối cùng: {r['ground_truth_num']}",
                    "output_token_ids": [5, 6, 7],
                    "finish_reason": "stop",
                    "completion_tokens": 800,
                    "mean_acceptance_length": (tau - 0.3) if tau is not None else None,
                }
                for r in vi_rows
            ],
        )

    rc = run_week3_main(
        [
            "--phase",
            "math_en",
            "--raw-dir",
            str(raw_dir),
            "--frozen-dir",
            str(FROZEN_DIR),
            "--eval-dir",
            str(eval_dir),
        ]
    )
    assert rc == 0

    summary_csv = eval_dir / "math_en_eval_summary.csv"
    per_sample_jsonl = eval_dir / "math_en_eval_per_sample.jsonl"
    report_md = eval_dir / "math_en_control_report.md"
    for p in (summary_csv, per_sample_jsonl, report_md):
        assert p.exists()
        assert b"\r\n" not in p.read_bytes()

    with summary_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == list(MATH_SUMMARY_COLUMNS)
        rows = list(reader)
    assert len(rows) == 4
    assert all(int(r["n_samples"]) == 64 for r in rows)
    assert all(float(r["pass_at_1_pct"]) == pytest.approx(61 / 64 * 100.0) for r in rows)

    loaded_ps = [
        json.loads(line) for line in per_sample_jsonl.read_text(encoding="utf-8").splitlines()
    ]
    assert len(loaded_ps) == 256

    report_text = report_md.read_text(encoding="utf-8")
    assert "Đối chiếu cặp trên đúng cùng 64 `sample_id`" in report_text
    assert "Kiểm chứng bảo toàn Exact Match trên `MGSM-EN-64`" in report_text
    assert "100.00" in report_text
    assert "primary_prefix=61" in report_text


def test_week3_missing_raw_files_fails_cleanly(tmp_path: Path):
    raw_dir = tmp_path / "empty_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    eval_dir = tmp_path / "eval"

    rc = run_week3_main(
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
