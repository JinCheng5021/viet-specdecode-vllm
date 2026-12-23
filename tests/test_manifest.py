"""Unit tests for benchmarks/manifest.py (stdlib-only, runs locally & on lab)."""

from __future__ import annotations

import csv
import gzip
import json
import tempfile
import unittest
from pathlib import Path

from benchmarks.manifest import (
    RUN_MANIFEST_COLUMNS,
    build_manifest_row,
    inspect_raw_jsonl_gz,
    is_config_ok,
    parse_config_id_strict,
    upsert_manifest_row,
    validate_manifest,
)


def _write_raw_gz(
    path: Path,
    config_id: str,
    n_samples: int,
    *,
    http_status: int = 200,
    include_token_ids: bool = True,
    duplicate_uid: bool = False,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8", newline="\n") as fh:
        for i in range(n_samples):
            uid = "dup_uid__r0" if duplicate_uid else f"sample_{i:04d}__r0"
            rec = {
                "req_uid": uid,
                "sample_id": f"sample_{i:04d}",
                "repeat_idx": 0,
                "config_id": config_id,
                "http_status": http_status,
                "output_token_ids": [10, 20, 30] if include_token_ids else None,
                "token_id_source": "vllm_api" if include_token_ids else "none",
            }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


class TestManifest(unittest.TestCase):
    def test_parse_config_id_strict(self) -> None:
        parsed = parse_config_id_strict("bf16__eagle3__k5__b8__ctxstd__cg__t06__math")
        self.assertEqual(parsed["target_quant"], "bf16")
        self.assertEqual(parsed["drafter"], "eagle3")
        self.assertEqual(parsed["k_mode"], "k5")
        self.assertEqual(parsed["batch_size"], 8)
        self.assertEqual(parsed["context_len"], "std")
        self.assertTrue(parsed["cuda_graph"])
        self.assertEqual(parsed["temperature"], 0.6)
        self.assertEqual(parsed["top_p"], 0.95)
        self.assertEqual(parsed["task"], "math")

        with self.assertRaises(ValueError):
            parse_config_id_strict("bf16__base__k5__b1__ctxstd__cg__t0__sum")
        with self.assertRaises(ValueError):
            parse_config_id_strict("bf16__eagle3__k5__b1__ctxstd__cg__t0")

    def test_upsert_and_validate_pass_and_failures(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cid_b1 = "bf16__eagle3__k5__b1__ctxstd__cg__t0__pilot_math_nothink"
            cid_b8 = "bf16__dspark__k7__b8__ctxstd__cg__t0__sum"
            raw_b1 = root / "results" / "raw" / f"{cid_b1}.jsonl.gz"
            raw_b8 = root / "results" / "raw" / f"{cid_b8}.jsonl.gz"
            _write_raw_gz(raw_b1, cid_b1, 50)
            _write_raw_gz(raw_b8, cid_b8, 64)

            manifest_csv = root / "results" / "run_manifest.csv"
            row_b1 = build_manifest_row(
                config_id=cid_b1,
                step="pilot",
                dataset_scope="pilot50",
                target_model_id="Qwen/Qwen3-8B",
                draft_model_id="deepseek-ai/eagle3_qwen3_8b_ttt7",
                num_spec_tokens=5,
                enable_thinking=False,
                max_tokens=1024,
                ignore_eos=False,
                per_req_metrics_enabled=True,
                gpu_id=0,
                cpu_mask="0-23",
                vllm_version="0.34.0",
                raw_path=f"results/raw/{cid_b1}.jsonl.gz",
                repo_root=root,
            )
            row_b8 = build_manifest_row(
                config_id=cid_b8,
                step="step1",
                dataset_scope="sweep64",
                target_model_id="Qwen/Qwen3-8B",
                draft_model_id="deepseek-ai/dspark_qwen3_8b_block7",
                num_spec_tokens=7,
                enable_thinking=False,
                max_tokens=384,
                ignore_eos=False,
                per_req_metrics_enabled=True,
                gpu_id=0,
                cpu_mask="0-23",
                vllm_version="0.34.0",
                raw_path=f"results/raw/{cid_b8}.jsonl.gz",
                repo_root=root,
            )
            self.assertEqual(row_b1["status"], "ok")
            self.assertEqual(row_b8["status"], "ok")

            upsert_manifest_row(manifest_csv, row_b1)
            upsert_manifest_row(manifest_csv, row_b8)
            # Re-upserting same config_id must replace rather than duplicate
            upsert_manifest_row(manifest_csv, row_b1)

            self.assertNotIn(b"\r\n", manifest_csv.read_bytes())
            with manifest_csv.open("r", encoding="utf-8", newline="") as fh:
                reader = csv.DictReader(fh)
                self.assertEqual(reader.fieldnames, list(RUN_MANIFEST_COLUMNS))
                rows = list(reader)
            self.assertEqual(len(rows), 2)
            self.assertTrue(is_config_ok(manifest_csv, cid_b1, repo_root=root))

            summary_csv = root / "results" / "system_summary.csv"
            with summary_csv.open("w", encoding="utf-8", newline="\n") as fh:
                writer = csv.DictWriter(
                    fh,
                    fieldnames=[
                        "config_id",
                        "n_requests_total",
                        "n_requests_ok",
                        "ss_valid",
                        "mean_running_batch",
                        "pr_tpot_mean_ms",
                    ],
                    lineterminator="\n",
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "config_id": cid_b1,
                        "n_requests_total": "50",
                        "n_requests_ok": "50",
                        "ss_valid": "true",
                        "mean_running_batch": "1.0",
                        "pr_tpot_mean_ms": "9.3",
                    }
                )
                writer.writerow(
                    {
                        "config_id": cid_b8,
                        "n_requests_total": "64",
                        "n_requests_ok": "64",
                        "ss_valid": "true",
                        "mean_running_batch": "7.9",
                        "pr_tpot_mean_ms": "12.0",
                    }
                )

            ok, errs, _ = validate_manifest(manifest_csv, repo_root=root, summary_csv=summary_csv)
            self.assertTrue(ok, msg=f"Expected validation PASS, got errors: {errs}")

            # Case: ss_valid == false at B=8 must fail validation
            summary_csv.write_text(
                summary_csv.read_text(encoding="utf-8").replace(
                    f"{cid_b8},64,64,true,7.9",
                    f"{cid_b8},64,64,false,5.1",
                ),
                encoding="utf-8",
                newline="\n",
            )
            ok2, errs2, _ = validate_manifest(manifest_csv, repo_root=root, summary_csv=summary_csv)
            self.assertFalse(ok2)
            self.assertTrue(any("steady-state invalid" in e for e in errs2))

            # Case: missing output_token_ids must fail validation
            _write_raw_gz(raw_b1, cid_b1, 50, include_token_ids=False)
            ok3, errs3, _ = validate_manifest(manifest_csv, repo_root=root)
            self.assertFalse(ok3)
            self.assertTrue(any("token_id_source=='vllm_api'" in e for e in errs3))

            # Case: duplicate req_uid fails inspect_raw_jsonl_gz & manifest auto status
            _write_raw_gz(raw_b1, cid_b1, 5, duplicate_uid=True)
            stats = inspect_raw_jsonl_gz(raw_b1)
            self.assertEqual(stats["duplicate_req_uids"], 4)
            failed_row = build_manifest_row(
                config_id=cid_b1,
                step="pilot",
                dataset_scope="pilot50",
                target_model_id="Qwen/Qwen3-8B",
                draft_model_id="deepseek-ai/eagle3_qwen3_8b_ttt7",
                num_spec_tokens=5,
                enable_thinking=False,
                max_tokens=1024,
                ignore_eos=False,
                per_req_metrics_enabled=True,
                gpu_id=0,
                cpu_mask="0-23",
                vllm_version="0.34.0",
                raw_path=f"results/raw/{cid_b1}.jsonl.gz",
                repo_root=root,
            )
            self.assertEqual(failed_row["status"], "failed")

    def test_turn2_enums_k7triton_math_en_step2_en_ctrl(self) -> None:
        parsed_triton = parse_config_id_strict("bf16__dspark__k7triton__b8__ctxstd__cg__t0__sum")
        self.assertEqual(parsed_triton["k_mode"], "k7triton")
        self.assertEqual(parsed_triton["drafter"], "dspark")
        self.assertEqual(parsed_triton["batch_size"], 8)

        parsed_en = parse_config_id_strict("bf16__eagle3__k5__b1__ctxstd__cg__t0__math_en")
        self.assertEqual(parsed_en["task"], "math_en")
        self.assertEqual(parsed_en["drafter"], "eagle3")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cid_triton = "bf16__dspark__k7triton__b8__ctxstd__cg__t0__sum"
            cid_en = "bf16__dspark__k7__b1__ctxstd__cg__t0__math_en"
            _write_raw_gz(root / "results" / "raw" / f"{cid_triton}.jsonl.gz", cid_triton, 64)
            _write_raw_gz(root / "results" / "raw" / f"{cid_en}.jsonl.gz", cid_en, 64)

            row_triton = build_manifest_row(
                config_id=cid_triton,
                step="step2_batch_k",
                dataset_scope="sweep64",
                target_model_id="Qwen/Qwen3-8B",
                draft_model_id="deepseek-ai/dspark_qwen3_8b_block7",
                num_spec_tokens=7,
                enable_thinking=False,
                max_tokens=384,
                ignore_eos=False,
                per_req_metrics_enabled=True,
                gpu_id=0,
                cpu_mask="0-23",
                vllm_version="0.34.0",
                raw_path=f"results/raw/{cid_triton}.jsonl.gz",
                repo_root=root,
            )
            row_en = build_manifest_row(
                config_id=cid_en,
                step="step2_en_ctrl",
                dataset_scope="sweep64",
                target_model_id="Qwen/Qwen3-8B",
                draft_model_id="deepseek-ai/dspark_qwen3_8b_block7",
                num_spec_tokens=7,
                enable_thinking=True,
                max_tokens=2048,
                ignore_eos=False,
                per_req_metrics_enabled=True,
                gpu_id=0,
                cpu_mask="0-23",
                vllm_version="0.34.0",
                raw_path=f"results/raw/{cid_en}.jsonl.gz",
                repo_root=root,
            )
            self.assertEqual(row_triton["status"], "ok")
            self.assertEqual(row_en["status"], "ok")

            manifest_csv = root / "results" / "run_manifest.csv"
            upsert_manifest_row(manifest_csv, row_triton)
            upsert_manifest_row(manifest_csv, row_en)
            ok, errs, _ = validate_manifest(manifest_csv, repo_root=root)
            self.assertTrue(ok, msg=f"Expected Turn 2 enum validation PASS, got: {errs}")


if __name__ == "__main__":
    unittest.main()
