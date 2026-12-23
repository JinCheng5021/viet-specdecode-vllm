"""Manage and validate `results/run_manifest.csv` per docs/SCHEMA_CONTRACT.md (Sections 2 & 8).

Uses Python standard library only so it works identically in both the lab `.venv`
and local developer environments.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

RUN_MANIFEST_COLUMNS: tuple[str, ...] = (
    "config_id",
    "step",
    "task",
    "dataset_scope",
    "target_quant",
    "target_model_id",
    "drafter",
    "draft_model_id",
    "k_mode",
    "num_spec_tokens",
    "batch_size",
    "context_len",
    "cuda_graph",
    "temperature",
    "top_p",
    "enable_thinking",
    "max_tokens",
    "ignore_eos",
    "per_req_metrics_enabled",
    "gpu_id",
    "cpu_mask",
    "vllm_version",
    "raw_path",
    "status",
    "run_timestamp_utc",
)

VALID_TARGET_QUANTS = frozenset({"bf16", "w4a16", "w8a8"})
VALID_DRAFTERS = frozenset({"base", "small06b", "eagle3", "dflash", "dspark"})
VALID_K_MODES = frozenset({"k0", "k3", "k5", "k6", "k7", "k7triton", "adapt"})
VALID_BATCHES = frozenset({1, 2, 4, 8, 16, 32})
VALID_CONTEXT_LENS = frozenset({"std", "1k", "4k", "8k", "16k"})
VALID_CG = frozenset({"cg", "eager"})
VALID_TEMPS = frozenset({"t0", "t06"})
VALID_TASKS = frozenset(
    {"sum", "math", "math_en", "pilot_math_think", "pilot_math_nothink", "longctx", "prof"}
)
VALID_STEPS = frozenset(
    {
        "pilot",
        "step1",
        "step2_batch_k",
        "step2_quant",
        "step2_cg",
        "step2_ctx",
        "step2_en_ctrl",
        "prof",
    }
)
VALID_SCOPES = frozenset({"full", "sweep64", "pilot50", "longctx", "prof_synth"})


def parse_bool_flag(raw: str | bool) -> bool:
    """Parse boolean CLI string (`true`/`false`/`1`/`0`) strictly."""
    if isinstance(raw, bool):
        return raw
    norm = raw.strip().lower()
    if norm in {"true", "1", "yes"}:
        return True
    if norm in {"false", "0", "no"}:
        return False
    raise ValueError(f"Invalid boolean value: {raw!r}")


def format_bool(val: bool | str) -> str:
    """Format a boolean as lowercase `true` or `false` per SCHEMA_CONTRACT.md."""
    return "true" if parse_bool_flag(val) else "false"


def parse_config_id_strict(config_id: str) -> dict[str, Any]:
    """Parse and validate an 8-segment SCHEMA_CONTRACT config_id."""
    parts = config_id.split("__")
    if len(parts) != 8:
        raise ValueError(f"Invalid config_id (expected 8 '__'-separated segments): {config_id!r}")
    target_quant, drafter, k_mode, b_seg, ctx_seg, cg, temp_seg, task = parts

    if target_quant not in VALID_TARGET_QUANTS:
        raise ValueError(f"Invalid target_quant {target_quant!r} in {config_id!r}")
    if drafter not in VALID_DRAFTERS:
        raise ValueError(f"Invalid drafter {drafter!r} in {config_id!r}")
    if k_mode not in VALID_K_MODES:
        raise ValueError(f"Invalid k_mode {k_mode!r} in {config_id!r}")
    if drafter == "base" and k_mode != "k0":
        raise ValueError(f"Baseline drafter must use k_mode='k0', got {k_mode!r} in {config_id!r}")
    if not b_seg.startswith("b") or not b_seg[1:].isdigit():
        raise ValueError(f"Invalid batch segment {b_seg!r} in {config_id!r}")
    batch_size = int(b_seg[1:])
    if batch_size not in VALID_BATCHES:
        raise ValueError(f"Unsupported batch_size {batch_size} in {config_id!r}")
    if not ctx_seg.startswith("ctx"):
        raise ValueError(f"Invalid ctx segment {ctx_seg!r} in {config_id!r}")
    context_len = ctx_seg[3:]
    if context_len not in VALID_CONTEXT_LENS:
        raise ValueError(f"Unsupported context_len {context_len!r} in {config_id!r}")
    if cg not in VALID_CG:
        raise ValueError(f"Invalid cuda graph segment {cg!r} in {config_id!r}")
    if temp_seg not in VALID_TEMPS:
        raise ValueError(f"Invalid temperature segment {temp_seg!r} in {config_id!r}")
    if task not in VALID_TASKS:
        raise ValueError(f"Invalid task segment {task!r} in {config_id!r}")

    temperature = 0.0 if temp_seg == "t0" else 0.6
    top_p = 1.0 if temp_seg == "t0" else 0.95
    return {
        "target_quant": target_quant,
        "drafter": drafter,
        "k_mode": k_mode,
        "batch_size": batch_size,
        "context_len": context_len,
        "cuda_graph": cg == "cg",
        "temperature": temperature,
        "top_p": top_p,
        "temp_seg": temp_seg,
        "task": task,
    }


def inspect_raw_jsonl_gz(raw_path: Path) -> dict[str, int]:
    """Read a `.jsonl.gz` benchmark output and return integrity counters."""
    seen_uids: set[str] = set()
    duplicate_req_uids = 0
    n_total = 0
    n_ok = 0
    n_with_token_ids = 0

    with gzip.open(raw_path, "rt", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{raw_path}:{line_no}: expected JSON object")
            n_total += 1
            uid = row.get("req_uid")
            if uid in seen_uids or not uid:
                duplicate_req_uids += 1
            else:
                seen_uids.add(str(uid))
            if row.get("http_status") == 200:
                n_ok += 1
                toks = row.get("output_token_ids")
                if (
                    row.get("token_id_source") == "vllm_api"
                    and isinstance(toks, list)
                    and all(isinstance(x, int) for x in toks)
                ):
                    n_with_token_ids += 1

    return {
        "n_total": n_total,
        "n_ok": n_ok,
        "n_with_token_ids": n_with_token_ids,
        "duplicate_req_uids": duplicate_req_uids,
    }


def expected_request_count(dataset_scope: str, task: str, batch_size: int, context_len: str) -> int | None:
    """Return expected request count for frozen project scopes, or None if variable."""
    if dataset_scope == "pilot50":
        return 50
    if dataset_scope == "sweep64":
        return 128 if batch_size == 32 else 64
    if dataset_scope == "full":
        if task == "sum":
            return 300
        if task == "math":
            return 250
    if dataset_scope == "longctx":
        if context_len in {"1k", "4k", "8k"}:
            return 24
        if context_len == "16k":
            return 16
    return None


def build_manifest_row(
    *,
    config_id: str,
    step: str,
    dataset_scope: str,
    target_model_id: str,
    draft_model_id: str,
    num_spec_tokens: int,
    enable_thinking: bool,
    max_tokens: int,
    ignore_eos: bool,
    per_req_metrics_enabled: bool,
    gpu_id: int,
    cpu_mask: str,
    vllm_version: str,
    raw_path: str,
    status: str = "auto",
    expected_requests: int | None = None,
    repo_root: Path | None = None,
    run_timestamp_utc: str | None = None,
) -> dict[str, Any]:
    """Construct a validated 25-column manifest record from config_id + runtime flags."""
    if step not in VALID_STEPS:
        raise ValueError(f"Invalid step: {step!r}")
    if dataset_scope not in VALID_SCOPES:
        raise ValueError(f"Invalid dataset_scope: {dataset_scope!r}")
    if gpu_id not in {0, 1, 2, 3}:
        raise ValueError(f"Invalid gpu_id: {gpu_id}")

    parsed = parse_config_id_strict(config_id)
    normalized_raw = "" if step == "prof" else raw_path.replace("\\", "/")

    resolved_status = status
    if resolved_status == "auto":
        if step == "prof":
            resolved_status = "ok"
        else:
            root = repo_root or Path.cwd()
            candidate = Path(normalized_raw)
            if not candidate.is_absolute():
                candidate = root / candidate
            if not normalized_raw or not candidate.exists():
                resolved_status = "failed"
            else:
                try:
                    stats = inspect_raw_jsonl_gz(candidate)
                    exp = (
                        expected_requests
                        if expected_requests is not None
                        else expected_request_count(
                            dataset_scope,
                            parsed["task"],
                            parsed["batch_size"],
                            parsed["context_len"],
                        )
                    )
                    count_ok = stats["n_total"] > 0 and stats["n_ok"] == stats["n_total"]
                    if exp is not None:
                        count_ok = count_ok and stats["n_ok"] == exp
                    if stats["duplicate_req_uids"] == 0 and count_ok:
                        resolved_status = "ok"
                    else:
                        resolved_status = "failed"
                except (OSError, ValueError, json.JSONDecodeError):
                    resolved_status = "failed"
    elif resolved_status not in {"ok", "failed"}:
        raise ValueError(f"Invalid status: {resolved_status!r}")

    ts = run_timestamp_utc or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return {
        "config_id": config_id,
        "step": step,
        "task": parsed["task"],
        "dataset_scope": dataset_scope,
        "target_quant": parsed["target_quant"],
        "target_model_id": target_model_id,
        "drafter": parsed["drafter"],
        "draft_model_id": "" if parsed["drafter"] == "base" else draft_model_id,
        "k_mode": parsed["k_mode"],
        "num_spec_tokens": 0 if parsed["drafter"] == "base" else int(num_spec_tokens),
        "batch_size": parsed["batch_size"],
        "context_len": parsed["context_len"],
        "cuda_graph": format_bool(parsed["cuda_graph"]),
        "temperature": parsed["temperature"],
        "top_p": parsed["top_p"],
        "enable_thinking": format_bool(enable_thinking),
        "max_tokens": int(max_tokens),
        "ignore_eos": format_bool(ignore_eos),
        "per_req_metrics_enabled": format_bool(per_req_metrics_enabled),
        "gpu_id": int(gpu_id),
        "cpu_mask": cpu_mask,
        "vllm_version": vllm_version,
        "raw_path": normalized_raw,
        "status": resolved_status,
        "run_timestamp_utc": ts,
    }


def upsert_manifest_row(manifest_csv: Path, new_row: dict[str, Any]) -> None:
    """Atomically insert or replace a `config_id` row in `results/run_manifest.csv`."""
    manifest_csv.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    if manifest_csv.exists():
        with manifest_csv.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                if row.get("config_id") != new_row["config_id"]:
                    rows.append(row)
    rows.append({col: new_row.get(col, "") for col in RUN_MANIFEST_COLUMNS})

    tmp_path = manifest_csv.with_suffix(".csv.tmp")
    with tmp_path.open("w", encoding="utf-8", newline="\n") as fh:
        writer = csv.DictWriter(fh, fieldnames=RUN_MANIFEST_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col, "") for col in RUN_MANIFEST_COLUMNS})
    tmp_path.replace(manifest_csv)


def load_manifest_rows(manifest_csv: Path) -> list[dict[str, str]]:
    """Load all rows from `results/run_manifest.csv`."""
    if not manifest_csv.exists():
        return []
    with manifest_csv.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def is_config_ok(manifest_csv: Path, config_id: str, repo_root: Path | None = None) -> bool:
    """Return True iff `config_id` is marked `ok` and its raw `.jsonl.gz` exists."""
    root = repo_root or Path.cwd()
    for row in load_manifest_rows(manifest_csv):
        if row.get("config_id") != config_id:
            continue
        if row.get("status") != "ok":
            return False
        if row.get("step") == "prof":
            return True
        raw_rel = row.get("raw_path", "")
        if not raw_rel:
            return False
        raw_path = Path(raw_rel)
        if not raw_path.is_absolute():
            raw_path = root / raw_path
        return raw_path.exists()
    return False


def validate_manifest(
    manifest_csv: Path,
    *,
    repo_root: Path | None = None,
    summary_csv: Path | None = None,
    require_token_ids: bool = True,
    check_expected_counts: bool = True,
) -> tuple[bool, list[str], list[str]]:
    """Validate `run_manifest.csv`, referenced `.jsonl.gz` files, and `system_summary.csv`."""
    errors: list[str] = []
    warnings: list[str] = []
    root = repo_root or Path.cwd()

    if not manifest_csv.exists():
        return False, [f"Missing manifest file: {manifest_csv}"], warnings

    raw_bytes = manifest_csv.read_bytes()
    if b"\r\n" in raw_bytes:
        errors.append(f"{manifest_csv} contains CRLF line endings (expected LF)")

    with manifest_csv.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames != list(RUN_MANIFEST_COLUMNS):
            errors.append(
                f"{manifest_csv} header mismatch: got {reader.fieldnames}, "
                f"expected {list(RUN_MANIFEST_COLUMNS)}"
            )
            return False, errors, warnings
        rows = list(reader)

    if not rows:
        errors.append(f"{manifest_csv} has 0 data rows")
        return False, errors, warnings

    seen_ids: set[str] = set()
    ok_non_prof_ids: dict[str, dict[str, str]] = {}

    for idx, row in enumerate(rows, start=1):
        cid = row.get("config_id", "")
        if cid in seen_ids:
            errors.append(f"Row {idx}: duplicate config_id {cid!r}")
            continue
        seen_ids.add(cid)

        try:
            parsed = parse_config_id_strict(cid)
        except ValueError as exc:
            errors.append(f"Row {idx}: {exc}")
            continue

        if row.get("step") not in VALID_STEPS:
            errors.append(f"Row {idx} ({cid}): invalid step {row.get('step')!r}")
        if row.get("dataset_scope") not in VALID_SCOPES:
            errors.append(f"Row {idx} ({cid}): invalid dataset_scope {row.get('dataset_scope')!r}")
        if row.get("task") != parsed["task"]:
            errors.append(f"Row {idx} ({cid}): task mismatch {row.get('task')!r} != {parsed['task']!r}")
        if row.get("target_quant") != parsed["target_quant"]:
            errors.append(f"Row {idx} ({cid}): target_quant mismatch")
        if row.get("drafter") != parsed["drafter"]:
            errors.append(f"Row {idx} ({cid}): drafter mismatch")
        if row.get("k_mode") != parsed["k_mode"]:
            errors.append(f"Row {idx} ({cid}): k_mode mismatch")
        if str(parsed["batch_size"]) != row.get("batch_size"):
            errors.append(f"Row {idx} ({cid}): batch_size mismatch")
        if row.get("context_len") != parsed["context_len"]:
            errors.append(f"Row {idx} ({cid}): context_len mismatch")

        status = row.get("status", "")
        if status == "failed":
            errors.append(f"Row {idx} ({cid}): status is 'failed'")
            continue
        if status != "ok":
            errors.append(f"Row {idx} ({cid}): invalid status {status!r}")
            continue

        if row.get("step") == "prof":
            continue

        ok_non_prof_ids[cid] = row
        raw_rel = row.get("raw_path", "")
        if not raw_rel:
            errors.append(f"Row {idx} ({cid}): empty raw_path for status=='ok'")
            continue
        raw_path = Path(raw_rel)
        if not raw_path.is_absolute():
            raw_path = root / raw_path
        if not raw_path.exists():
            errors.append(f"Row {idx} ({cid}): missing raw_path {raw_rel!r}")
            continue

        try:
            stats = inspect_raw_jsonl_gz(raw_path)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            errors.append(f"Row {idx} ({cid}): unreadable gzip JSONL {raw_rel!r}: {exc}")
            continue

        if stats["duplicate_req_uids"] > 0:
            errors.append(
                f"Row {idx} ({cid}): {stats['duplicate_req_uids']} duplicate/missing req_uid(s)"
            )
        if stats["n_total"] == 0 or stats["n_ok"] != stats["n_total"]:
            errors.append(
                f"Row {idx} ({cid}): n_ok={stats['n_ok']} != n_total={stats['n_total']}"
            )
        if require_token_ids and stats["n_with_token_ids"] < stats["n_ok"]:
            errors.append(
                f"Row {idx} ({cid}): only {stats['n_with_token_ids']}/{stats['n_ok']} "
                "rows have token_id_source=='vllm_api' with integer output_token_ids"
            )
        if check_expected_counts:
            exp = expected_request_count(
                row["dataset_scope"],
                parsed["task"],
                parsed["batch_size"],
                parsed["context_len"],
            )
            if exp is not None and stats["n_ok"] != exp:
                errors.append(
                    f"Row {idx} ({cid}): expected {exp} ok requests for scope="
                    f"{row['dataset_scope']}, got {stats['n_ok']}"
                )

    if summary_csv is not None and summary_csv.exists():
        if b"\r\n" in summary_csv.read_bytes():
            errors.append(f"{summary_csv} contains CRLF line endings (expected LF)")
        with summary_csv.open("r", encoding="utf-8", newline="") as fh:
            s_rows = list(csv.DictReader(fh))
        summary_by_id: dict[str, dict[str, str]] = {}
        for s_row in s_rows:
            cid = s_row.get("config_id", "")
            if cid in summary_by_id:
                errors.append(f"{summary_csv}: duplicate config_id {cid!r}")
            summary_by_id[cid] = s_row

        for cid, m_row in ok_non_prof_ids.items():
            s_row = summary_by_id.get(cid)
            if s_row is None:
                errors.append(f"{summary_csv}: missing row for manifest config_id {cid!r}")
                continue
            if s_row.get("n_requests_ok") != s_row.get("n_requests_total"):
                errors.append(
                    f"{summary_csv} ({cid}): n_requests_ok={s_row.get('n_requests_ok')} "
                    f"!= n_requests_total={s_row.get('n_requests_total')}"
                )
            batch_size = int(m_row["batch_size"])
            if batch_size >= 2 and s_row.get("ss_valid") != "true":
                errors.append(
                    f"{summary_csv} ({cid}): steady-state invalid at B={batch_size} "
                    f"(mean_running_batch={s_row.get('mean_running_batch')})"
                )
            if m_row.get("per_req_metrics_enabled") == "true" and s_row.get("pr_tpot_mean_ms", "") == "":
                warnings.append(f"{summary_csv} ({cid}): empty pr_tpot_mean_ms")

    return len(errors) == 0, errors, warnings


def _build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Manage and validate results/run_manifest.csv")
    sub = parser.add_subparsers(dest="command", required=True)

    p_up = sub.add_parser("upsert", help="Upsert one row into results/run_manifest.csv")
    p_up.add_argument("--config-id", required=True)
    p_up.add_argument("--step", required=True, choices=sorted(VALID_STEPS))
    p_up.add_argument("--dataset-scope", required=True, choices=sorted(VALID_SCOPES))
    p_up.add_argument("--target-model-id", default="Qwen/Qwen3-8B")
    p_up.add_argument("--draft-model-id", default="")
    p_up.add_argument("--num-spec-tokens", type=int, default=0)
    p_up.add_argument("--enable-thinking", required=True)
    p_up.add_argument("--max-tokens", type=int, required=True)
    p_up.add_argument("--ignore-eos", default="false")
    p_up.add_argument("--per-req-metrics-enabled", default="true")
    p_up.add_argument("--gpu-id", type=int, required=True)
    p_up.add_argument("--cpu-mask", required=True)
    p_up.add_argument("--vllm-version", required=True)
    p_up.add_argument("--raw-path", default="")
    p_up.add_argument("--expected-requests", type=int, default=None)
    p_up.add_argument("--status", default="auto", choices=["auto", "ok", "failed"])
    p_up.add_argument("--manifest-csv", type=Path, default=Path("results/run_manifest.csv"))

    p_val = sub.add_parser("validate", help="Validate run_manifest.csv and referenced outputs")
    p_val.add_argument("--manifest-csv", type=Path, default=Path("results/run_manifest.csv"))
    p_val.add_argument("--summary-csv", type=Path, default=Path("results/system_summary.csv"))
    p_val.add_argument("--repo-root", type=Path, default=Path("."))
    p_val.add_argument("--allow-missing-token-ids", action="store_true")
    p_val.add_argument("--skip-count-check", action="store_true")

    p_ok = sub.add_parser("is-ok", help="Exit 0 iff config_id is status=='ok' with existing raw_path")
    p_ok.add_argument("--config-id", required=True)
    p_ok.add_argument("--manifest-csv", type=Path, default=Path("results/run_manifest.csv"))
    p_ok.add_argument("--repo-root", type=Path, default=Path("."))

    return parser


def main() -> None:
    parser = _build_cli()
    args = parser.parse_args()

    if args.command == "upsert":
        row = build_manifest_row(
            config_id=args.config_id,
            step=args.step,
            dataset_scope=args.dataset_scope,
            target_model_id=args.target_model_id,
            draft_model_id=args.draft_model_id,
            num_spec_tokens=args.num_spec_tokens,
            enable_thinking=parse_bool_flag(args.enable_thinking),
            max_tokens=args.max_tokens,
            ignore_eos=parse_bool_flag(args.ignore_eos),
            per_req_metrics_enabled=parse_bool_flag(args.per_req_metrics_enabled),
            gpu_id=args.gpu_id,
            cpu_mask=args.cpu_mask,
            vllm_version=args.vllm_version,
            raw_path=args.raw_path,
            status=args.status,
            expected_requests=args.expected_requests,
        )
        upsert_manifest_row(args.manifest_csv, row)
        print(json.dumps(row, ensure_ascii=False))
        if row["status"] != "ok":
            sys.exit(1)
        return

    if args.command == "is-ok":
        ok = is_config_ok(args.manifest_csv, args.config_id, repo_root=args.repo_root)
        sys.exit(0 if ok else 1)

    if args.command == "validate":
        summary = args.summary_csv if args.summary_csv.exists() else None
        ok, errors, warnings = validate_manifest(
            args.manifest_csv,
            repo_root=args.repo_root,
            summary_csv=summary,
            require_token_ids=not args.allow_missing_token_ids,
            check_expected_counts=not args.skip_count_check,
        )
        for warn in warnings:
            print(f"WARN: {warn}", file=sys.stderr)
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        n_rows = len(load_manifest_rows(args.manifest_csv))
        print(f"Manifest validation {'PASS' if ok else 'FAIL'} ({n_rows} rows, {len(errors)} errors)")
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
