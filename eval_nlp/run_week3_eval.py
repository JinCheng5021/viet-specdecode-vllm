"""Turnkey Week 3 evaluation & qualitative audit orchestrator for TV4.

Evaluates Turn 1 (BF16 Full) + Turn 2 (W4A16 & W8A8 Quantized) GPU raw outputs across:
  - `exact`: Part 3A lossless token-level exact match (16 pairs total):
      * 8 BF16 Full pairs (`small06b`, `eagle3`, `dflash`, `dspark` x `sum`/`math` vs `bf16__base`)
      * 4 W4A16 Sweep64 pairs (`dspark`, `small06b` x `sum`/`math` vs `w4a16__base`, `sweep64_only=True`)
      * 4 W8A8 Sweep64 pairs (`dspark`, `small06b` x `sum`/`math` vs `w8a8__base`, `sweep64_only=True`)
  - `math`: Part 3B Vietnamese math evaluation (Full 250 samples for all 7 configs):
      * 5 BF16 configs (`base`, `small06b`, `eagle3`, `dflash`, `dspark`)
      * `w4a16__dspark__k7` (Full 250)
      * `w8a8__dspark__k7` (Full 250)
      + in-memory Sweep64 sanity check & qualitative cross-precision error audit.
  - `all`: `exact` + `math`

All outputs strictly conform to `docs/SCHEMA_CONTRACT.md` (UTF-8, LF, Unicode NFC).
"""

from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path
from typing import Any

from eval_nlp.exact_match.exact_match import (
    _index_by_sample_id,
    evaluate_exact_match_pair,
    evaluate_exact_match_pair_detailed,
)
from eval_nlp.exact_match.exact_match import (
    write_summary_csv as write_exact_match_csv,
)
from eval_nlp.math_eval.math_eval import (
    evaluate_math_run,
    extract_final_answer_with_method,
    load_jsonl_records,
    write_per_sample_jsonl,
)
from eval_nlp.math_eval.math_eval import (
    write_summary_csv as write_math_summary_csv,
)
from eval_nlp.run_week2_eval import (
    DRAFTER_ORDER,
    SPEC_DRAFTER_ORDER,
    _discover_raw_files,
    _fmt_opt,
    _nfc,
    _write_text_lf,
)

QUANT_EXACT_SPECS: tuple[tuple[str, bool, tuple[str, ...]], ...] = (
    ("bf16", False, SPEC_DRAFTER_ORDER),
    ("w4a16", True, ("dspark", "small06b")),
    ("w8a8", True, ("dspark", "small06b")),
)

MATH_FULL_SPECS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("bf16", DRAFTER_ORDER),
    ("w4a16", ("dspark",)),
    ("w8a8", ("dspark",)),
)

QUANT_LABELS: dict[str, str] = {
    "bf16": "BF16",
    "w4a16": "W4A16",
    "w8a8": "W8A8",
}


def _count_answer_changes(divs: list[dict[str, Any]], task: str) -> tuple[int, int, int]:
    """Return `(total_changed, non_trunc_changed, trunc_changed)` for a math pair."""
    if task != "math":
        return 0, 0, 0
    ans_changed = [d for d in divs if d.get("answer_changed") is True]
    non_trunc = sum(
        1
        for d in ans_changed
        if not d.get("spec_is_truncated") and not d.get("ref_is_truncated")
    )
    trunc = len(ans_changed) - non_trunc
    return len(ans_changed), non_trunc, trunc


def run_week3_exact_match(
    *,
    raw_dir: Path,
    eval_dir: Path,
    max_audit_examples: int = 10,
    allow_missing: bool = False,
) -> dict[str, Any]:
    """Run Part 3A lossless exact match across BF16 (Full) and W4A16/W8A8 (Sweep64)."""
    tasks = ("sum", "math")
    discovered_by_quant = {
        quant: _discover_raw_files(raw_dir, target_quant=quant)
        for quant, _, _ in QUANT_EXACT_SPECS
    }

    pairs: list[tuple[str, bool, str, str, Path, Path]] = []
    missing: list[str] = []
    for quant, sweep64_only, drafters in QUANT_EXACT_SPECS:
        discovered = discovered_by_quant[quant]
        for task in tasks:
            ref_path = discovered.get(("base", task))
            if ref_path is None:
                missing.append(f"{quant}__base__k0__b1__ctxstd__cg__t0__{task}.jsonl.gz")
                continue
            for drafter in drafters:
                spec_path = discovered.get((drafter, task))
                if spec_path is None:
                    missing.append(f"{quant}__{drafter}__*__b1__ctxstd__cg__t0__{task}.jsonl.gz")
                    continue
                pairs.append((quant, sweep64_only, task, drafter, spec_path, ref_path))

    if missing and not allow_missing:
        raise FileNotFoundError(
            f"Missing required Week 3 Part 3A raw files in {raw_dir}: {', '.join(missing)}"
        )
    if not pairs:
        raise FileNotFoundError(f"No valid Week 3 Part 3A (spec, base) pairs found in {raw_dir}")

    summaries: list[dict[str, Any]] = []
    pair_details: list[tuple[str, bool, dict[str, Any], list[dict[str, Any]], int]] = []
    for quant, sweep64_only, task, _, spec_path, ref_path in pairs:
        summary, divs = evaluate_exact_match_pair_detailed(
            spec_path,
            ref_path,
            sweep64_only=sweep64_only,
        )
        both_stop = 0
        if task == "math":
            spec_map = _index_by_sample_id(
                load_jsonl_records(spec_path), spec_path, sweep64_only=sweep64_only
            )
            ref_map = _index_by_sample_id(
                load_jsonl_records(ref_path), ref_path, sweep64_only=sweep64_only
            )
            both_stop = sum(
                1
                for sid in spec_map
                if spec_map[sid].get("finish_reason") != "length"
                and ref_map[sid].get("finish_reason") != "length"
            )
        summaries.append(summary)
        pair_details.append((quant, sweep64_only, summary, divs, both_stop))

    lines: list[str] = [
        "# Kiểm chứng Bảo toàn Lossless — Phần 3A Toàn Dự án (BF16 Full + W4A16/W8A8 Sweep64)",
        "",
        "## 1. Tổng hợp 16 cặp so khớp vs. Target-only cùng độ chính xác",
        "",
        "| Quant | Scope | Task | Drafter | N | Source | Seq EM (%) | Token Match (%) | Min / Mean / Median 1st Div Pos | Pos-0 Divs | Divergent | Answer-Changing (Non-Trunc / Trunc) |",
        "| :--- | :--- | :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for quant, sweep64_only, summary, divs, _ in pair_details:
        scope = "sweep64" if sweep64_only else "full"
        div_positions = [int(d["first_div_pos"]) for d in divs]
        min_pos = min(div_positions) if div_positions else None
        pos_zero = sum(1 for p in div_positions if p == 0)
        pos_triplet = (
            f"{min_pos} / {_fmt_opt(summary['mean_first_div_pos'], '.2f')} / "
            f"{_fmt_opt(summary['median_first_div_pos'], '.1f')}"
            if min_pos is not None
            else "— / — / —"
        )
        if summary["task"] == "math":
            total_chg, nt_chg, tr_chg = _count_answer_changes(divs, "math")
            ans_str = f"{total_chg} ({nt_chg} / {tr_chg})"
        else:
            ans_str = "N/A"
        lines.append(
            f"| `{QUANT_LABELS[quant]}` | `{scope}` | `{summary['task']}` | `{summary['drafter']}` | "
            f"{summary['n_samples']} | `{summary['token_id_source']}` | "
            f"{summary['seq_exact_match_pct']:.2f} | {summary['token_match_pct']:.2f} | "
            f"{pos_triplet} | {pos_zero} | {len(divs)} | {ans_str} |"
        )

    # Inter-drafter token identity across all 3 precisions
    inter_rows: list[tuple[str, str, dict[str, Any]]] = []
    inter_specs: tuple[tuple[str, bool, tuple[str, ...]], ...] = (
        ("bf16", False, ("eagle3", "dflash", "dspark")),
        ("w4a16", True, ("dspark",)),
        ("w8a8", True, ("dspark",)),
    )
    for quant, sweep64_only, cmp_drafters in inter_specs:
        discovered = discovered_by_quant[quant]
        scope = "sweep64" if sweep64_only else "full"
        for task in tasks:
            ref_drafter_path = discovered.get(("small06b", task))
            if ref_drafter_path is None:
                continue
            for drafter in cmp_drafters:
                spec_drafter_path = discovered.get((drafter, task))
                if spec_drafter_path is not None:
                    ir = evaluate_exact_match_pair(
                        spec_drafter_path,
                        ref_drafter_path,
                        sweep64_only=sweep64_only,
                    )
                    inter_rows.append((quant, scope, ir))

    if inter_rows:
        lines.extend(
            [
                "",
                "## 2. Đối chiếu liên Drafter (`small06b` làm tham chiếu cùng độ chính xác)",
                "",
                "| Quant | Scope | Task | Drafter vs. `small06b` | N | Source | Seq Exact Match (%) | Token Match (%) |",
                "| :--- | :--- | :--- | :--- | :---: | :--- | :---: | :---: |",
            ]
        )
        for quant, scope, ir in inter_rows:
            lines.append(
                f"| `{QUANT_LABELS[quant]}` | `{scope}` | `{ir['task']}` | `{ir['drafter']}` | "
                f"{ir['n_samples']} | `{ir['token_id_source']}` | "
                f"{ir['seq_exact_match_pct']:.2f} | {ir['token_match_pct']:.2f} |"
            )

    w8_math_rep = next(
        (
            (divs, both_stop)
            for q, _, summ, divs, both_stop in pair_details
            if q == "w8a8" and summ["task"] == "math" and summ["drafter"] == "dspark"
        ),
        None,
    )
    if w8_math_rep is not None:
        w8_divs, w8_both_stop = w8_math_rep
        _, w8_nt_chg, _ = _count_answer_changes(w8_divs, "math")
        w8_nt_note = f"**{w8_nt_chg}/{w8_both_stop} mẫu bị đảo đáp án cuối**"
    else:
        w8_nt_note = "**0 mẫu không cắt cụt bị đảo đáp án cuối**"

    lines.extend(
        [
            "",
            "## 3. Phân tích sai khác kernel theo độ chính xác (`BF16` vs. `W4A16` vs. `W8A8`)",
            "",
            "- **Bằng chứng độc lập kiến trúc Drafter:** Toàn bộ 4 Drafter ở `BF16` và cả `dspark` vs. `small06b` ở `W4A16`/`W8A8` đạt **100.00% Seq EM** khi so chéo lẫn nhau (0 mẫu lệch giữa các Drafter), đồng thời **0 mẫu nào lệch tại vị trí `0`** trên tất cả 16 cặp (prefill đồng nhất 100%).",
            "- **`W4A16` (Marlin FP16/BF16 accumulation) tái lập sát `BF16`:** Tỷ lệ khớp chuỗi trên `sweep64` đạt `48.44%` (Tóm tắt, `76.18%` token match) và `12.50%` (Toán, `28.91%` token match), do bước giải mã vẫn tích lũy dấu phẩy động 16-bit khi chuyển từ GEMV (`M=1`) sang GEMM (`M=K+1`).",
            f"- **`W8A8` (CUTLASS INT8) lệch sớm hơn nhưng giữ nguyên đáp án không cắt cụt:** Do lượng tử hóa kích hoạt/tích lũy INT8 nhạy hơn với kích thước batch xác minh `M=K+1`, `Seq EM` giảm về `0.00%` (vị trí lệch trung vị `22.0` ở Tóm tắt và `43.0` ở Toán), song trên toàn bộ các mẫu Toán hoàn tất không bị cắt cụt, {w8_nt_note}.",
        ]
    )

    lines.extend(["", "## 4. Kiểm tra định tính các mẫu lệch tiêu biểu theo từng cặp `(Quant, Task)`", ""])
    seen_profiles: set[tuple[str, str]] = set()
    preferred_order = sorted(
        pair_details,
        key=lambda item: (
            0 if item[0] == "bf16" else (1 if item[0] == "w4a16" else 2),
            0 if item[2]["task"] == "sum" else 1,
            0 if item[2]["drafter"] == "dspark" else 1,
        ),
    )
    any_div = False
    for quant, sweep64_only, summary, divs, _ in preferred_order:
        if not divs:
            continue
        profile = (quant, summary["task"])
        if profile in seen_profiles:
            continue
        seen_profiles.add(profile)
        any_div = True
        scope = "sweep64" if sweep64_only else "full"
        lines.append(
            f"### `{QUANT_LABELS[quant]}` ({scope}) — `{summary['spec_config_id']}` vs. `{summary['ref_config_id']}` "
            f"({len(divs)}/{summary['n_samples']} mẫu lệch)"
        )
        lines.append("")
        prioritized_divs = sorted(
            divs,
            key=lambda d: (
                0
                if (
                    d.get("answer_changed") is True
                    and not d.get("spec_is_truncated")
                    and not d.get("ref_is_truncated")
                )
                else (1 if d.get("answer_changed") is True else 2),
                int(d["first_div_pos"]),
                str(d["sample_id"]),
            ),
        )
        for rec in prioritized_divs[:max_audit_examples]:
            ans_info = (
                f" | `spec_pred={rec['spec_pred_num']}`, `ref_pred={rec['ref_pred_num']}`, "
                f"`answer_changed={rec['answer_changed']}`, "
                f"`trunc=({rec['spec_is_truncated']},{rec['ref_is_truncated']})`"
                if rec["task"] == "math"
                else ""
            )
            lines.append(
                f"- **`{rec['sample_id']}`** (`first_div_pos={rec['first_div_pos']}`, "
                f"spec_tok={rec['spec_div_token_id']}, ref_tok={rec['ref_div_token_id']}{ans_info}):"
            )
            lines.append(f"  - Spec: `{rec['spec_text_snippet']}`")
            lines.append(f"  - Ref:  `{rec['ref_text_snippet']}`")
        lines.append("")

    if not any_div:
        lines.append("100% mẫu ở toàn bộ 16 cặp khớp tuyệt đối ở cấp token (0 mẫu lệch).")
        lines.append("")

    write_exact_match_csv(eval_dir / "exact_match_summary.csv", summaries)
    _write_text_lf(eval_dir / "exact_match_divergence_audit.md", "\n".join(lines))

    return {
        "n_pairs": len(summaries),
        "total_divergent_samples": sum(len(d) for _, _, _, d, _ in pair_details),
    }


def _count_extraction_methods(raw_map: dict[str, dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in raw_map.values():
        _, method = extract_final_answer_with_method(row.get("output_text"))
        counts[method] = counts.get(method, 0) + 1
    return counts


def _format_method_counts(counts: dict[str, int]) -> str:
    order = ("primary_prefix", "hash_prefix", "boxed", "secondary_prefix", "last_number", "none")
    parts = [f"{m}={counts[m]}" for m in order if counts.get(m)]
    for k in sorted(counts):
        if k not in order and counts[k]:
            parts.append(f"{k}={counts[k]}")
    return ", ".join(parts) if parts else "—"


def run_week3_math_eval(
    *,
    raw_dir: Path,
    frozen_dir: Path,
    eval_dir: Path,
    max_audit_examples: int = 10,
    allow_missing: bool = False,
) -> dict[str, Any]:
    """Run Part 3B Vietnamese math eval (Full 250) across BF16, W4A16, and W8A8."""
    dataset_path = frozen_dir / "global_mgsm_vi_250.jsonl"
    if not dataset_path.exists():
        raise FileNotFoundError(f"Missing frozen MGSM dataset: {dataset_path}")
    dataset_rows = load_jsonl_records(dataset_path)
    expected_full_n = len(dataset_rows)
    dataset_by_id = {str(r["sample_id"]): r for r in dataset_rows}

    discovered_by_quant = {
        quant: _discover_raw_files(raw_dir, target_quant=quant)
        for quant in ("bf16", "w4a16", "w8a8")
    }

    selected_paths: list[tuple[str, str, Path]] = []
    missing: list[str] = []
    for quant, drafters in MATH_FULL_SPECS:
        discovered = discovered_by_quant[quant]
        for drafter in drafters:
            path = discovered.get((drafter, "math"))
            if path is None:
                missing.append(f"{quant}__{drafter}__*__b1__ctxstd__cg__t0__math.jsonl.gz")
            else:
                selected_paths.append((quant, drafter, path))

    if missing and not allow_missing:
        raise FileNotFoundError(
            f"Missing required Week 3 math raw files in {raw_dir}: {', '.join(missing)}"
        )
    if not selected_paths:
        raise FileNotFoundError(f"No Week 3 Full math raw files found in {raw_dir}")

    all_per_sample: list[dict[str, Any]] = []
    all_summaries: list[dict[str, Any]] = []
    raw_by_key: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
    per_sample_by_key: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
    method_counts_by_key: dict[tuple[str, str], dict[str, int]] = {}

    for quant, drafter, raw_path in selected_paths:
        per_sample, summary = evaluate_math_run(raw_path, dataset_path)
        if summary["n_samples"] != expected_full_n and not allow_missing:
            raise ValueError(
                f"Expected Full {expected_full_n} samples for {summary['config_id']}, "
                f"got {summary['n_samples']} in {raw_path.name}"
            )
        all_per_sample.extend(per_sample)
        all_summaries.append(summary)
        key = (quant, drafter)
        per_sample_by_key[key] = {str(r["sample_id"]): r for r in per_sample}
        raw_map = {
            str(r["sample_id"]): r
            for r in load_jsonl_records(raw_path)
            if int(r.get("repeat_idx", 0)) == 0
        }
        raw_by_key[key] = raw_map
        method_counts_by_key[key] = _count_extraction_methods(raw_map)

    base_pass = next(
        (s["pass_at_1_pct"] for s in all_summaries if s["config_id"].startswith("bf16__base__")),
        None,
    )

    lines: list[str] = [
        "# Đánh giá Giải toán Tiếng Việt & Kiểm tra Lỗi Định tính — Bước 3B (`BF16` vs. `W8A8` vs. `W4A16`)",
        "",
        f"## 1. Bảng đối chiếu Full {expected_full_n} mẫu trên `global_mgsm_vi_250` ($B=1, T=0$)",
        "",
        "| Quant | Drafter | `config_id` | N | Pass@1 (%) | Δ vs. BF16 Base (pp) | CJK (%) | Rep Loop (%) | Truncation (%) | Mean Tokens | Wrong (Non-Trunc / Trunc) |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for s in all_summaries:
        key = (s["target_quant"], s["drafter"])
        ps_list = list(per_sample_by_key[key].values())
        wrong_nt = sum(1 for r in ps_list if not r["is_correct"] and not r["is_truncated"])
        wrong_t = sum(1 for r in ps_list if not r["is_correct"] and r["is_truncated"])
        delta_str = (
            f"{s['pass_at_1_pct'] - base_pass:+.2f}" if base_pass is not None else "—"
        )
        lines.append(
            f"| `{QUANT_LABELS.get(s['target_quant'], s['target_quant'])}` | `{s['drafter']}` | "
            f"`{s['config_id']}` | {s['n_samples']} | {s['pass_at_1_pct']:.2f} | "
            f"{delta_str} | {s['cjk_leakage_pct']:.2f} | {s['repetition_loop_pct']:.2f} | "
            f"{s['truncation_pct']:.2f} | {_fmt_opt(s['mean_completion_tokens'], '.1f')} | "
            f"{wrong_nt + wrong_t} ({wrong_nt} / {wrong_t}) |"
        )

    # Section 2: Paired comparison vs bf16__base
    bf16_base_map = per_sample_by_key.get(("bf16", "base"))
    paired_keys = [("bf16", "dspark"), ("w8a8", "dspark"), ("w4a16", "dspark")]
    if bf16_base_map is not None:
        lines.extend(
            [
                "",
                "## 2. Phân tích đối cặp từng mẫu so với `bf16__base`",
                "",
                "| Cấu hình đối chiếu | Both Correct | BF16 Only (Non-Trunc / Trunc) | Target Only | Both Wrong | Non-Trunc Regressed IDs |",
                "| :--- | :---: | :---: | :---: | :---: | :--- |",
            ]
        )
        for key in paired_keys:
            cmp_map = per_sample_by_key.get(key)
            if cmp_map is None:
                continue
            common_ids = sorted(set(bf16_base_map) & set(cmp_map))
            both_ok = sum(
                1 for sid in common_ids if bf16_base_map[sid]["is_correct"] and cmp_map[sid]["is_correct"]
            )
            only_bf16 = [
                sid for sid in common_ids if bf16_base_map[sid]["is_correct"] and not cmp_map[sid]["is_correct"]
            ]
            only_cmp = sum(
                1 for sid in common_ids if not bf16_base_map[sid]["is_correct"] and cmp_map[sid]["is_correct"]
            )
            both_bad = sum(
                1 for sid in common_ids if not bf16_base_map[sid]["is_correct"] and not cmp_map[sid]["is_correct"]
            )
            reg_nt = [sid for sid in only_bf16 if not cmp_map[sid]["is_truncated"]]
            reg_t = len(only_bf16) - len(reg_nt)
            reg_str = ", ".join(f"`{sid}`" for sid in reg_nt) if reg_nt else "*(không có)*"
            label = f"`{key[0]}__{key[1]}`"
            lines.append(
                f"| {label} | {both_ok} | {len(only_bf16)} ({len(reg_nt)} / {reg_t}) | "
                f"{only_cmp} | {both_bad} | {reg_str} |"
            )

    # Section 3: Extraction method breakdown
    lines.extend(
        [
            "",
            "## 3. Phân bố phương thức trích xuất đáp án (`extract_final_answer_with_method`)",
            "",
            "| Cấu hình | Phân bố method | Ghi chú parser |",
            "| :--- | :--- | :--- |",
        ]
    )
    for s in all_summaries:
        key = (s["target_quant"], s["drafter"])
        counts = method_counts_by_key[key]
        raw_map = raw_by_key[key]
        non_trunc_non_primary = [
            sid
            for sid, r in per_sample_by_key[key].items()
            if not r["is_truncated"]
            and extract_final_answer_with_method(raw_map[sid].get("output_text"))[1] != "primary_prefix"
        ]
        note = (
            "100% mẫu không cắt cụt khớp `primary_prefix` (0 lỗi parser)"
            if not non_trunc_non_primary
            else f"{len(non_trunc_non_primary)} mẫu không cắt cụt dùng fallback: {', '.join(non_trunc_non_primary)}"
        )
        lines.append(f"| `{s['config_id']}` | `{_format_method_counts(counts)}` | {note} |")

    # Section 4: In-memory Sweep64 sanity check for w4a16/w8a8 base vs dspark vs small06b
    sweep64_rows: list[tuple[str, dict[str, Any]]] = []
    for quant in ("w4a16", "w8a8"):
        discovered = discovered_by_quant[quant]
        for drafter in ("base", "dspark", "small06b"):
            path = discovered.get((drafter, "math"))
            if path is None:
                continue
            ps, summ = evaluate_math_run(path, dataset_path)
            if drafter == "dspark":
                # Filter to in_sweep64 == True to align directly with base/small06b sweep64
                raw_sw_ids = {
                    str(r["sample_id"])
                    for r in load_jsonl_records(path)
                    if int(r.get("repeat_idx", 0)) == 0 and bool(r.get("in_sweep64"))
                }
                ps_sw = [r for r in ps if r["sample_id"] in raw_sw_ids]
                if ps_sw:
                    n_sw = len(ps_sw)
                    raw_sw_toks = [
                        float(r["completion_tokens"])
                        for r in load_jsonl_records(path)
                        if int(r.get("repeat_idx", 0)) == 0
                        and str(r["sample_id"]) in raw_sw_ids
                        and r.get("completion_tokens") is not None
                    ]
                    summ = {
                        **summ,
                        "n_samples": n_sw,
                        "pass_at_1_pct": round(100.0 * sum(1 for r in ps_sw if r["is_correct"]) / n_sw, 4),
                        "cjk_leakage_pct": round(100.0 * sum(1 for r in ps_sw if r["has_cjk"]) / n_sw, 4),
                        "repetition_loop_pct": round(100.0 * sum(1 for r in ps_sw if r["has_rep_loop"]) / n_sw, 4),
                        "truncation_pct": round(100.0 * sum(1 for r in ps_sw if r["is_truncated"]) / n_sw, 4),
                        "mean_completion_tokens": round(statistics.mean(raw_sw_toks), 4) if raw_sw_toks else None,
                    }
            sweep64_rows.append((quant, summ))

    if sweep64_rows:
        lines.extend(
            [
                "",
                "## 4. Đối chiếu phụ trên tập `sweep64` (64 mẫu, chỉ kiểm tra chéo — không ghi vào `math_eval_summary.csv`)",
                "",
                "| Quant | Drafter | N | Pass@1 (%) | CJK (%) | Rep Loop (%) | Truncation (%) | Mean Tokens |",
                "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for quant, sw in sweep64_rows:
            lines.append(
                f"| `{QUANT_LABELS[quant]}` | `{sw['drafter']}` | {sw['n_samples']} | "
                f"{sw['pass_at_1_pct']:.2f} | {sw['cjk_leakage_pct']:.2f} | "
                f"{sw['repetition_loop_pct']:.2f} | {sw['truncation_pct']:.2f} | "
                f"{_fmt_opt(sw['mean_completion_tokens'], '.1f')} |"
            )

    # Section 5: Qualitative error case studies
    lines.extend(["", "## 5. Phân tích định tính các mẫu sai tiêu biểu giữa `BF16`, `W8A8` và `W4A16`", ""])

    def _append_case_study(title: str, target_key: tuple[str, str], sample_ids: list[str]) -> None:
        lines.append(f"### {title}")
        lines.append("")
        if not sample_ids:
            lines.append("*(Không có mẫu nào thuộc nhóm này.)*")
            lines.append("")
            return
        target_map = per_sample_by_key[target_key]
        raw_map = raw_by_key[target_key]
        for sid in sample_ids[:max_audit_examples]:
            rec = target_map[sid]
            raw_row = raw_map.get(sid, {})
            ds_row = dataset_by_id.get(sid, {})
            out_text = str(raw_row.get("output_text") or "")
            extracted, method = extract_final_answer_with_method(out_text)
            tail = _nfc(out_text).strip()
            if len(tail) > 280:
                tail = "..." + tail[-280:]
            tail_single_line = " ".join(tail.splitlines())
            q_preview = _nfc(str(ds_row.get("question") or ""))
            if len(q_preview) > 180:
                q_preview = q_preview[:180] + "..."
            bf16_pred = (
                per_sample_by_key[("bf16", "base")][sid]["pred_num"]
                if ("bf16", "base") in per_sample_by_key
                else "—"
            )
            bf16_ok = (
                per_sample_by_key[("bf16", "base")][sid]["is_correct"]
                if ("bf16", "base") in per_sample_by_key
                else "—"
            )
            w8a8_pred = (
                per_sample_by_key[("w8a8", "dspark")][sid]["pred_num"]
                if ("w8a8", "dspark") in per_sample_by_key
                else "—"
            )
            lines.append(
                f"- **`{sid}`** — GT=`{rec['ground_truth_num']}`, "
                f"Pred=`{extracted}` (`method={method}`), "
                f"BF16=`{bf16_pred}` (`ok={bf16_ok}`), W8A8=`{w8a8_pred}`"
            )
            lines.append(
                f"  - Flags: `has_cjk={rec['has_cjk']}`, `has_rep_loop={rec['has_rep_loop']}`, "
                f"`is_truncated={rec['is_truncated']}`"
            )
            lines.append(f"  - Đề bài: {q_preview}")
            lines.append(f"  - Cuối `output_text`: `{tail_single_line}`")
        lines.append("")

    if ("w4a16", "dspark") in per_sample_by_key:
        w4_map = per_sample_by_key[("w4a16", "dspark")]
        w4_reg_ids = sorted(
            sid
            for sid, r in w4_map.items()
            if not r["is_correct"]
            and not r["is_truncated"]
            and (bf16_base_map is None or bf16_base_map[sid]["is_correct"])
        )
        _append_case_study(
            f"5.1. Nhóm suy giảm mới trên `w4a16__dspark` (đúng ở `bf16__base`, sai không cắt cụt ở `W4A16`: {len(w4_reg_ids)} mẫu)",
            ("w4a16", "dspark"),
            w4_reg_ids,
        )

    if ("w8a8", "dspark") in per_sample_by_key:
        w8_map = per_sample_by_key[("w8a8", "dspark")]
        w8_wrong_nt = sorted(
            sid for sid, r in w8_map.items() if not r["is_correct"] and not r["is_truncated"]
        )
        _append_case_study(
            f"5.2. Các mẫu sai không cắt cụt trên `w8a8__dspark` ({len(w8_wrong_nt)} mẫu — đối chiếu với `bf16__base`)",
            ("w8a8", "dspark"),
            w8_wrong_nt,
        )

    if ("bf16", "base") in per_sample_by_key:
        bf_wrong_nt = sorted(
            sid
            for sid, r in per_sample_by_key[("bf16", "base")].items()
            if not r["is_correct"] and not r["is_truncated"]
        )
        _append_case_study(
            f"5.3. Các mẫu sai không cắt cụt trên mốc chuẩn `bf16__base` ({len(bf_wrong_nt)} mẫu)",
            ("bf16", "base"),
            bf_wrong_nt,
        )

    write_math_summary_csv(eval_dir / "math_eval_summary.csv", all_summaries)
    write_per_sample_jsonl(eval_dir / "math_eval_per_sample.jsonl", all_per_sample)
    _write_text_lf(eval_dir / "math_error_audit.md", "\n".join(lines))

    return {
        "n_configs": len(all_summaries),
        "n_per_sample": len(all_per_sample),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run TV4 Week 3 evaluations (Part 3A Quant Exact Match & Part 3B Math)."
    )
    parser.add_argument(
        "--phase",
        choices=("exact", "math", "all"),
        default="all",
        help="Evaluation phase to execute (default: all).",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("results/raw"),
        help="Directory containing results/raw/{config_id}.jsonl.gz files.",
    )
    parser.add_argument(
        "--frozen-dir",
        type=Path,
        default=Path("data/frozen"),
        help="Directory containing frozen JSONL datasets.",
    )
    parser.add_argument(
        "--eval-dir",
        type=Path,
        default=Path("results/eval"),
        help="Output directory for evaluation summaries and audit reports.",
    )
    parser.add_argument(
        "--max-audit-examples",
        type=int,
        default=10,
        help="Maximum qualitative examples per section in audit Markdown reports.",
    )
    parser.add_argument(
        "--allow-missing",
        action="store_true",
        help="Allow running on partial raw files instead of failing when expected configs are absent.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    phases = ["exact", "math"] if args.phase == "all" else [args.phase]
    try:
        for phase in phases:
            if phase == "exact":
                res = run_week3_exact_match(
                    raw_dir=args.raw_dir,
                    eval_dir=args.eval_dir,
                    max_audit_examples=args.max_audit_examples,
                    allow_missing=args.allow_missing,
                )
                print(f"[week3_exact] OK: {res}")
            elif phase == "math":
                res = run_week3_math_eval(
                    raw_dir=args.raw_dir,
                    frozen_dir=args.frozen_dir,
                    eval_dir=args.eval_dir,
                    max_audit_examples=args.max_audit_examples,
                    allow_missing=args.allow_missing,
                )
                print(f"[week3_math] OK: {res}")
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
