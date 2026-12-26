"""Turnkey Week 2 evaluation & qualitative audit orchestrator for TV4.

Supports evaluating Turn 1 GPU raw outputs (`results/raw/*.jsonl.gz`) across:
  - `pilot`: Pilot Thinking 50-sample comparison (`pilot_math_think` vs `pilot_math_nothink`)
  - `step1_exact`: Part 3A lossless token-level exact match (8 pairs: 4 BF16 drafters x 2 tasks)
  - `step1_math`: Part 3B Vietnamese math evaluation + cross-drafter & manual error audit
  - `step1`: `step1_exact` + `step1_math`
  - `all`: `pilot` + `step1_exact` + `step1_math`

All outputs strictly conform to `docs/SCHEMA_CONTRACT.md` (UTF-8, LF, Unicode NFC).
"""

from __future__ import annotations

import argparse
import statistics
import sys
import unicodedata
from pathlib import Path
from typing import Any

from eval_nlp.exact_match.exact_match import (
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
    parse_config_id,
    write_per_sample_jsonl,
)
from eval_nlp.math_eval.math_eval import (
    write_summary_csv as write_math_summary_csv,
)

DRAFTER_ORDER: tuple[str, ...] = ("base", "small06b", "eagle3", "dflash", "dspark")
SPEC_DRAFTER_ORDER: tuple[str, ...] = ("small06b", "eagle3", "dflash", "dspark")
CANONICAL_K_MODE: dict[str, str] = {
    "base": "k0",
    "small06b": "k5",
    "eagle3": "k5",
    "dflash": "k7",
    "dspark": "k7",
}
K_MODE_PRIORITY: dict[str, int] = {"k0": 0, "k7": 1, "k6": 2, "k5": 3, "k3": 4, "adapt": 5}


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def _write_text_lf(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    normalized = _nfc(content).replace("\r\n", "\n").replace("\r", "\n")
    with path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(normalized)


def _stem_from_raw_path(path: Path) -> str:
    name = path.name
    for suffix in (".jsonl.gz", ".jsonl"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return path.stem


def _discover_raw_files(
    raw_dir: Path,
    *,
    target_quant: str = "bf16",
    batch: str = "b1",
    ctx: str = "ctxstd",
    cg: str = "cg",
    temp: str = "t0",
) -> dict[tuple[str, str], Path]:
    """Map `(drafter, task)` to the highest-priority matching `.jsonl.gz` in `raw_dir`."""
    candidates: dict[tuple[str, str], list[tuple[int, str, Path]]] = {}
    if not raw_dir.exists():
        return {}

    for path in sorted(raw_dir.glob("*.jsonl.gz")):
        stem = _stem_from_raw_path(path)
        try:
            meta = parse_config_id(stem)
        except ValueError:
            continue
        if (
            meta["target_quant"] != target_quant
            or meta["batch"] != batch
            or meta["ctx"] != ctx
            or meta["cg"] != cg
            or meta["temp"] != temp
        ):
            continue
        key = (meta["drafter"], meta["task"])
        prio = (
            -1
            if meta["k_mode"] == CANONICAL_K_MODE.get(meta["drafter"])
            else K_MODE_PRIORITY.get(meta["k_mode"], 99)
        )
        candidates.setdefault(key, []).append((prio, stem, path))

    selected: dict[tuple[str, str], Path] = {}
    for key, entries in candidates.items():
        entries.sort(key=lambda x: (x[0], x[1]))
        selected[key] = entries[0][2]
    return selected


def _compute_spec_means(raw_path: Path) -> tuple[float | None, float | None]:
    """Compute mean `tau` (`mean_acceptance_length`) and `alpha` (`acceptance_rate`)."""
    rows = [r for r in load_jsonl_records(raw_path) if int(r.get("repeat_idx", 0)) == 0]
    taus = [
        float(r["mean_acceptance_length"])
        for r in rows
        if r.get("mean_acceptance_length") is not None
    ]
    alphas = [float(r["acceptance_rate"]) for r in rows if r.get("acceptance_rate") is not None]
    mean_tau = round(statistics.mean(taus), 4) if taus else None
    mean_alpha = round(statistics.mean(alphas), 4) if alphas else None
    return mean_tau, mean_alpha


def _fmt_opt(val: float | None, fmt: str = ".2f") -> str:
    if val is None:
        return "—"
    return format(val, fmt)


def _recommend_enable_thinking(
    paired_comparisons: list[dict[str, Any]],
) -> tuple[bool, str]:
    """Determine `enable_thinking` recommendation deterministically from paired metrics."""
    if not paired_comparisons:
        return (
            False,
            "Không có cặp think/nothink đồng bộ để đối chiếu; giữ mặc định `enable_thinking: false`.",
        )

    avg_delta_pass = statistics.mean(c["delta_pass_pp"] for c in paired_comparisons)
    avg_delta_trunc = statistics.mean(c["delta_trunc_pp"] for c in paired_comparisons)
    tau_deltas = [c["delta_tau"] for c in paired_comparisons if c["delta_tau"] is not None]
    avg_delta_tau = statistics.mean(tau_deltas) if tau_deltas else None

    reasons: list[str] = []
    if avg_delta_trunc >= 5.0:
        reasons.append(
            f"thinking làm tăng tỷ lệ cắt cụt trung bình +{avg_delta_trunc:.2f} điểm %"
        )
    if avg_delta_pass < 0.0:
        reasons.append(
            f"thinking làm giảm Pass@1 trung bình {avg_delta_pass:+.2f} điểm %"
        )
    if avg_delta_tau is not None and avg_delta_tau <= -0.25 and avg_delta_pass < 4.0:
        reasons.append(
            f"thinking làm giảm độ dài chấp nhận τ trung bình {avg_delta_tau:+.2f} "
            f"trong khi Pass@1 chỉ đổi {avg_delta_pass:+.2f} điểm %"
        )

    if reasons:
        detail = "; ".join(reasons)
        return (
            False,
            (
                f"Đề xuất chốt **`enable_thinking: false`** (dùng `math_cot.yaml`, `max_tokens=1024`) "
                f"vì {detail}."
            ),
        )

    tau_note = (
        f", chênh lệch τ trung bình {avg_delta_tau:+.2f}" if avg_delta_tau is not None else ""
    )
    return (
        True,
        (
            f"Đề xuất chốt **`enable_thinking: true`** (dùng `math_thinking.yaml`, `max_tokens=2048`) "
            f"vì Pass@1 trung bình đổi {avg_delta_pass:+.2f} điểm %, chênh lệch cắt cụt "
            f"{avg_delta_trunc:+.2f} điểm %{tau_note}."
        ),
    )


def run_pilot_thinking_eval(
    *,
    raw_dir: Path,
    frozen_dir: Path,
    eval_dir: Path,
    allow_missing: bool = False,
) -> dict[str, Any]:
    """Evaluate Pilot Thinking (`pilot_math_think` vs `pilot_math_nothink`) on 50 samples."""
    dataset_path = frozen_dir / "pilot_vigsm8k_50.jsonl"
    if not dataset_path.exists():
        raise FileNotFoundError(f"Missing frozen pilot dataset: {dataset_path}")

    discovered = _discover_raw_files(raw_dir)
    tasks = ("pilot_math_think", "pilot_math_nothink")

    drafters_present = [
        d for d in DRAFTER_ORDER if any((d, t) in discovered for t in tasks)
    ]
    if not drafters_present:
        raise FileNotFoundError(
            f"No pilot_math_think / pilot_math_nothink raw files found in {raw_dir}"
        )

    missing_half: list[str] = []
    for d in drafters_present:
        for t in tasks:
            if (d, t) not in discovered:
                missing_half.append(f"bf16__{d}__*__b1__ctxstd__cg__t0__{t}.jsonl.gz")
    if missing_half and not allow_missing:
        raise FileNotFoundError(
            f"Incomplete pilot think/nothink pairs in {raw_dir}: {', '.join(missing_half)}"
        )

    all_per_sample: list[dict[str, Any]] = []
    all_summaries: list[dict[str, Any]] = []
    by_drafter_task: dict[tuple[str, str], dict[str, Any]] = {}

    for drafter in drafters_present:
        for task in tasks:
            raw_path = discovered.get((drafter, task))
            if raw_path is None:
                continue
            per_sample, summary = evaluate_math_run(raw_path, dataset_path)
            mean_tau, mean_alpha = _compute_spec_means(raw_path)
            enriched_summary = {
                **summary,
                "task": task,
                "mean_tau": mean_tau,
                "mean_alpha": mean_alpha,
                "per_sample_by_id": {r["sample_id"]: r for r in per_sample},
            }
            all_per_sample.extend(per_sample)
            all_summaries.append(summary)
            by_drafter_task[(drafter, task)] = enriched_summary

    paired_comparisons: list[dict[str, Any]] = []
    for drafter in drafters_present:
        think_res = by_drafter_task.get((drafter, "pilot_math_think"))
        nothink_res = by_drafter_task.get((drafter, "pilot_math_nothink"))
        if think_res is None or nothink_res is None:
            continue
        t_map = think_res["per_sample_by_id"]
        n_map = nothink_res["per_sample_by_id"]
        common_ids = sorted(set(t_map.keys()) & set(n_map.keys()))
        both_correct = sum(
            1 for sid in common_ids if t_map[sid]["is_correct"] and n_map[sid]["is_correct"]
        )
        think_only = sum(
            1 for sid in common_ids if t_map[sid]["is_correct"] and not n_map[sid]["is_correct"]
        )
        nothink_only = sum(
            1 for sid in common_ids if not t_map[sid]["is_correct"] and n_map[sid]["is_correct"]
        )
        both_wrong = sum(
            1
            for sid in common_ids
            if not t_map[sid]["is_correct"] and not n_map[sid]["is_correct"]
        )
        delta_tau = (
            round(think_res["mean_tau"] - nothink_res["mean_tau"], 4)
            if think_res["mean_tau"] is not None and nothink_res["mean_tau"] is not None
            else None
        )
        paired_comparisons.append(
            {
                "drafter": drafter,
                "n_paired": len(common_ids),
                "both_correct": both_correct,
                "think_only_correct": think_only,
                "nothink_only_correct": nothink_only,
                "both_wrong": both_wrong,
                "delta_pass_pp": round(
                    think_res["pass_at_1_pct"] - nothink_res["pass_at_1_pct"], 4
                ),
                "delta_trunc_pp": round(
                    think_res["truncation_pct"] - nothink_res["truncation_pct"], 4
                ),
                "delta_tau": delta_tau,
            }
        )

    rec_enable_thinking, rec_text = _recommend_enable_thinking(paired_comparisons)

    lines: list[str] = [
        "# Báo cáo Đối chiếu Pilot Thinking (50 mẫu `pilot_vigsm8k_50`)",
        "",
        "## 1. Bảng tổng hợp `pilot_math_think` vs. `pilot_math_nothink`",
        "",
        "| Drafter | Mode (`task`) | N | Pass@1 (%) | Truncation (%) | CJK (%) | Rep Loop (%) | Mean Tokens | Mean τ | Mean α |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for drafter in drafters_present:
        for task in tasks:
            item = by_drafter_task.get((drafter, task))
            if item is None:
                continue
            lines.append(
                f"| `{drafter}` | `{task}` | {item['n_samples']} | "
                f"{item['pass_at_1_pct']:.2f} | {item['truncation_pct']:.2f} | "
                f"{item['cjk_leakage_pct']:.2f} | {item['repetition_loop_pct']:.2f} | "
                f"{_fmt_opt(item['mean_completion_tokens'], '.1f')} | "
                f"{_fmt_opt(item['mean_tau'], '.2f')} | {_fmt_opt(item['mean_alpha'], '.3f')} |"
            )

    if paired_comparisons:
        lines.extend(
            [
                "",
                "## 2. Phân tích đối cặp từng mẫu (Paired Sample Comparison)",
                "",
                "| Drafter | N | Both Correct | Think Only | Non-Think Only | Both Wrong | Δ Pass@1 (pp) | Δ Trunc (pp) | Δ τ |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for comp in paired_comparisons:
            lines.append(
                f"| `{comp['drafter']}` | {comp['n_paired']} | {comp['both_correct']} | "
                f"{comp['think_only_correct']} | {comp['nothink_only_correct']} | "
                f"{comp['both_wrong']} | {comp['delta_pass_pp']:+.2f} | "
                f"{comp['delta_trunc_pp']:+.2f} | {_fmt_opt(comp['delta_tau'], '+.2f')} |"
            )

    lines.extend(["", "## 3. Kết luận & Đề xuất chốt `enable_thinking`", "", f"- {rec_text}", ""])

    write_math_summary_csv(eval_dir / "pilot_thinking_summary.csv", all_summaries)
    write_per_sample_jsonl(eval_dir / "pilot_thinking_per_sample.jsonl", all_per_sample)
    _write_text_lf(eval_dir / "pilot_thinking_report.md", "\n".join(lines))

    return {
        "n_runs": len(all_summaries),
        "recommended_enable_thinking": rec_enable_thinking,
        "paired_comparisons": paired_comparisons,
    }


def run_step1_exact_match(
    *,
    raw_dir: Path,
    eval_dir: Path,
    max_audit_examples: int = 10,
    allow_missing: bool = False,
) -> dict[str, Any]:
    """Run Part 3A lossless exact match across the 8 BF16 pairs (4 drafters x 2 tasks)."""
    discovered = _discover_raw_files(raw_dir)
    tasks = ("sum", "math")

    pairs: list[tuple[str, str, Path, Path]] = []
    missing: list[str] = []
    for task in tasks:
        ref_path = discovered.get(("base", task))
        if ref_path is None:
            missing.append(f"bf16__base__k0__b1__ctxstd__cg__t0__{task}.jsonl.gz")
            continue
        for drafter in SPEC_DRAFTER_ORDER:
            spec_path = discovered.get((drafter, task))
            if spec_path is None:
                missing.append(f"bf16__{drafter}__*__b1__ctxstd__cg__t0__{task}.jsonl.gz")
                continue
            pairs.append((task, drafter, spec_path, ref_path))

    if missing and not allow_missing:
        raise FileNotFoundError(
            f"Missing required Step 1 Part 3A raw files in {raw_dir}: {', '.join(missing)}"
        )
    if not pairs:
        raise FileNotFoundError(f"No valid Step 1 Part 3A (spec, base) pairs found in {raw_dir}")

    summaries: list[dict[str, Any]] = []
    divergences_by_pair: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []
    for _, _, spec_path, ref_path in pairs:
        summary, divs = evaluate_exact_match_pair_detailed(spec_path, ref_path)
        summaries.append(summary)
        divergences_by_pair.append((summary, divs))

    lines: list[str] = [
        "# Kiểm chứng Bảo toàn Lossless — Phần 3A (Step 1, BF16, B=1, T=0)",
        "",
        "## 1. Tổng hợp 8 cặp so khớp vs. `bf16__base`",
        "",
        "| Task | Drafter | N | Source | Seq Exact Match (%) | Token Match (%) | Mean 1st Div Pos | Median 1st Div Pos | Divergent Samples | Answer-Changing Divs (Non-Trunc / Trunc) |",
        "| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for summary, divs in divergences_by_pair:
        if summary["task"] == "math":
            ans_changed = [d for d in divs if d.get("answer_changed") is True]
            non_trunc_changed = sum(
                1
                for d in ans_changed
                if not d.get("spec_is_truncated") and not d.get("ref_is_truncated")
            )
            trunc_changed = len(ans_changed) - non_trunc_changed
            ans_changed_str = f"{len(ans_changed)} ({non_trunc_changed} / {trunc_changed})"
        else:
            ans_changed_str = "N/A"
        lines.append(
            f"| `{summary['task']}` | `{summary['drafter']}` | {summary['n_samples']} | "
            f"`{summary['token_id_source']}` | {summary['seq_exact_match_pct']:.2f} | "
            f"{summary['token_match_pct']:.2f} | {_fmt_opt(summary['mean_first_div_pos'], '.2f')} | "
            f"{_fmt_opt(summary['median_first_div_pos'], '.2f')} | {len(divs)} | {ans_changed_str} |"
        )

    # Inter-drafter token identity check (all other drafters vs small06b)
    inter_rows: list[dict[str, Any]] = []
    for task in tasks:
        ref_drafter_path = discovered.get(("small06b", task))
        if ref_drafter_path is None:
            continue
        for drafter in ("eagle3", "dflash", "dspark"):
            spec_drafter_path = discovered.get((drafter, task))
            if spec_drafter_path is not None:
                inter_rows.append(evaluate_exact_match_pair(spec_drafter_path, ref_drafter_path))
    if inter_rows:
        lines.extend(
            [
                "",
                "## 2. Đối chiếu liên Drafter (`eagle3` / `dflash` / `dspark` vs. `small06b`)",
                "",
                "| Task | Drafter vs. `small06b` | N | Source | Seq Exact Match (%) | Token Match (%) |",
                "| :--- | :--- | :---: | :--- | :---: | :---: |",
            ]
        )
        for ir in inter_rows:
            lines.append(
                f"| `{ir['task']}` | `{ir['drafter']}` | {ir['n_samples']} | "
                f"`{ir['token_id_source']}` | {ir['seq_exact_match_pct']:.2f} | "
                f"{ir['token_match_pct']:.2f} |"
            )

    lines.extend(["", "## 3. Kiểm tra định tính các mẫu lệch tiêu biểu", ""])
    any_div = False
    for summary, divs in divergences_by_pair:
        if not divs:
            continue
        any_div = True
        lines.append(
            f"### `{summary['spec_config_id']}` vs. `{summary['ref_config_id']}` "
            f"({len(divs)} mẫu lệch)"
        )
        lines.append("")
        for rec in divs[:max_audit_examples]:
            ans_info = (
                f" | `spec_pred={rec['spec_pred_num']}`, `ref_pred={rec['ref_pred_num']}`, "
                f"`answer_changed={rec['answer_changed']}`"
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
        lines.append("100% mẫu ở toàn bộ 8 cặp khớp tuyệt đối ở cấp token (0 mẫu lệch).")
        lines.append("")

    write_exact_match_csv(eval_dir / "exact_match_summary.csv", summaries)
    _write_text_lf(eval_dir / "exact_match_divergence_audit.md", "\n".join(lines))

    return {
        "n_pairs": len(summaries),
        "total_divergent_samples": sum(len(d) for _, d in divergences_by_pair),
    }


def run_step1_math_eval(
    *,
    raw_dir: Path,
    frozen_dir: Path,
    eval_dir: Path,
    max_audit_examples: int = 10,
    allow_missing: bool = False,
) -> dict[str, Any]:
    """Run Part 3B Vietnamese math eval (250 samples) and build manual error audit."""
    dataset_path = frozen_dir / "global_mgsm_vi_250.jsonl"
    if not dataset_path.exists():
        raise FileNotFoundError(f"Missing frozen MGSM dataset: {dataset_path}")

    discovered = _discover_raw_files(raw_dir)
    selected_paths: list[tuple[str, Path]] = []
    missing: list[str] = []
    for drafter in DRAFTER_ORDER:
        path = discovered.get((drafter, "math"))
        if path is None:
            missing.append(f"bf16__{drafter}__*__b1__ctxstd__cg__t0__math.jsonl.gz")
        else:
            selected_paths.append((drafter, path))

    if missing and not allow_missing:
        raise FileNotFoundError(
            f"Missing required Step 1 math raw files in {raw_dir}: {', '.join(missing)}"
        )
    if not selected_paths:
        raise FileNotFoundError(f"No Step 1 BF16 math raw files found in {raw_dir}")

    dataset_by_id = {
        str(r["sample_id"]): r for r in load_jsonl_records(dataset_path)
    }

    all_per_sample: list[dict[str, Any]] = []
    all_summaries: list[dict[str, Any]] = []
    raw_by_drafter: dict[str, dict[str, dict[str, Any]]] = {}
    per_sample_by_drafter: dict[str, list[dict[str, Any]]] = {}

    for drafter, raw_path in selected_paths:
        per_sample, summary = evaluate_math_run(raw_path, dataset_path)
        all_per_sample.extend(per_sample)
        all_summaries.append(summary)
        per_sample_by_drafter[drafter] = per_sample
        raw_by_drafter[drafter] = {
            str(r["sample_id"]): r
            for r in load_jsonl_records(raw_path)
            if int(r.get("repeat_idx", 0)) == 0
        }

    lines: list[str] = [
        "# Đánh giá Giải toán Tiếng Việt & Kiểm tra Lỗi Thủ công (Step 1, BF16, B=1, T=0)",
        "",
        "## 1. Bảng đối chiếu 5 cấu hình BF16 trên `global_mgsm_vi_250`",
        "",
        "| Drafter | `config_id` | N | Pass@1 (%) | CJK (%) | Rep Loop (%) | Truncation (%) | Mean Tokens |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for s in all_summaries:
        lines.append(
            f"| `{s['drafter']}` | `{s['config_id']}` | {s['n_samples']} | "
            f"{s['pass_at_1_pct']:.2f} | {s['cjk_leakage_pct']:.2f} | "
            f"{s['repetition_loop_pct']:.2f} | {s['truncation_pct']:.2f} | "
            f"{_fmt_opt(s['mean_completion_tokens'], '.1f')} |"
        )

    audit_drafter = "base" if "base" in per_sample_by_drafter else selected_paths[0][0]
    wrong_samples = sorted(
        (rec for rec in per_sample_by_drafter[audit_drafter] if not rec["is_correct"]),
        key=lambda rec: (bool(rec["is_truncated"]), str(rec["sample_id"])),
    )
    n_trunc_wrong = sum(1 for rec in wrong_samples if rec["is_truncated"])
    n_nontrunc_wrong = len(wrong_samples) - n_trunc_wrong
    lines.extend(
        [
            "",
            (
                f"## 2. Rà soát thủ công mẫu bị chấm sai (`bf16__{audit_drafter}`, "
                f"tổng {len(wrong_samples)} mẫu sai, hiển thị tối đa {max_audit_examples}) "
                f"— `non-trunc={n_nontrunc_wrong}`, `trunc={n_trunc_wrong}`"
            ),
            "",
        ]
    )

    if not wrong_samples:
        lines.append("Không có mẫu sai nào trong cấu hình đối chứng.")
    else:
        raw_map = raw_by_drafter[audit_drafter]
        for rec in wrong_samples[:max_audit_examples]:
            sid = rec["sample_id"]
            raw_row = raw_map.get(sid, {})
            ds_row = dataset_by_id.get(sid, {})
            out_text = str(raw_row.get("output_text") or "")
            extracted, method = extract_final_answer_with_method(out_text)
            tail = _nfc(out_text).strip()
            if len(tail) > 300:
                tail = "..." + tail[-300:]
            tail_single_line = " ".join(tail.splitlines())
            question_preview = _nfc(str(ds_row.get("question") or ""))
            if len(question_preview) > 180:
                question_preview = question_preview[:180] + "..."
            lines.append(
                f"### `{sid}` — GT=`{rec['ground_truth_num']}`, "
                f"Pred=`{extracted}` (`method={method}`)"
            )
            lines.append(
                f"- Flags: `has_cjk={rec['has_cjk']}`, "
                f"`has_rep_loop={rec['has_rep_loop']}`, "
                f"`is_truncated={rec['is_truncated']}`"
            )
            lines.append(f"- Đề bài: {question_preview}")
            lines.append(f"- Cuối `output_text`: `{tail_single_line}`")
            lines.append("")

    write_math_summary_csv(eval_dir / "math_eval_summary.csv", all_summaries)
    write_per_sample_jsonl(eval_dir / "math_eval_per_sample.jsonl", all_per_sample)
    _write_text_lf(eval_dir / "math_error_audit.md", "\n".join(lines))

    return {
        "n_configs": len(all_summaries),
        "audit_drafter": audit_drafter,
        "n_wrong_audit_drafter": len(wrong_samples),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run TV4 Week 2 evaluations (Pilot Thinking, Step 1 Part 3A & 3B)."
    )
    parser.add_argument(
        "--phase",
        choices=("pilot", "step1_exact", "step1_math", "step1", "all"),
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

    phases: list[str]
    if args.phase == "all":
        phases = ["pilot", "step1_exact", "step1_math"]
    elif args.phase == "step1":
        phases = ["step1_exact", "step1_math"]
    else:
        phases = [args.phase]

    try:
        for phase in phases:
            if phase == "pilot":
                res = run_pilot_thinking_eval(
                    raw_dir=args.raw_dir,
                    frozen_dir=args.frozen_dir,
                    eval_dir=args.eval_dir,
                    allow_missing=args.allow_missing,
                )
                print(f"[pilot] OK: {res}")
            elif phase == "step1_exact":
                res = run_step1_exact_match(
                    raw_dir=args.raw_dir,
                    eval_dir=args.eval_dir,
                    max_audit_examples=args.max_audit_examples,
                    allow_missing=args.allow_missing,
                )
                print(f"[step1_exact] OK: {res}")
            elif phase == "step1_math":
                res = run_step1_math_eval(
                    raw_dir=args.raw_dir,
                    frozen_dir=args.frozen_dir,
                    eval_dir=args.eval_dir,
                    max_audit_examples=args.max_audit_examples,
                    allow_missing=args.allow_missing,
                )
                print(f"[step1_math] OK: {res}")
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
