"""Tiện ích tải mẫu đóng băng, lắp prompt chuẩn và tổng hợp file cho demo_app."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any

try:
    import yaml
except ImportError:
    yaml = None  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parent.parent
PROMPTS_DIR = REPO_ROOT / "configs" / "prompts"
FROZEN_DIR = REPO_ROOT / "data" / "frozen"
FIGURES_DIR = REPO_ROOT / "results" / "figures"
SYSTEM_PLOTS_DIR = REPO_ROOT / "analysis" / "system_plots"
PROFILING_DIR = REPO_ROOT / "profiling"
PLOT_DIRS = (FIGURES_DIR, SYSTEM_PLOTS_DIR)
SYSTEM_SUMMARY_CSV = REPO_ROOT / "results" / "system_summary.csv"
EVAL_DIR = REPO_ROOT / "results" / "eval"

STEP1_EXPECTED_PLOTS: tuple[tuple[str, str], ...] = (
    ("step1_tpot_speedup_b1_b8", "Bước 1 — So sánh TPOT & Hệ số tăng tốc (B=1 và B=8)"),
    ("step1_throughput_b1_b8", "Bước 1 — Thông lượng sinh token (tokens/s) ở B=1 và B=8"),
    (
        "step1_tau_alpha_greedy_vs_sampling",
        "Bước 1 — Độ dài chấp nhận (τ) & Tỷ lệ chấp nhận (α): Greedy vs. Sampling",
    ),
)

PLOT_LABELS: dict[str, str] = {
    **dict(STEP1_EXPECTED_PLOTS),
    "step2_batch_scaling_b1_b32": "Bước 2 — Mở rộng Batch Size B=1..32 (TPOT, Throughput & Speedup)",
    "step2_bk_crossover": "Bước 2 — Điểm gãy theo tải B × (K+1) & Quét độ sâu K",
    "step2_triton_fixed_vs_adaptive": "Bước 2 — DSpark Fixed-K vs. Adaptive Verification (TRITON_ATTN)",
    "step2_quant_tpot_throughput": "Bước 2 — TPOT & Thông lượng theo mức Quant (BF16 / W4A16 / W8A8)",
    "step2_quant_headroom": "Bước 2 — Thu hẹp dư địa tăng tốc (Speedup Headroom) khi nén Quant",
    "step2_cudagraph_vs_eager": "Bước 2 — Đối chiếu CUDA Graph vs. Eager Mode (B=1 và B=8)",
    "step2_context_length_1k_16k": "Bước 2 — Ảnh hưởng độ dài ngữ cảnh 1K–16K (KV Cache)",
    "step2_mgsm_en_vs_vi": "Bước 2 — Đối chứng cặp tiếng Anh vs. tiếng Việt (MGSM-EN-64 vs. VI-64)",
    "nsys_step_breakdown": "Profiling nsys — Phân rã thời gian GPU (Draft / Verify / CPU overhead)",
    "nsys_hw_bottleneck": "Profiling nsys — Nút cổ chai phần cứng (DRAM BW%, Tensor Core%, GEMM/Attn)",
    "step3_pareto_frontier": "Bước 3 — Đường biên Pareto Tốc độ – Chất lượng tiếng Việt",
}

TASK_CONFIG: dict[str, dict[str, Any]] = {
    "Tóm tắt văn bản (XL-Sum)": {
        "task_key": "sum",
        "prompt_file": PROMPTS_DIR / "summarization.yaml",
        "dataset_file": FROZEN_DIR / "xlsum_vi_sweep64.jsonl",
        "default_max_tokens": 384,
    },
    "Giải toán suy luận (Global-MGSM)": {
        "task_key": "math",
        "prompt_file": PROMPTS_DIR / "math_cot.yaml",
        "dataset_file": FROZEN_DIR / "global_mgsm_vi_sweep64.jsonl",
        "default_max_tokens": 1024,
    },
}

DEFAULT_PROMPTS: dict[str, dict[str, Any]] = {
    "summarization.yaml": {
        "system": (
            "Bạn là trợ lý biên tập tin tức tiếng Việt chuyên nghiệp. Hãy tóm tắt chính xác, "
            "khách quan và hoàn toàn trung thực với nội dung bài báo được cung cấp."
        ),
        "user_template": (
            "Hãy tóm tắt bài báo tiếng Việt dưới đây thành một đoạn văn súc tích dài khoảng "
            "3 đến 5 câu, bao quát đầy đủ các ý chính quan trọng nhất.\n\n"
            "Tiêu đề: {title}\n\nNội dung bài báo:\n{source_text}"
        ),
        "recommended_max_tokens": 384,
        "chat_template_kwargs": {"enable_thinking": False},
    },
    "math_cot.yaml": {
        "system": (
            "Bạn là giáo viên toán tại Việt Nam. Hãy giải bài toán một cách chính xác, "
            "trình bày lời giải rõ ràng từng bước hoàn toàn bằng tiếng Việt."
        ),
        "user_template": (
            "Hãy đọc kỹ bài toán dưới đây và trình bày lời giải từng bước một cách rõ ràng "
            "bằng tiếng Việt.\nỞ dòng cuối cùng, ghi đáp án theo dạng: Đáp án cuối cùng: <số>\n\n"
            "Bài toán:\n{question}"
        ),
        "recommended_max_tokens": 1024,
        "chat_template_kwargs": {"enable_thinking": False},
    },
}

FALLBACK_SAMPLES: dict[str, list[dict[str, Any]]] = {
    "sum": [
        {
            "sample_id": "fallback_sum_01",
            "length_bin": "short",
            "title": "Ứng dụng LLM tại doanh nghiệp Việt Nam",
            "source_text": (
                "Nhiều doanh nghiệp công nghệ tại Việt Nam đang triển khai mô hình ngôn ngữ lớn "
                "cho hệ thống tra cứu tài liệu và chăm sóc khách hàng. Tuy nhiên độ trễ sinh văn "
                "bản dài trên GPU vẫn cao do nút cổ chai băng thông bộ nhớ."
            ),
            "reference_summary": (
                "Doanh nghiệp Việt Nam đẩy mạnh dùng LLM nhưng vẫn gặp rào cản độ trễ sinh chữ "
                "trên GPU."
            ),
        }
    ],
    "math": [
        {
            "sample_id": "fallback_math_01",
            "length_bin": "short",
            "question": (
                "Một tủ sách có hai ngăn. Ngăn thứ nhất có 48 quyển, ngăn thứ hai có 36 quyển. "
                "Chuyển 12 quyển từ ngăn một sang ngăn hai thì ngăn hai nhiều hơn ngăn một bao "
                "nhiêu quyển?"
            ),
            "ground_truth_num": "12",
        }
    ],
}


@dataclass
class StreamStats:
    text: str = ""
    tokens: int = 0
    ttft_ms: float | None = None
    tpot_ms: float | None = None
    tok_per_s: float = 0.0
    elapsed_s: float = 0.0
    tau: float | None = None
    error: str | None = None


def load_prompt_config(prompt_path: Path) -> dict[str, Any]:
    if yaml is not None and prompt_path.exists():
        data = yaml.safe_load(prompt_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
    if prompt_path.name in DEFAULT_PROMPTS:
        return DEFAULT_PROMPTS[prompt_path.name]
    return {
        "system": "Bạn là trợ lý AI tiếng Việt.",
        "user_template": "{question}{source_text}",
        "chat_template_kwargs": {"enable_thinking": False},
    }


def load_frozen_samples(dataset_path: Path, task_key: str, limit: int = 12) -> list[dict[str, Any]]:
    if not dataset_path.exists():
        return FALLBACK_SAMPLES[task_key]

    rows: list[dict[str, Any]] = []
    with dataset_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if not rows:
        return FALLBACK_SAMPLES[task_key]

    # Lấy đều theo từng length_bin (short / medium / long)
    by_bin: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_bin.setdefault(str(row.get("length_bin", "std")), []).append(row)

    picked: list[dict[str, Any]] = []
    bin_names = sorted(by_bin.keys())
    idx = 0
    while len(picked) < min(limit, len(rows)):
        added = False
        for bname in bin_names:
            bucket = by_bin[bname]
            if idx < len(bucket) and len(picked) < limit:
                picked.append(bucket[idx])
                added = True
        if not added:
            break
        idx += 1
    return picked


def format_user_prompt(sample: dict[str, Any], prompt_cfg: dict[str, Any]) -> str:
    template = str(prompt_cfg.get("user_template", ""))
    return template.format(
        title=sample.get("title", ""),
        source_text=sample.get("source_text", ""),
        question=sample.get("question", ""),
    )


def build_chat_payload(
    model_name: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    max_tokens: int,
    enable_thinking: bool = False,
) -> dict[str, Any]:
    messages: list[dict[str, str]] = []
    if system_prompt.strip():
        messages.append({"role": "system", "content": system_prompt.strip()})
    messages.append({"role": "user", "content": user_prompt})

    # Tắt tường minh thinking để Qwen3-8B trên vLLM không tự sinh khối <think>
    return {
        "model": model_name,
        "messages": messages,
        "temperature": temperature,
        "top_p": 1.0 if temperature == 0.0 else 0.95,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }


def collect_plot_files() -> list[Path]:
    seen: set[Path] = set()
    files: list[Path] = []
    for folder in PLOT_DIRS:
        if not folder.exists():
            continue
        for png in sorted(folder.glob("*.png")):
            resolved = png.resolve()
            if resolved not in seen:
                seen.add(resolved)
                files.append(png)
    return files


def group_plot_files(files: list[Path]) -> dict[str, list[Path]]:
    groups: dict[str, list[Path]] = {
        "Bước 1 — So sánh 4 thế hệ Drafter": [],
        "Bước 2 — Tối ưu hệ thống & Profiling GPU (nsys)": [],
        "Bước 3 — Đường biên Pareto Tốc độ – Chất lượng": [],
        "Biểu đồ khác": [],
    }
    for path in files:
        stem = path.stem.lower()
        if stem.startswith("step1"):
            groups["Bước 1 — So sánh 4 thế hệ Drafter"].append(path)
        elif stem.startswith(("step2", "nsys")):
            groups["Bước 2 — Tối ưu hệ thống & Profiling GPU (nsys)"].append(path)
        elif "pareto" in stem or stem.startswith("step3"):
            groups["Bước 3 — Đường biên Pareto Tốc độ – Chất lượng"].append(path)
        else:
            groups["Biểu đồ khác"].append(path)
    return {k: v for k, v in groups.items() if v}


def plot_caption(img_path: Path) -> str:
    label = PLOT_LABELS.get(img_path.stem, img_path.stem.replace("_", " "))
    try:
        rel = img_path.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        rel = img_path.name
    return f"{label} ({rel})"


def collect_csv_files() -> list[Path]:
    candidates: list[Path] = []
    if SYSTEM_SUMMARY_CSV.exists():
        candidates.append(SYSTEM_SUMMARY_CSV)
    # Chỉ đọc trực tiếp trong các thư mục chuẩn, không đi sâu vào dry_run/
    for folder in (FIGURES_DIR, EVAL_DIR, SYSTEM_PLOTS_DIR, PROFILING_DIR):
        if folder.exists():
            candidates.extend(sorted(folder.glob("*.csv")))
    unique: list[Path] = []
    seen: set[Path] = set()
    for path in candidates:
        res = path.resolve()
        if res not in seen:
            seen.add(res)
            unique.append(path)
    return unique


def group_csv_files(files: list[Path]) -> dict[str, list[Path]]:
    groups: dict[str, list[Path]] = {
        "Hiệu năng hệ thống & Profiling GPU": [],
        "Đánh giá Toán & Kiểm chứng Lossless": [],
        "Đánh giá Tóm tắt & Phân tích tiếng Việt": [],
    }
    for path in files:
        name = path.name.lower()
        if any(
            k in name
            for k in (
                "system_summary",
                "step1_",
                "step2_",
                "step3_",
                "nsys",
                "breakdown",
                "bottleneck",
            )
        ):
            groups["Hiệu năng hệ thống & Profiling GPU"].append(path)
        elif any(k in name for k in ("math", "exact_match", "pilot")):
            groups["Đánh giá Toán & Kiểm chứng Lossless"].append(path)
        else:
            groups["Đánh giá Tóm tắt & Phân tích tiếng Việt"].append(path)
    return {k: v for k, v in groups.items() if v}


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    try:
        with path.open("r", encoding="utf-8", newline="") as fh:
            return list(csv.DictReader(fh))
    except OSError:
        return []


def compute_step1_highlights() -> dict[str, str]:
    """Đọc nhanh vài chỉ số nổi bật của Bước 1 từ CSV thật trên repo."""
    highlights: dict[str, str] = {}

    sys_rows = _read_csv_rows(SYSTEM_SUMMARY_CSV)
    best_math: tuple[float, str, str] | None = None
    best_sum: tuple[float, str, str] | None = None
    for row in sys_rows:
        cid = row.get("config_id", "")
        if (
            row.get("dataset_scope") != "full"
            or not cid.startswith("bf16__")
            or "__b1__" not in cid
            or "__t0__" not in cid
        ):
            continue
        try:
            speedup = float(row.get("actual_speedup") or 0.0)
        except ValueError:
            continue
        parts = cid.split("__")
        drafter = parts[1] if len(parts) > 1 else cid
        if drafter == "base":
            continue
        tau = row.get("pr_tau_mean") or row.get("ss_mean_acceptance_len") or ""
        if cid.endswith("__math") and (best_math is None or speedup > best_math[0]):
            best_math = (speedup, drafter, tau)
        if cid.endswith("__sum") and (best_sum is None or speedup > best_sum[0]):
            best_sum = (speedup, drafter, tau)

    if best_math:
        tau_s = f" (τ={float(best_math[2]):.2f})" if best_math[2] else ""
        highlights["best_math"] = f"{best_math[0]:.2f}× — {best_math[1]}{tau_s}"
    if best_sum:
        tau_s = f" (τ={float(best_sum[2]):.2f})" if best_sum[2] else ""
        highlights["best_sum"] = f"{best_sum[0]:.2f}× — {best_sum[1]}{tau_s}"

    for row in _read_csv_rows(EVAL_DIR / "math_eval_summary.csv"):
        if row.get("config_id", "").startswith("bf16__base__"):
            try:
                highlights["math_pass1"] = f"{float(row['pass_at_1_pct']):.1f}%"
            except (KeyError, ValueError):
                pass
            break

    for row in _read_csv_rows(EVAL_DIR / "sum_judge_summary.csv"):
        if row.get("config_id", "").startswith("bf16__base__"):
            try:
                highlights["sum_judge"] = f"{float(row['overall_mean']):.2f} / 5.0"
            except (KeyError, ValueError):
                pass
            break

    return highlights


def parse_prom_metric(metrics_text: str, metric_name: str) -> float | None:
    pattern = re.compile(rf"^{re.escape(metric_name)}(?:\{{[^}}]*\}})?\s+([0-9eE.+\-]+)", re.M)
    matches = pattern.findall(metrics_text)
    if not matches:
        return None
    return sum(float(m) for m in matches)
