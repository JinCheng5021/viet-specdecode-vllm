"""Tiện ích tải mẫu đóng băng, lắp prompt chuẩn và tạo payload cho demo_app."""

from __future__ import annotations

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
PLOT_DIRS = (
    REPO_ROOT / "analysis" / "system_plots",
    REPO_ROOT / "results" / "figures",
)
SYSTEM_SUMMARY_CSV = REPO_ROOT / "results" / "system_summary.csv"
EVAL_DIR = REPO_ROOT / "results" / "eval"
SYSTEM_PLOTS_DIR = REPO_ROOT / "analysis" / "system_plots"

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


def collect_csv_files() -> list[Path]:
    candidates: list[Path] = []
    if SYSTEM_SUMMARY_CSV.exists():
        candidates.append(SYSTEM_SUMMARY_CSV)
    for folder in (EVAL_DIR, SYSTEM_PLOTS_DIR):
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


def parse_prom_metric(metrics_text: str, metric_name: str) -> float | None:
    pattern = re.compile(rf"^{re.escape(metric_name)}(?:\{{[^}}]*\}})?\s+([0-9eE.+\-]+)", re.M)
    matches = pattern.findall(metrics_text)
    if not matches:
        return None
    return sum(float(m) for m in matches)
