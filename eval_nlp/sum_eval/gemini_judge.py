"""LLM-as-a-Judge pipeline for Vietnamese summarization using Gemini API.

Implements Section 7.5 and Section 8 of `docs/SCHEMA_CONTRACT.md`:
- Uses `gemini-3.5-flash-lite` with `temperature=0.0` and Structured Outputs
  (JSON Schema) scoring 3 criteria on a 1-5 integer scale:
  `faithfulness`, `coverage`, `naturalness`, plus `brief_rationale` (<= 25 VN words).
- Enforces Free Tier safety limits: strict sliding-window rate limit (<= 12 RPM),
  exponential backoff with jitter on HTTP 429/5xx, and optional `--max-requests`
  cap (e.g., 450/day for 2-day 900-sample runs).
- Checkpoints every completed sample immediately to `results/eval/gemini_judge_raw.jsonl`
  and resumes safely by `judge_uid = "{config_id}__{sample_id}"`.
- Aggregates `results/eval/sum_judge_summary.csv` for Pareto frontier plotting.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import time
import unicodedata
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel, Field

from eval_nlp.sum_eval.rouge_vi import (
    load_jsonl_records,
    parse_config_id,
    strip_thinking_tags,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET_PATH = REPO_ROOT / "data" / "frozen" / "xlsum_vi_300.jsonl"
DEFAULT_RAW_JUDGE_PATH = REPO_ROOT / "results" / "eval" / "gemini_judge_raw.jsonl"
DEFAULT_SUMMARY_CSV = REPO_ROOT / "results" / "eval" / "sum_judge_summary.csv"

DEFAULT_MODEL = "gemini-3.5-flash-lite"
MAX_ALLOWED_RPM = 12

JUDGE_SUMMARY_COLUMNS = [
    "config_id",
    "target_quant",
    "drafter",
    "n_samples",
    "faithfulness_mean",
    "coverage_mean",
    "naturalness_mean",
    "overall_mean",
]

JUDGE_SYSTEM_PROMPT = (
    "Bạn là giám khảo đánh giá chất lượng tóm tắt văn bản tiếng Việt khách quan, "
    "chặt chẽ theo tiêu chuẩn học thuật NLP. "
    "Chỉ dựa vào nội dung bài báo gốc được cung cấp để chấm điểm; tuyệt đối không "
    "thưởng thêm điểm chỉ vì bản tóm tắt dài hơn (tránh length bias). "
    "Chấm 3 tiêu chí theo thang nguyên 1 đến 5 và giải thích ngắn gọn bằng tiếng Việt "
    "tối đa 25 từ."
)

JUDGE_USER_TEMPLATE = """Hãy đánh giá bản tóm tắt tiếng Việt dưới đây dựa trên bài báo gốc.

Tiêu chí chấm điểm (thang nguyên 1–5):
1. faithfulness (Độ trung thực):
   - 5: Hoàn toàn trung thực, mọi thông tin khớp bài báo gốc, không bịa đặt hay bóp méo.
   - 4: Trung thực, có thể có chi tiết diễn đạt hơi mơ hồ nhẹ nhưng không sai sự thật.
   - 3: Có 1 chi tiết suy diễn/sai lệch nhỏ so với bài gốc.
   - 2: Có nhiều thông tin sai lệch hoặc không có trong bài gốc.
   - 1: Bịa đặt nghiêm trọng hoặc mâu thuẫn hoàn toàn với bài báo.
2. coverage (Độ bao phủ ý chính):
   - 5: Bao quát đầy đủ các ý chính cốt lõi (khớp trọng tâm bài báo & bản tham chiếu) trong ~3–5 câu súc tích.
   - 4: Giữ được phần lớn ý chính, thiếu 1 ý phụ.
   - 3: Chỉ nắm được khoảng một nửa ý chính hoặc bỏ sót thông tin quan trọng.
   - 2: Thiếu đa số ý chính, chỉ nhắc tới chi tiết vụn vặt.
   - 1: Không liên quan hoặc bỏ sót hoàn toàn nội dung chính.
3. naturalness (Độ tự nhiên tiếng Việt):
   - 5: Tiếng Việt chuẩn mực, trôi chảy, tự nhiên như biên tập viên bản ngữ; không lỗi chính tả/dấu thanh, không lẫn chữ Hán/Anh vô lý, không lặp câu.
   - 4: Tự nhiên, mạch lạc, chỉ có 1 lỗi diễn đạt rất nhẹ.
   - 3: Hiểu được nhưng câu văn hơi cứng, dịch sát từ, hoặc lặp từ nhẹ.
   - 2: Nhiều câu lủng củng, sai ngữ pháp hoặc lẫn từ ngoại ngữ/ký tự lạ bất thường.
   - 1: Rối loạn ngôn ngữ, lặp vòng vô hạn, hoặc không đọc hiểu được.

Tiêu đề bài báo: {title}

Nội dung bài báo gốc:
{source_text}

Bản tóm tắt tham chiếu (ngắn gọn):
{reference_summary}

Bản tóm tắt cần chấm:
{candidate_summary}
"""


class JudgeScoreSchema(BaseModel):
    """Structured Output schema enforced on Gemini Judge responses."""

    faithfulness: int = Field(..., ge=1, le=5)
    coverage: int = Field(..., ge=1, le=5)
    naturalness: int = Field(..., ge=1, le=5)
    brief_rationale: str = Field(
        ...,
        description="Nhận xét ngắn gọn tối đa 25 từ tiếng Việt nêu rõ lỗi chính nếu có.",
    )


@dataclass(frozen=True)
class JudgeCallResult:
    """Parsed judge output plus token usage metadata from one API call."""

    score: JudgeScoreSchema
    prompt_tokens: int
    output_tokens: int
    total_tokens: int


class JudgeBackend(Protocol):
    """Protocol for Gemini API backends (live or mock)."""

    def judge(self, system_prompt: str, user_prompt: str) -> JudgeCallResult:
        """Score one summarization prompt and return structured output + token counts."""


class SlidingWindowRateLimiter:
    """Enforces at most `max_rpm` requests within any rolling 60-second window."""

    def __init__(
        self,
        max_rpm: int = MAX_ALLOWED_RPM,
        window_seconds: float = 60.0,
        monotonic_fn: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if max_rpm < 1 or max_rpm > MAX_ALLOWED_RPM:
            raise ValueError(f"max_rpm must be between 1 and {MAX_ALLOWED_RPM}, got {max_rpm}")
        self.max_rpm = max_rpm
        self.window_seconds = window_seconds
        self._monotonic = monotonic_fn
        self._sleep = sleep_fn
        self._timestamps: deque[float] = deque()

    def acquire(self) -> None:
        """Block until sending a request respects the rolling RPM cap."""
        while True:
            now = self._monotonic()
            cutoff = now - self.window_seconds
            while self._timestamps and self._timestamps[0] <= cutoff:
                self._timestamps.popleft()
            if len(self._timestamps) < self.max_rpm:
                self._timestamps.append(now)
                return
            wait_s = (self._timestamps[0] + self.window_seconds) - now + 0.05
            if wait_s > 0:
                self._sleep(wait_s)


def load_env_file(env_path: Path = REPO_ROOT / ".env") -> None:
    """Load simple KEY=VALUE pairs from `.env` into os.environ if unset."""
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


def is_retryable_api_error(exc: Exception) -> bool:
    """Detect HTTP 429 / 5xx / transient network exceptions for exponential backoff."""
    status_code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if isinstance(status_code, int) and (status_code == 429 or 500 <= status_code < 600):
        return True
    msg = str(exc).lower()
    transient_markers = (
        "429",
        "rate limit",
        "resource_exhausted",
        "quota",
        "500",
        "502",
        "503",
        "504",
        "unavailable",
        "deadline exceeded",
        "timeout",
        "connection",
    )
    return any(marker in msg for marker in transient_markers)


def truncate_words_nfc(text: str, max_words: int = 25) -> str:
    """Normalize NFC and ensure `brief_rationale` stays within `max_words` words."""
    clean = unicodedata.normalize("NFC", text).strip()
    words = clean.split()
    if len(words) <= max_words:
        return " ".join(words)
    return " ".join(words[:max_words])


class GeminiLiveBackend:
    """Live Google GenAI SDK backend (`google-genai>=1.0`) with Structured Outputs."""

    def __init__(self, model: str = DEFAULT_MODEL, api_key: str | None = None) -> None:
        from google import genai
        from google.genai import types

        load_env_file()
        resolved_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not resolved_key:
            raise RuntimeError(
                "Missing GEMINI_API_KEY (or GOOGLE_API_KEY). Set it in environment or `.env`."
            )
        self.model = model
        self._types = types
        self._client = genai.Client(api_key=resolved_key)

    def judge(self, system_prompt: str, user_prompt: str) -> JudgeCallResult:
        config = self._types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=0.0,
            response_mime_type="application/json",
            response_schema=JudgeScoreSchema,
        )
        response = self._client.models.generate_content(
            model=self.model,
            contents=user_prompt,
            config=config,
        )

        parsed = getattr(response, "parsed", None)
        if isinstance(parsed, JudgeScoreSchema):
            score = parsed
        elif isinstance(parsed, dict):
            score = JudgeScoreSchema.model_validate(parsed)
        else:
            raw_text = (getattr(response, "text", None) or "").strip()
            if not raw_text:
                raise ValueError("Empty response text from Gemini Judge API")
            score = JudgeScoreSchema.model_validate_json(raw_text)

        usage = getattr(response, "usage_metadata", None)
        prompt_tokens = int(getattr(usage, "prompt_token_count", 0) or 0)
        output_tokens = int(getattr(usage, "candidates_token_count", 0) or 0)
        total_tokens = int(getattr(usage, "total_token_count", prompt_tokens + output_tokens) or 0)
        return JudgeCallResult(
            score=score,
            prompt_tokens=prompt_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
        )


class MockGeminiBackend:
    """Deterministic offline mock backend matching JudgeScoreSchema for testing."""

    def __init__(self, model: str = DEFAULT_MODEL) -> None:
        self.model = model
        self.calls = 0

    def judge(self, system_prompt: str, user_prompt: str) -> JudgeCallResult:
        self.calls += 1
        approx_prompt_tokens = max(1, len((system_prompt + " " + user_prompt).split()) * 4 // 3)
        score = JudgeScoreSchema(
            faithfulness=5,
            coverage=4,
            naturalness=5,
            brief_rationale="Tóm tắt trung thực với bài báo gốc, bao phủ tốt ý chính, tiếng Việt tự nhiên.",
        )
        return JudgeCallResult(
            score=score,
            prompt_tokens=approx_prompt_tokens,
            output_tokens=36,
            total_tokens=approx_prompt_tokens + 36,
        )


def call_with_backoff(
    backend: JudgeBackend,
    rate_limiter: SlidingWindowRateLimiter,
    system_prompt: str,
    user_prompt: str,
    max_retries: int = 5,
    base_delay_s: float = 2.0,
    max_delay_s: float = 64.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> JudgeCallResult:
    """Acquire rate-limit slot and call backend with exponential backoff on 429/5xx."""
    attempt = 0
    while True:
        rate_limiter.acquire()
        try:
            return backend.judge(system_prompt, user_prompt)
        except Exception as exc:
            attempt += 1
            if attempt > max_retries or not is_retryable_api_error(exc):
                raise
            delay = min(max_delay_s, base_delay_s * (2 ** (attempt - 1)))
            jitter = random.uniform(0.0, min(1.0, delay * 0.2))
            sleep_fn(delay + jitter)


def load_existing_judge_uids(raw_judge_path: Path) -> set[str]:
    """Load already-judged `judge_uid` keys from `gemini_judge_raw.jsonl`."""
    if not raw_judge_path.exists():
        return set()
    uids: set[str] = set()
    with raw_judge_path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rec = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Corrupted JSONL line at {raw_judge_path}:{line_no}") from exc
            uid = rec.get("judge_uid")
            if uid:
                uids.add(str(uid))
    return uids


def build_dry_run_candidates(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    n_samples: int = 12,
    config_id: str = "bf16__base__k0__b1__ctxstd__cg__t0__sum",
) -> list[dict[str, Any]]:
    """Create deterministic simulated summarization candidates from `xlsum` for dry-run."""
    rows = load_jsonl_records(dataset_path)[:n_samples]
    candidates: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        sentences = [
            s.strip()
            for s in re.split(r"(?<=[.!?])\s+", row["source_text"].strip())
            if s.strip()
        ]
        # Alternate between reference-like and extractive 3-sentence summaries to exercise scoring
        if idx % 3 == 0:
            candidate = row["reference_summary"]
        else:
            lead = " ".join(sentences[:3]) if sentences else row["reference_summary"]
            candidate = lead
        candidates.append(
            {
                "req_uid": f"{row['sample_id']}__r0",
                "sample_id": row["sample_id"],
                "repeat_idx": 0,
                "config_id": config_id,
                "http_status": 200,
                "output_text": unicodedata.normalize("NFC", candidate),
            }
        )
    return candidates


def load_candidates_from_raw(
    raw_files: list[Path],
    limit_per_file: int | None = None,
) -> list[dict[str, Any]]:
    """Load repeat_idx==0, http_status==200 candidates from raw `.jsonl.gz` files."""
    items: list[dict[str, Any]] = []
    for raw_path in raw_files:
        rows = load_jsonl_records(raw_path)
        seen: set[str] = set()
        count = 0
        for row in rows:
            if row.get("repeat_idx", 0) != 0 or row.get("http_status", 200) != 200:
                continue
            sid = str(row["sample_id"])
            if sid in seen:
                continue
            seen.add(sid)
            items.append(row)
            count += 1
            if limit_per_file is not None and count >= limit_per_file:
                break
    return items


def run_judge(
    candidates: list[dict[str, Any]],
    dataset_path: Path = DEFAULT_DATASET_PATH,
    raw_judge_path: Path = DEFAULT_RAW_JUDGE_PATH,
    summary_csv_path: Path = DEFAULT_SUMMARY_CSV,
    backend: JudgeBackend | None = None,
    model: str = DEFAULT_MODEL,
    max_rpm: int = MAX_ALLOWED_RPM,
    max_requests: int | None = None,
    max_retries: int = 5,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Execute Gemini Judge with checkpoint resume and generate `sum_judge_summary.csv`."""
    dataset_rows = load_jsonl_records(dataset_path)
    refs_by_id = {r["sample_id"]: r for r in dataset_rows}

    existing_uids = load_existing_judge_uids(raw_judge_path)
    resolved_backend = backend or GeminiLiveBackend(model=model)
    limiter = SlidingWindowRateLimiter(max_rpm=max_rpm, sleep_fn=sleep_fn)

    raw_judge_path.parent.mkdir(parents=True, exist_ok=True)
    judged_now = 0
    skipped_existing = 0
    prompt_tokens_list: list[int] = []
    output_tokens_list: list[int] = []

    with raw_judge_path.open("a", encoding="utf-8", newline="\n") as out_fh:
        for cand in candidates:
            config_id = str(cand["config_id"])
            sample_id = str(cand["sample_id"])
            judge_uid = f"{config_id}__{sample_id}"
            if judge_uid in existing_uids:
                skipped_existing += 1
                continue
            if max_requests is not None and judged_now >= max_requests:
                break
            if sample_id not in refs_by_id:
                raise KeyError(f"sample_id {sample_id!r} not found in {dataset_path}")

            src = refs_by_id[sample_id]
            candidate_text = unicodedata.normalize(
                "NFC", strip_thinking_tags(str(cand.get("output_text") or ""))
            )
            user_prompt = JUDGE_USER_TEMPLATE.format(
                title=src["title"],
                source_text=src["source_text"],
                reference_summary=src["reference_summary"],
                candidate_summary=candidate_text,
            )

            call_res = call_with_backoff(
                backend=resolved_backend,
                rate_limiter=limiter,
                system_prompt=JUDGE_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                max_retries=max_retries,
                sleep_fn=sleep_fn,
            )

            record = {
                "judge_uid": judge_uid,
                "config_id": config_id,
                "sample_id": sample_id,
                "judge_model": model,
                "faithfulness": int(call_res.score.faithfulness),
                "coverage": int(call_res.score.coverage),
                "naturalness": int(call_res.score.naturalness),
                "brief_rationale": truncate_words_nfc(call_res.score.brief_rationale, max_words=25),
                "judged_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
            out_fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            out_fh.flush()
            existing_uids.add(judge_uid)

            judged_now += 1
            prompt_tokens_list.append(call_res.prompt_tokens)
            output_tokens_list.append(call_res.output_tokens)

    aggregate_judge_summary(raw_judge_path=raw_judge_path, summary_csv_path=summary_csv_path)

    mean_prompt_tok = sum(prompt_tokens_list) / judged_now if judged_now else 0.0
    mean_output_tok = sum(output_tokens_list) / judged_now if judged_now else 0.0
    mean_total_tok = mean_prompt_tok + mean_output_tok

    return {
        "model": model,
        "max_rpm": max_rpm,
        "judged_now": judged_now,
        "skipped_existing": skipped_existing,
        "total_saved": len(existing_uids),
        "mean_prompt_tokens": round(mean_prompt_tok, 2),
        "mean_output_tokens": round(mean_output_tok, 2),
        "mean_total_tokens": round(mean_total_tok, 2),
        "estimated_900_samples_total_tokens": round(mean_total_tok * 900),
        "raw_judge_path": str(raw_judge_path),
        "summary_csv_path": str(summary_csv_path),
    }


def aggregate_judge_summary(
    raw_judge_path: Path = DEFAULT_RAW_JUDGE_PATH,
    summary_csv_path: Path = DEFAULT_SUMMARY_CSV,
) -> list[dict[str, Any]]:
    """Aggregate `gemini_judge_raw.jsonl` into `sum_judge_summary.csv`."""
    if not raw_judge_path.exists():
        return []
    rows = load_jsonl_records(raw_judge_path)
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row["config_id"]), []).append(row)

    summary_rows: list[dict[str, Any]] = []
    for config_id in sorted(grouped):
        items = grouped[config_id]
        meta = parse_config_id(config_id)
        n = len(items)
        f_mean = sum(float(x["faithfulness"]) for x in items) / n
        c_mean = sum(float(x["coverage"]) for x in items) / n
        n_mean = sum(float(x["naturalness"]) for x in items) / n
        overall = (f_mean + c_mean + n_mean) / 3.0
        summary_rows.append(
            {
                "config_id": config_id,
                "target_quant": meta.target_quant,
                "drafter": meta.drafter,
                "n_samples": n,
                "faithfulness_mean": round(f_mean, 4),
                "coverage_mean": round(c_mean, 4),
                "naturalness_mean": round(n_mean, 4),
                "overall_mean": round(overall, 4),
            }
        )

    summary_csv_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_csv_path.open("w", encoding="utf-8", newline="\n") as fh:
        writer = csv.DictWriter(fh, fieldnames=JUDGE_SUMMARY_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for srow in summary_rows:
            writer.writerow(srow)
    return summary_rows


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Gemini LLM-as-a-Judge for Vietnamese summarization."
    )
    parser.add_argument(
        "--raw-files",
        nargs="+",
        type=Path,
        default=None,
        help="Raw benchmark `.jsonl.gz` files to judge. Omit when using --dry-run.",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help=f"Frozen xlsum dataset path (default: {DEFAULT_DATASET_PATH}).",
    )
    parser.add_argument(
        "--raw-judge-out",
        type=Path,
        help="Per-sample checkpoint JSONL path (defaults to the matching run directory).",
    )
    parser.add_argument(
        "--summary-csv",
        type=Path,
        help="Aggregated summary CSV path (defaults to the matching run directory).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        help=f"Gemini model ID (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--max-rpm",
        type=int,
        default=MAX_ALLOWED_RPM,
        help=f"Maximum requests per minute (1-{MAX_ALLOWED_RPM}, default: {MAX_ALLOWED_RPM}).",
    )
    parser.add_argument(
        "--max-requests",
        type=int,
        default=None,
        help="Optional cap on new API requests in this invocation (e.g. 450 per day).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Score sample candidates built from XL-Sum in a separate dry-run directory.",
    )
    parser.add_argument(
        "--dry-run-samples",
        type=int,
        default=12,
        help="Number of samples for --dry-run (default: 12).",
    )
    parser.add_argument(
        "--mock-api",
        action="store_true",
        help="Use offline MockGeminiBackend instead of calling live Gemini API.",
    )
    parser.add_argument(
        "--log-out",
        type=Path,
        default=None,
        help="Optional JSON path to save execution & token estimation stats.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if not args.dry_run and not args.raw_files:
        parser.error("Provide --raw-files or pass --dry-run.")

    if args.dry_run:
        candidates = build_dry_run_candidates(
            dataset_path=args.dataset,
            n_samples=args.dry_run_samples,
        )
    else:
        candidates = load_candidates_from_raw(args.raw_files)

    backend: JudgeBackend = (
        MockGeminiBackend(model=args.model)
        if args.mock_api
        else GeminiLiveBackend(model=args.model)
    )

    # Dry-run candidates share sample IDs with the real baseline. Keep their checkpoints
    # separate so a dry-run cannot mark real benchmark candidates as already scored.
    output_dir = DEFAULT_RAW_JUDGE_PATH.parent
    if args.dry_run:
        output_dir /= "dry_run"
    if args.mock_api:
        output_dir /= "mock"

    stats = run_judge(
        candidates=candidates,
        dataset_path=args.dataset,
        raw_judge_path=args.raw_judge_out or output_dir / DEFAULT_RAW_JUDGE_PATH.name,
        summary_csv_path=args.summary_csv or output_dir / DEFAULT_SUMMARY_CSV.name,
        backend=backend,
        model=args.model,
        max_rpm=args.max_rpm,
        max_requests=args.max_requests,
    )
    stats["dry_run"] = args.dry_run
    stats["mock_api"] = args.mock_api
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    if args.log_out is not None:
        args.log_out.parent.mkdir(parents=True, exist_ok=True)
        args.log_out.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
