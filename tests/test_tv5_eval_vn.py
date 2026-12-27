"""Comprehensive unit and integration tests for TV5 modules (`eval_nlp/sum_eval` & `eval_nlp/vn_analysis`)."""

from __future__ import annotations

import ast
import csv
import gzip
import json
import sys
import unicodedata
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval_nlp.sum_eval import gemini_judge, rouge_vi
from eval_nlp.vn_analysis import en_vi_comparison, token_acceptance_vi, tokenizer_fertility

FROZEN_DIR = REPO_ROOT / "data" / "frozen"


class _FakeWhitespaceOffsetTokenizer:
    """Deterministic mock offset-mapping tokenizer for fast offline unit tests."""

    def __call__(
        self,
        text: str,
        *,
        add_special_tokens: bool = False,
        return_offsets_mapping: bool = True,
    ) -> dict[str, object]:
        input_ids: list[int] = []
        offsets: list[tuple[int, int]] = []
        i = 0
        n = len(text)
        while i < n:
            if text[i].isspace():
                i += 1
                continue
            j = i
            while j < n and not text[j].isspace():
                j += 1
            word = text[i:j]
            # Simulate Qwen BPE splitting words >4 chars or containing Vietnamese diacritics
            if len(word) > 4 or any(ord(ch) > 127 for ch in word):
                mid = i + max(1, (j - i) // 2)
                offsets.append((i, mid))
                offsets.append((mid, j))
                input_ids.extend([101, 102])
            else:
                offsets.append((i, j))
                input_ids.append(100)
            i = j
        return {"input_ids": input_ids, "offset_mapping": offsets}


def test_rouge_vi_no_external_word_segmenters():
    """SCHEMA_CONTRACT §8: rouge_vi.py must not import underthesea/pyvi/etc."""
    tree = ast.parse(Path(rouge_vi.__file__).read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    forbidden = {"underthesea", "pyvi", "vncorenlp", "spacy", "rouge_score"}
    assert imported.isdisjoint(forbidden), f"Forbidden segmenter imports: {imported & forbidden}"


def test_rouge_vi_normalization_and_scoring(tmp_path: Path):
    # NFD vs NFC equivalence + punctuation replacement + lowercase
    nfd_text = unicodedata.normalize("NFD", "Việt Nam, đổi mới & phát triển!")
    assert rouge_vi.normalize_and_tokenize_vi(nfd_text) == [
        "việt",
        "nam",
        "đổi",
        "mới",
        "phát",
        "triển",
    ]

    exact = rouge_vi.score_summary_pair("Hà Nội hôm nay trời đẹp.", "hà nội hôm nay trời đẹp!")
    assert exact == {"rouge1_f1": 100.0, "rouge2_f1": 100.0, "rougel_f1": 100.0}

    partial = rouge_vi.score_summary_pair("Hà Nội đẹp", "Hà Nội hôm nay trời đẹp")
    # pred: 3 tokens, ref: 6 tokens, overlap=3 -> P=1.0, R=0.5 -> F1=66.6667
    assert pytest.approx(partial["rouge1_f1"], abs=1e-3) == 66.6667
    assert pytest.approx(partial["rougel_f1"], abs=1e-3) == 66.6667

    # Integration with raw .jsonl.gz (filters out repeat_idx != 0 and non-200)
    dataset_path = tmp_path / "xlsum.jsonl"
    dataset_path.write_text(
        json.dumps({"sample_id": "xlsum_0001", "reference_summary": "Hà Nội trời đẹp"}, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )
    raw_path = tmp_path / "bf16__base__k0__b1__ctxstd__cg__t0__sum.jsonl.gz"
    with gzip.open(raw_path, "wt", encoding="utf-8", newline="\n") as fh:
        fh.write(
            json.dumps(
                {
                    "req_uid": "xlsum_0001__r0",
                    "sample_id": "xlsum_0001",
                    "repeat_idx": 0,
                    "config_id": "bf16__base__k0__b1__ctxstd__cg__t0__sum",
                    "http_status": 200,
                    "finish_reason": "stop",
                    "completion_tokens": 5,
                    "output_text": "Hà Nội trời đẹp.",
                },
                ensure_ascii=False,
            )
            + "\n"
        )
        fh.write(
            json.dumps(
                {
                    "req_uid": "xlsum_0001__r1",
                    "sample_id": "xlsum_0001",
                    "repeat_idx": 1,
                    "config_id": "bf16__base__k0__b1__ctxstd__cg__t0__sum",
                    "http_status": 200,
                    "finish_reason": "length",
                    "completion_tokens": 99,
                    "output_text": "sai hoàn toàn",
                },
                ensure_ascii=False,
            )
            + "\n"
        )

    out_csv = tmp_path / "sum_rouge_summary.csv"
    row = rouge_vi.evaluate_raw_file(raw_path, dataset_path=dataset_path)
    rouge_vi.upsert_rouge_summary([row], out_csv)

    with out_csv.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1
    assert list(rows[0].keys()) == rouge_vi.ROUGE_SUMMARY_COLUMNS
    assert rows[0]["n_samples"] == "1"
    assert float(rows[0]["rouge1_f1"]) == 100.0
    assert float(rows[0]["truncation_pct"]) == 0.0


def test_gemini_judge_rate_limiter_backoff_and_resume(tmp_path: Path):
    # 1. Rate limiter strictly enforces <= 12 RPM
    fake_now = [0.0]
    sleeps: list[float] = []

    def fake_monotonic() -> float:
        return fake_now[0]

    def fake_sleep(dt: float) -> None:
        sleeps.append(dt)
        fake_now[0] += dt

    limiter = gemini_judge.SlidingWindowRateLimiter(
        max_rpm=12, window_seconds=60.0, monotonic_fn=fake_monotonic, sleep_fn=fake_sleep
    )
    for _ in range(15):
        limiter.acquire()
    # First 12 acquire immediately; 13th must wait ~60.05s
    assert len(sleeps) >= 1
    assert sum(sleeps) >= 60.0

    # 2. Exponential backoff on HTTP 429
    class _FlakyBackend:
        def __init__(self) -> None:
            self.attempts = 0

        def judge(self, system_prompt: str, user_prompt: str) -> gemini_judge.JudgeCallResult:
            self.attempts += 1
            if self.attempts < 3:
                err = RuntimeError("HTTP 429 RESOURCE_EXHAUSTED")
                err.code = 429  # type: ignore[attr-defined]
                raise err
            return gemini_judge.JudgeCallResult(
                score=gemini_judge.JudgeScoreSchema(
                    faithfulness=5, coverage=5, naturalness=4, brief_rationale="Tốt, sát bài báo."
                ),
                prompt_tokens=800,
                output_tokens=30,
                total_tokens=830,
            )

    backoff_sleeps: list[float] = []
    res = gemini_judge.call_with_backoff(
        backend=_FlakyBackend(),
        rate_limiter=gemini_judge.SlidingWindowRateLimiter(
            max_rpm=12, monotonic_fn=lambda: 0.0, sleep_fn=lambda _: None
        ),
        system_prompt="sys",
        user_prompt="usr",
        sleep_fn=backoff_sleeps.append,
    )
    assert res.score.faithfulness == 5
    assert len(backoff_sleeps) == 2

    # 3. End-to-end 12-sample dry run + checkpoint resume
    candidates = gemini_judge.build_dry_run_candidates(
        dataset_path=FROZEN_DIR / "xlsum_vi_300.jsonl",
        n_samples=12,
    )
    raw_out = tmp_path / "gemini_judge_raw.jsonl"
    sum_csv = tmp_path / "sum_judge_summary.csv"
    mock = gemini_judge.MockGeminiBackend()

    # First run capped at 5 requests
    stats1 = gemini_judge.run_judge(
        candidates=candidates,
        dataset_path=FROZEN_DIR / "xlsum_vi_300.jsonl",
        raw_judge_path=raw_out,
        summary_csv_path=sum_csv,
        backend=mock,
        max_rpm=12,
        max_requests=5,
        sleep_fn=lambda _: None,
    )
    assert stats1["judged_now"] == 5
    assert stats1["total_saved"] == 5

    # Resume remaining 7 requests without duplicating the first 5
    stats2 = gemini_judge.run_judge(
        candidates=candidates,
        dataset_path=FROZEN_DIR / "xlsum_vi_300.jsonl",
        raw_judge_path=raw_out,
        summary_csv_path=sum_csv,
        backend=mock,
        max_rpm=12,
        sleep_fn=lambda _: None,
    )
    assert stats2["skipped_existing"] == 5
    assert stats2["judged_now"] == 7
    assert stats2["total_saved"] == 12
    assert mock.calls == 12

    with sum_csv.open("r", encoding="utf-8") as fh:
        srows = list(csv.DictReader(fh))
    assert len(srows) == 1
    assert list(srows[0].keys()) == gemini_judge.JUDGE_SUMMARY_COLUMNS
    assert srows[0]["n_samples"] == "12"
    assert pytest.approx(float(srows[0]["overall_mean"]), abs=1e-4) == (5 + 4 + 5) / 3.0


def test_gemini_judge_cli_keeps_dry_runs_out_of_benchmark_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    checkpoint = tmp_path / "gemini_judge_raw.jsonl"
    monkeypatch.setattr(gemini_judge, "DEFAULT_RAW_JUDGE_PATH", checkpoint)
    monkeypatch.setattr(gemini_judge, "GeminiLiveBackend", gemini_judge.MockGeminiBackend)

    assert gemini_judge.main(["--dry-run", "--dry-run-samples", "1", "--mock-api"]) == 0
    mock_checkpoint = tmp_path / "dry_run" / "mock" / checkpoint.name
    assert mock_checkpoint.is_file()
    assert not checkpoint.exists()

    assert gemini_judge.main(["--dry-run", "--dry-run-samples", "1"]) == 0
    dry_checkpoint = tmp_path / "dry_run" / checkpoint.name
    assert dry_checkpoint.is_file()
    assert not checkpoint.exists()

    candidate = json.loads(mock_checkpoint.read_text(encoding="utf-8"))
    raw_path = tmp_path / "benchmark.jsonl"
    candidate["output_text"] = "Một bản tóm tắt từ benchmark."
    raw_path.write_text(json.dumps(candidate) + "\n", encoding="utf-8")
    assert gemini_judge.main(["--raw-files", str(raw_path)]) == 0

    saved = json.loads(checkpoint.read_text(encoding="utf-8"))
    assert saved["judge_uid"] == candidate["judge_uid"]
    assert (tmp_path / gemini_judge.DEFAULT_SUMMARY_CSV.name).is_file()


def test_tokenizer_fertility_separation_and_schemas(tmp_path: Path):
    fake_tok = _FakeWhitespaceOffsetTokenizer()
    f_csv = tmp_path / "vn_fertility_summary.csv"
    l_csv = tmp_path / "vn_token_length_stats.csv"

    f_rows, _l_rows = tokenizer_fertility.run_analysis(
        xlsum_path=FROZEN_DIR / "xlsum_vi_300.jsonl",
        mgsm_path=FROZEN_DIR / "global_mgsm_vi_250.jsonl",
        fertility_csv=f_csv,
        length_stats_csv=l_csv,
        tokenizer=fake_tok,
    )
    assert len(f_rows) == 6
    assert {(r["dataset"], r["segment_type"]) for r in f_rows} == {
        ("xlsum", "vi_text"),
        ("xlsum", "math_expr_digits"),
        ("xlsum", "overall"),
        ("global_mgsm", "vi_text"),
        ("global_mgsm", "math_expr_digits"),
        ("global_mgsm", "overall"),
    }
    with f_csv.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == tokenizer_fertility.FERTILITY_COLUMNS
    with l_csv.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == tokenizer_fertility.LENGTH_STATS_COLUMNS


def test_token_acceptance_vi_correlation_schema(tmp_path: Path):
    raw_sum = tmp_path / "bf16__dspark__k7__b1__ctxstd__cg__t0__sum.jsonl.gz"
    xlsum_rows = [
        json.loads(line)
        for line in (FROZEN_DIR / "xlsum_vi_300.jsonl").read_text(encoding="utf-8").splitlines()[:8]
    ]
    with gzip.open(raw_sum, "wt", encoding="utf-8", newline="\n") as fh:
        for idx, src in enumerate(xlsum_rows):
            fh.write(
                json.dumps(
                    {
                        "req_uid": f"{src['sample_id']}__r0",
                        "sample_id": src["sample_id"],
                        "repeat_idx": 0,
                        "config_id": "bf16__dspark__k7__b1__ctxstd__cg__t0__sum",
                        "http_status": 200,
                        "output_text": src["reference_summary"] if idx % 2 == 0 else "Bản tóm tắt mới.",
                        "mean_acceptance_length": 2.0 + 0.3 * idx,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    out_csv = tmp_path / "vn_tau_correlation.csv"
    corr_rows = token_acceptance_vi.analyze_raw_tau_correlations(
        raw_path=raw_sum,
        xlsum_path=FROZEN_DIR / "xlsum_vi_300.jsonl",
        mgsm_path=FROZEN_DIR / "global_mgsm_vi_250.jsonl",
        tokenizer=_FakeWhitespaceOffsetTokenizer(),
    )
    token_acceptance_vi.upsert_tau_correlations(corr_rows, out_csv)

    with out_csv.open("r", encoding="utf-8") as fh:
        reader = list(csv.DictReader(fh))
    assert len(reader) == 4
    assert list(reader[0].keys()) == token_acceptance_vi.TAU_CORR_COLUMNS
    assert {r["feature_name"] for r in reader} == {
        "ngram_overlap_2",
        "extractive_density",
        "source_token_len",
        "vn_subword_frag_ratio",
    }


def test_en_vi_mgsm64_comparison_schema(tmp_path: Path):
    vi_64 = tmp_path / "vi64.jsonl"
    en_64 = tmp_path / "en64.jsonl"
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()

    sample_ids = [f"mgsm_{i:04d}" for i in range(1, 7)]
    vi_64.write_text(
        "\n".join(
            json.dumps({"sample_id": sid, "question": f"Bài toán {i} có giá 100 đồng?"}, ensure_ascii=False)
            for i, sid in enumerate(sample_ids, 1)
        )
        + "\n",
        encoding="utf-8",
    )
    en_64.write_text(
        "\n".join(
            json.dumps({"sample_id": sid, "question": f"Problem {i} costs $100?"})
            for i, sid in enumerate(sample_ids, 1)
        )
        + "\n",
        encoding="utf-8",
    )

    for task, suffix in (("math", "math"), ("math_en", "math_en")):
        raw_p = raw_dir / f"bf16__dspark__k7__b1__ctxstd__cg__t0__{suffix}.jsonl.gz"
        with gzip.open(raw_p, "wt", encoding="utf-8", newline="\n") as fh:
            for i, sid in enumerate(sample_ids, 1):
                txt = (
                    f"Lời giải bước {i} với số 100."
                    if task == "math"
                    else f"Step {i} solution equals 100."
                )
                fh.write(
                    json.dumps(
                        {
                            "req_uid": f"{sid}__r0",
                            "sample_id": sid,
                            "repeat_idx": 0,
                            "config_id": f"bf16__dspark__k7__b1__ctxstd__cg__t0__{suffix}",
                            "http_status": 200,
                            "output_text": txt,
                            "completion_tokens": 10 + i,
                            "mean_acceptance_length": 3.0 + (0.2 if task == "math_en" else 0.0) + 0.1 * i,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

    f_csv = tmp_path / "en_vi_fert.csv"
    t_csv = tmp_path / "en_vi_tau.csv"
    f_rows, t_rows = en_vi_comparison.compare_en_vi_mgsm64(
        vi_64_path=vi_64,
        en_64_path=en_64,
        raw_dir=raw_dir,
        fertility_csv=f_csv,
        tau_csv=t_csv,
        tokenizer=_FakeWhitespaceOffsetTokenizer(),
    )
    assert len(f_rows) == 6
    assert len(t_rows) == 2
    assert t_rows[1]["language"] == "en"
    assert float(t_rows[1]["delta_tau_en_minus_vi"]) == pytest.approx(0.2, abs=1e-4)
