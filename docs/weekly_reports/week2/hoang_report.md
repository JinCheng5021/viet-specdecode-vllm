# Báo cáo Tuần 2 — Hoàng (TV5)

* **Nhánh làm việc:** `hoang`
* **Thời gian:** Tuần 2 (07/12/2026 – 13/12/2026)
* **Vai trò:** Summarization Eval (`ROUGE-vi`, `Gemini Judge`), VN Tokenizer Analysis & ACL Paper Drafting

---

## 1. Công việc đã hoàn thành

1. **Tách thư mục checkpoint cho Dry-run trong `eval_nlp/sum_eval/gemini_judge.py`:**
   * Sửa logic định tuyến đầu ra CLI để `--dry-run` (mặc định ghi vào `results/eval/dry_run/`) và `--mock-api` (`results/eval/dry_run/mock/`) **không dùng chung file checkpoint** `results/eval/gemini_judge_raw.jsonl` của benchmark thật, tránh việc chạy dry-run vô tình đánh dấu các `sample_id` thật là đã chấm.
   * Bổ sung kiểm thử `test_gemini_judge_cli_keeps_dry_runs_out_of_benchmark_checkpoint` trong `tests/test_tv5_eval_vn.py`.
2. **Kiểm chứng lại chu trình Dry-run & Resume (`eval_nlp/sum_eval/dry_run_mock_log.json`):**
   * Chạy kiểm chứng 12 mẫu `xlsum` giả lập với `--mock-api` và xác nhận lần chạy resume kế tiếp bỏ qua đủ 12 `judge_uid` đã lưu (`judged_now=0`, `skipped_existing=12`).
3. **Soạn bản nháp các mục phụ trách trong Báo cáo ACL (`paper/acl_en/` & `paper/acl_vi/`):**
   * `paper/acl_en/sections/03_methodology.tex` & `paper/acl_vi/sections/03_methodology.tex`: Viết mục *Evaluation Metrics — Summarization quality* mô tả chuẩn hóa ROUGE-1/2/L âm tiết tiếng Việt (Unicode NFC, lowercase, bỏ dấu câu, tách khoảng trắng) và quy trình chấm Gemini Judge (`gemini-3.5-flash-lite`, `temperature=0`, thang 1–5 cho `faithfulness`, `coverage`, `naturalness`, kế thừa điểm BF16 khi lossless).
   * `paper/acl_en/sections/04_experiments.tex` & `paper/acl_vi/sections/04_experiments.tex`: Viết phần *Vietnamese tokenizer fertility* với số liệu thực tế từ `results/eval/vn_fertility_summary.csv` (`xlsum`: `1.15` token/âm tiết văn bản vs. `3.17` token/cụm số-biểu thức; `global-mgsm`: `1.18` vs. `2.02`; tỷ lệ tách đa subword tương ứng `13.34%`/`82.30%` và `16.01%`/`60.47%`) và phần thiết lập *Acceptance analysis* ($\tau$).

---

## 2. Bằng chứng kiểm chứng kỹ thuật

* **`ruff check eval_nlp/ tests/test_tv5_eval_vn.py`:** `All checks passed!`
* **`pytest -v tests/test_tv5_eval_vn.py`:** **6/6 passed (`1.00s`)**:
  * `test_rouge_vi_no_external_word_segmenters` — `PASSED`
  * `test_rouge_vi_normalization_and_scoring` — `PASSED`
  * `test_gemini_judge_rate_limiter_backoff_and_resume` — `PASSED`
  * `test_gemini_judge_cli_keeps_dry_runs_out_of_benchmark_checkpoint` — `PASSED`
  * `test_tokenizer_fertility_separation_and_schemas` — `PASSED`
  * `test_token_acceptance_vi_correlation_schema` — `PASSED`
* **Log dry-run giả lập (`eval_nlp/sum_eval/dry_run_mock_log.json`):** `judged_now=12`, `validated_checkpoint_records=12`, `resume.skipped_existing=12`, `mean_prompt_tokens=1183.83`, `mean_output_tokens=36.0`.

---

## 3. Vấn đề gặp phải & Phụ thuộc hiện tại

1. **Chưa chạy được phân tích $\tau$ Bước 1 (`token_acceptance_vi.py`) và chấm chất lượng Bước 3B (`rouge_vi.py`, `gemini_judge.py`):** Trên `origin/main` hiện tại `results/raw/` chưa có file `.jsonl.gz` từ GPU A100 của TV1 (Thành).
2. **Chưa chạy live dry-run `gemini-3.5-flash-lite`:** Môi trường máy cá nhân vẫn chưa cấu hình `GEMINI_API_KEY`; sẽ chạy ngay trước đợt chấm thật 900 mẫu Bước 3B (hoặc ngay khi có API key).

---

## 4. Tài liệu / Paper đã tham chiếu trong tuần

* `docs/SCHEMA_CONTRACT.md` (§7.1, §7.4, §7.5, §7.6) và `results/eval/vn_fertility_summary.csv`.
* **XL-Sum** (Hasan et al., Findings of ACL-IJCNLP 2021) & **MGSM** (Shi et al., ICLR 2023) để trích dẫn chính xác quy mô và cấu trúc nguồn dữ liệu trong `04_experiments.tex`.

---

## 5. Kế hoạch Tuần 3

* Ngay khi Thành (TV1) đẩy `results/raw/*.jsonl.gz` Bước 1 lên `main`: chạy `eval_nlp/vn_analysis/token_acceptance_vi.py` xuất `results/eval/vn_tau_correlation.csv` và điền kết quả tương quan vào `04_experiments.tex`.
* Ngay khi có output `bf16__base__*__sum.jsonl.gz` và các bản Quantized (`w4a16`, `w8a8`) từ Bước 2 + xác nhận lossless Phần 3A từ Tín: chạy `rouge_vi.py` (`sum_rouge_summary.csv`) và 900 lượt `gemini_judge.py` (chia 2 ngày, 450 req/ngày) để bàn giao bảng điểm Pareto cho Sơn vẽ biểu đồ.
* Đồng bộ với nhánh `quang` sau khi merge vào `main` và hoàn thiện tiếp `04_experiments.tex`, `05_discussion.tex`, `06_conclusion.tex`.
