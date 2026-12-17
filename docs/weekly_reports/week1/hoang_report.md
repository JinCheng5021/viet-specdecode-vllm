# Báo cáo Tuần 1 — Hoàng (TV5)

* **Nhánh làm việc:** `hoang`
* **Thời gian:** Tuần 1 (01/12/2026 – 06/12/2026)
* **Vai trò:** Summarization Eval (`ROUGE-vi`, `Gemini Judge`) & Vietnamese Tokenizer/Linguistic Analysis

---

## 1. Công việc đã hoàn thành

1. **Bộ chấm ROUGE tiếng Việt chuẩn âm tiết (`eval_nlp/sum_eval/rouge_vi.py`):**
   * Triển khai độc lập 100% bằng Python chuẩn (tuyệt đối **không import** thư viện tách từ ngoài như `underthesea`/`pyvi`) theo đúng `docs/SCHEMA_CONTRACT.md` §7.4 & §8.
   * Chuẩn hóa văn bản theo đúng thứ tự: Unicode NFC $\to$ `lower()` $\to$ thay toàn bộ dấu câu (`unicodedata.category(ch).startswith("P")`) bằng khoảng trắng $\to$ tách theo khoảng trắng thành chuỗi âm tiết tiếng Việt.
   * Tính `ROUGE-1`, `ROUGE-2`, `ROUGE-L` (F1, thang `0.0–100.0`), lọc đúng `repeat_idx == 0` và `http_status == 200` từ `results/raw/{config_id}.jsonl.gz`, xuất bảng tổng hợp `results/eval/sum_rouge_summary.csv`.
2. **Pipeline LLM-as-a-Judge (`eval_nlp/sum_eval/gemini_judge.py`):**
   * Xây dựng pipeline sử dụng SDK `google-genai` cho model **`gemini-3.5-flash-lite`** với `temperature=0.0` và **Structured Outputs (JSON Schema)** chấm 3 tiêu chí (`faithfulness`, `coverage`, `naturalness` thang nguyên `1–5` + `brief_rationale` tối đa 25 từ tiếng Việt, kèm rubric chống length bias).
   * Tích hợp `SlidingWindowRateLimiter` giới hạn nghiêm ngặt **`<= 12 RPM`** (tuân thủ Free Tier RPM $\le 15$, TPM $\le 250\text{k}$, RPD $\le 500$), tự động retry với **exponential backoff + jitter** khi gặp HTTP `429`/`5xx`, hỗ trợ `--max-requests` (450/ngày để chia 2 ngày cho 900 mẫu Bước 3B), và checkpoint/resume từng mẫu theo khóa `judge_uid = "{config_id}__{sample_id}"` vào `results/eval/gemini_judge_raw.jsonl`.
   * Tổng hợp tự động bảng `results/eval/sum_judge_summary.csv` (với `overall_mean`) phục vụ vẽ đường biên Pareto.
3. **Phân tích Tokenizer & Tương quan tiếng Việt (`eval_nlp/vn_analysis/`):**
   * `eval_nlp/vn_analysis/tokenizer_fertility.py`: Đo thống kê độ dài token (`min`, `median`, `mean`, `P95`, `max`), chỉ số **fertility** và `multi_subword_ratio_pct` của tokenizer thật **`Qwen/Qwen3-8B`** trên 2 tập đóng băng `xlsum_vi_300.jsonl` và `global_mgsm_vi_250.jsonl`, sử dụng `offset_mapping` trong ngữ cảnh thực tế và tách riêng `vi_text`, `math_expr_digits`, `overall`.
   * Xuất 2 bảng kết quả thực tế: `results/eval/vn_fertility_summary.csv` (khớp schema `SCHEMA_CONTRACT.md` §7.6.1) và `results/eval/vn_token_length_stats.csv`.
   * `eval_nlp/vn_analysis/token_acceptance_vi.py`: Sẵn sàng script Bước 1 để join `mean_acceptance_length` ($\tau$) từ `results/raw/*.jsonl.gz`, tính tương quan Spearman/Pearson và tứ phân vị `q1..q4_tau_mean` cho toàn bộ 7 `feature_name` chuẩn trong §7.6.2 (`results/eval/vn_tau_correlation.csv`).
4. **Bộ kiểm thử tự động (`tests/test_tv5_eval_vn.py`):**
   * Kiểm thử AST đảm bảo `rouge_vi.py` không import thư viện tách từ ngoài, kiểm tra chuẩn hóa NFC/NFD và công thức ROUGE-1/2/L, kiểm tra rate limiter $\le 12$ RPM, exponential backoff khi gặp 429, checkpoint/resume 12 mẫu theo `judge_uid`, và toàn bộ schema CSV đầu ra.

---

## 2. Bằng chứng kiểm chứng kỹ thuật

### 2.1. Kết quả phân tích thực tế Tokenizer `Qwen/Qwen3-8B` (`results/eval/vn_fertility_summary.csv`)

```text
dataset     | segment_type     | n_samples | total_words_or_syllables | total_qwen3_tokens | fertility | multi_subword_ratio_pct
xlsum       | vi_text          |       300 |                   160259 |             184163 |    1.1492 |                   13.34
xlsum       | math_expr_digits |       290 |                     2520 |               7981 |    3.1671 |                   82.30
xlsum       | overall          |       300 |                   162779 |             192144 |    1.1804 |                   14.41
global_mgsm | vi_text          |       250 |                    13667 |              16073 |    1.1760 |                   16.01
global_mgsm | math_expr_digits |       245 |                      812 |               1637 |    2.0160 |                   60.47
global_mgsm | overall          |       250 |                    14479 |              17710 |    1.2232 |                   18.50
```

* **Phân bố độ dài token toàn văn (`results/eval/vn_token_length_stats.csv`):**
  * `xlsum` (`source_text`, 300 mẫu): `min=129`, `median=642.0`, `mean=698.66`, `P95=1271.55`, `max=1660`.
  * `xlsum` (`reference_summary`, 300 mẫu): `min=19`, `median=39.0`, `mean=40.42`, `P95=58.05`, `max=75`.
  * `global_mgsm` (`question`, 250 mẫu): `min=30`, `median=74.5`, `mean=79.08`, `P95=140.55`, `max=194`.

### 2.2. Kiểm thử tự động (`pytest`), Lint (`ruff`) & Dry-run CLI

* **`ruff check eval_nlp/ tests/test_tv5_eval_vn.py`:** `All checks passed!`
* **`pytest -v tests/test_tv5_eval_vn.py`:** **5/5 passed**:
  * `test_rouge_vi_no_external_word_segmenters` — `PASSED`
  * `test_rouge_vi_normalization_and_scoring` — `PASSED`
  * `test_gemini_judge_rate_limiter_backoff_and_resume` — `PASSED`
  * `test_tokenizer_fertility_separation_and_schemas` — `PASSED`
  * `test_token_acceptance_vi_correlation_schema` — `PASSED`
* **Dry-run `gemini_judge.py` (12 mẫu `xlsum` với `--mock-api`):** Đã kiểm chứng thành công quy trình tạo prompt, structured output schema, checkpoint/resume theo `judge_uid`, và tổng hợp `sum_judge_summary.csv` (`judged_now=12`, ước lượng từ mock backend: `mean_prompt_tokens=1183.83`, `mean_output_tokens=36.0`, `mean_total_tokens=1219.83`, tương đương ~`1,097,850` tokens cho 900 mẫu). *(Ghi chú: chưa có `GEMINI_API_KEY` trong môi trường hiện tại nên chưa chạy live API call tới `gemini-3.5-flash-lite`; xem Mục 3).*

Lần chạy lại ngày 13/12 lưu [log dry-run giả lập](../../../eval_nlp/sum_eval/dry_run_mock_log.json). Cả 12 bản ghi đều hợp lệ theo schema. Lần chạy tiếp bỏ qua đủ 12 mẫu đã lưu và tạo 0 bản ghi mới. CLI mặc định lưu checkpoint của dry-run Gemini thật trong `results/eval/dry_run/` và dry-run giả lập trong `results/eval/dry_run/mock/`.

---

## 3. Vấn đề gặp phải & Điểm cần hoàn tất

1. **Chưa chạy live dry-run `gemini-3.5-flash-lite` trên API thật.** Máy hiện tại cần `GEMINI_API_KEY` trong môi trường hoặc file `.env` để chạy lệnh sau.
   ```bash
   .venv/bin/python -m eval_nlp.sum_eval.gemini_judge --dry-run --dry-run-samples 12 --log-out eval_nlp/sum_eval/dry_run_log.json
   ```
2. **Số liệu `math_expr_digits` bị tách subword mạnh trên `Qwen3-8B`:** Trên `xlsum` (ngày tháng, số liệu báo chí) fertility của cụm số/biểu thức lên tới `3.1671` (82.30% bị tách đa subword), còn trên `global-mgsm` là `2.0160` (60.47%). Đây là bằng chứng định lượng tốt để lý giải tại sao bước sinh lời giải Toán giàu con số có độ dài chấp nhận $\tau$ khác biệt rõ so với văn bản xuôi tiếng Việt.

---

## 4. Tài liệu / Paper đã đọc

* **ROUGE: A Package for Automatic Evaluation of Summaries** — Chin-Yew Lin (ACL Workshop 2004).
* **Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena** — Zheng et al. (NeurIPS 2023, arXiv:2306.05685).
* **Nguyên lý Byte-level BPE Tokenizer & Multilingual Tokenization Fertility** (tài liệu `Qwen3` tokenizer & `offset_mapping`).
* **Các điểm rút ra áp dụng trực tiếp:**
  1. Trong tiếng Việt, nếu dùng thư viện tách từ ngoài hoặc bộ tách mặc định tiếng Anh sẽ gây lệch không tái lập hoặc đếm sai ranh giới đơn vị; tách theo âm tiết chuẩn hóa NFC + bỏ dấu câu đảm bảo công bằng và tái lập 100%.
  2. LLM-as-a-Judge dễ mắc thiên vị độ dài (verbosity bias) và không ổn định định dạng; khắc phục bằng `temperature=0.0`, Structured Outputs JSON Schema, và rubric nêu rõ tiêu chuẩn súc tích 3–5 câu.
  3. Đo fertility bằng `offset_mapping` trên văn bản nguyên vẹn phản ánh đúng cách Byte-level BPE gộp khoảng trắng đầu âm tiết (`Ġ`), tránh sai lệch khi tách từng từ riêng lẻ.

---

## 5. Kế hoạch Tuần 2

* Chạy live dry-run 12 mẫu `gemini-3.5-flash-lite` khi có `GEMINI_API_KEY`. Mã Tuần 1 đã vào `main` ở commit `6b1cc6a`.
* Khi Thành (TV1) đẩy log Bước 1 (`results/raw/*.jsonl.gz`), chạy `eval_nlp/vn_analysis/token_acceptance_vi.py` để hoàn tất phân tích tương quan $\tau$ (`results/eval/vn_tau_correlation.csv`) cho bài báo.
* Chạy ROUGE và Gemini Judge Bước 3B khi có log đầy đủ của 300 bài XL-Sum ở mỗi cấu hình BF16 baseline, W4A16 và W8A8 đã chốt. Gửi hai bảng điểm theo `config_id` cho Sơn để ghép biểu đồ Pareto. Điểm chất lượng BF16 chỉ áp dụng cho cấu hình BF16 có drafter sau khi Tín xác nhận khớp token ở Bước 3A.
