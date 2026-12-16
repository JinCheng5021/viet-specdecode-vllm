# Báo cáo Tuần 2 — Tín (TV4)

* **Nhánh làm việc:** `ttins`
* **Thời gian:** Tuần 2 (07/12/2026 – 13/12/2026)
* **Vai trò:** Chấm Pilot Thinking, Kiểm chứng Lossless Bước 1 (Phần 3A), Chấm Toán BF16 (Phần 3B) & Soạn Experimental Setup (ACL)

---

## 1. Công việc đã hoàn thành

1. **Đồng bộ nhánh `ttins` với `origin/main` (commit `6b1cc6a`):**
   * Thực hiện `git merge --ff-only origin/main` lấy trọn bộ code Tuần 1 đã gộp của cả 5 thành viên (bao gồm `benchmarks/`, `eval_nlp/sum_eval/`, `eval_nlp/vn_analysis/`, `configs/serving/`, `demo_app/`, `paper/acl_en/`).
   * Kiểm tra `git config user.email` (`nonametg1702@gmail.com`) và tuân thủ nguyên tắc làm việc trên nhánh `ttins`.
2. **Hoàn thiện bộ điều phối đánh giá & rà soát định tính Tuần 2 (commit `eab351f`):**
   * **Nâng cấp `eval_nlp/math_eval/math_eval.py`:** Bổ sung `extract_final_answer_with_method()` (trả về đồng thời đáp án chuẩn hóa và tầng trích xuất `primary_prefix` / `hash_prefix` / `boxed` / `secondary_prefix` / `last_number` / `none` phục vụ kiểm tra lỗi thủ công) và xử lý biểu thức chứa `=` ngay trên dòng đáp án (ví dụ `Đáp án cuối cùng: 5 + 3 = 8` → `8`) trong `_first_valid_number()`.
   * **Nâng cấp `eval_nlp/exact_match/exact_match.py`:** Bổ sung `evaluate_exact_match_pair_detailed()` và cờ CLI `--divergent-out` xuất chi tiết từng mẫu lệch token (`first_div_pos`, `spec_div_token_id`, `ref_div_token_id`, đoạn trích văn bản quanh vị trí lệch, và đánh dấu `answer_changed` cho bài toán).
   * **Xây dựng `eval_nlp/run_week2_eval.py`:** Script chạy một lệnh (`python -m eval_nlp.run_week2_eval --phase ...`) tự động nhận diện file `.jsonl.gz` trong `results/raw/` theo `SCHEMA_CONTRACT.md` cho đủ 3 pha:
     * `pilot`: Chấm đối chiếu `pilot_math_think` vs. `pilot_math_nothink` trên 50 mẫu `pilot_vigsm8k_50.jsonl`, xuất `pilot_thinking_summary.csv` (9 cột), `pilot_thinking_per_sample.jsonl` (8 khóa) và `pilot_thinking_report.md` (gồm Pass@1, tỷ lệ cắt cụt, CJK, lặp vòng, độ dài token, $\tau/\alpha$, bảng đối cặp `both_correct` / `think_only` / `nothink_only` / `both_wrong`, và đề xuất chốt `enable_thinking`).
     * `step1_exact`: Chạy Phần 3A cho đủ 8 cặp Bước 1 (4 Drafter BF16 × 2 tác vụ Tóm tắt & Toán), xuất `exact_match_summary.csv` (11 cột chuẩn §7.2) và `exact_match_divergence_audit.md` liệt kê mẫu lệch + ảnh hưởng tới đáp án cuối.
     * `step1_math`: Chạy Phần 3B cho 5 cấu hình BF16 trên 250 mẫu `global_mgsm_vi_250.jsonl`, xuất `math_eval_summary.csv` (9 cột chuẩn §7.3), `math_eval_per_sample.jsonl` và `math_error_audit.md` (bảng so sánh 5 cấu hình + trích xuất sẵn tối đa 10 mẫu sai của `bf16__base` kèm đề bài, đáp án đúng, đáp án trích xuất, phương pháp trích xuất và cờ lỗi để rà soát thủ công).
   * **Mở rộng bộ kiểm thử (`tests/test_math_eval.py`, `tests/test_exact_match.py`, `tests/test_week2_eval.py`):** Thêm test cho phương thức trích xuất, lệch token chi tiết và test end-to-end toàn bộ 3 pha trên dữ liệu đóng băng thật (chạy hoàn toàn trong `tmp_path`), cộng thêm test khẳng định script báo lỗi sạch và không ghi file giả khi `results/raw/` trống.
3. **Soạn bản nháp tiếng Anh phần *Datasets, Prompting & TV4 Evaluation Metrics* (`paper/acl_en/sections/03_methodology.tex`, commit `ab9c54b`):**
   * Hoàn thiện `\subsection{Vietnamese Datasets and Prompting Protocol}` kèm bảng tổng hợp `booktabs` (`\label{tab:datasets}`), số liệu phân tầng chính xác của 5 tập dữ liệu đóng băng (`xlsum_vi_300`, `xlsum_vi_sweep64`, `global_mgsm_vi_250`, `global_mgsm_vi_sweep64`, `pilot_vigsm8k_50`), quy trình lọc trùng đa tầng `vi_gsm8k` ↔ `Global-MGSM` (0% giao nhau), quy ước tách dữ liệu khỏi prompt (`configs/prompts/*.yaml`), tắt `--reasoning-parser` và giao thức Pilot Thinking.
   * Hoàn thiện phần của TV4 trong `\subsection{Evaluation Metrics}` cho Phần 3A (`vllm_api` vs. `retokenized`, `first_div_pos`) và Phần 3B (loại `<think>`, 5 tầng trích xuất, chuẩn hóa số Việt/quốc tế bằng `Decimal`, phát hiện CJK / lặp 8-gram / cắt cụt), giữ nguyên các khối comment TODO của TV1/TV2/TV3/TV5 để không gây xung đột merge.

---

## 2. Bằng chứng kiểm chứng kỹ thuật

1. **Unit & End-to-End Tests (`pytest -v`):**
   ```text
   $ .\.venv\Scripts\pytest.exe -v tests/test_pr1_data_prompts.py tests/test_math_eval.py tests/test_exact_match.py tests/test_week2_eval.py
   ============================= 82 passed in 5.28s ==============================
   ```
   * Gồm 13 test dữ liệu/prompt PR1, 57 test `math_eval`, 8 test `exact_match` (có kiểm thử tokenizer `Qwen/Qwen3-8B` thật và `--divergent-out`), và 4 test end-to-end `run_week2_eval.py` (Pilot 50 câu, Phần 3A đủ 8 cặp 300+250 mẫu, Phần 3B 250 mẫu + rà soát lỗi, và chặn ghi CSV giả khi thiếu dữ liệu raw).
2. **Lint (`ruff check`):**
   ```text
   $ .\.venv\Scripts\ruff.exe check data/scripts eval_nlp/math_eval eval_nlp/exact_match eval_nlp/run_week2_eval.py tests/test_pr1_data_prompts.py tests/test_math_eval.py tests/test_exact_match.py tests/test_week2_eval.py
   All checks passed!
   ```
3. **Kiểm chứng bất biến dữ liệu đóng băng (`validate_frozen.py`):**
   * `ALL VALIDATION CHECKS PASSED.` (`xlsum_vi_300`: 300, `xlsum_vi_sweep64`: 64, `global_mgsm_vi_250`: 250, `global_mgsm_vi_sweep64`: 64, `pilot_vigsm8k_50`: 50; `max_char_4gram_jaccard = 0.2086`, `max_word_jaccard = 0.3846`).
4. **Kiểm tra Encoding, LaTeX & Tính trung thực dữ liệu:**
   * 10/10 file TV4 Tuần 2 (`eval_nlp/`, `tests/`, `paper/acl_en/sections/03_methodology.tex`, `docs/weekly_reports/week2/tin_report.md`): **UTF-8 không BOM, 0 CRLF (100% LF), 100% Unicode NFC**.
   * `paper/acl_en/sections/03_methodology.tex`: 100% ASCII an toàn cho `pdflatex` + `[T1]{fontenc}`, cân bằng ngoặc `{`/`}`, toàn bộ 8 key `\citep{...}` khớp `paper/acl_en/custom.bib`.
   * `results/eval/`: Không chứa bất kỳ file CSV/JSONL giả lập nào (chỉ có 2 file phân tích tokenizer của TV5 từ `main`).

---

## 3. Vấn đề gặp phải & Cách xử lý

1. **Chưa có dữ liệu raw Lượt 1 (`results/raw/*.jsonl.gz`) trên `origin/main` / `origin/thanh` tại thời điểm chốt Tuần 2:**
   * *Hiện trạng:* Thành (TV1) đã đẩy runner `configs/serving/run_turn1.sh` lên nhánh `origin/thanh`, nhưng chưa có file `results/raw/*.jsonl.gz` nào từ GPU A100 được push lên repository.
   * *Xử lý:* Tuân thủ tuyệt đối nguyên tắc trung thực khoa học — **không tự sinh số liệu giả** đưa vào `results/eval/`. Thay vào đó, toàn bộ pipeline chấm Pilot, Phần 3A và Phần 3B + sinh báo cáo kiểm tra thủ công đã được đóng gói thành một lệnh duy nhất và kiểm thử end-to-end trong `tmp_path`. Ngay khi Thành đẩy `results/raw/*.jsonl.gz` lên `main`, chỉ cần chạy:
     ```bash
     .\.venv\Scripts\python.exe -m eval_nlp.run_week2_eval --phase all
     ```
     để xuất tức thì toàn bộ `pilot_thinking_*`, `exact_match_summary.csv`, `math_eval_summary.csv` và các báo cáo audit.
2. **Dòng đáp án cuối chứa cả phép tính trước kết quả (ví dụ `Đáp án cuối cùng: 5 + 3 = 8`):**
   * *Xử lý:* Bổ sung ưu tiên lấy số sau dấu `=` cuối cùng trong `_first_valid_number()` (khi ngoài `\boxed{...}`), đồng thời giữ fallback về toàn đoạn nếu sau `=` không có số hợp lệ.
3. **Nguy cơ lỗi font `pdflatex` `[T1]{fontenc}` với ký tự tiếng Việt trong `03_methodology.tex`:**
   * *Xử lý:* Giữ toàn bộ phần nội dung LaTeX tiếng Anh thuần ASCII (dùng `Dap an cuoi cung` trong ví dụ mô tả định dạng) để biên dịch sạch không lỗi mã hóa trên Overleaf/TeX Live.

---

## 4. Tài liệu / Paper đã đọc & Điểm rút ra áp dụng

* **Biên bản Go/No-Go Lượt 0 (`docs/go_nogo_week1.md`) & Runner Lượt 1 (`configs/serving/run_turn1.sh`):**
  * Lượt 0 trên `Qwen/Qwen3-8B` cho thấy sự khác biệt rõ rệt về độ dài chấp nhận $\tau$ giữa chế độ tắt thinking (`VI_no_think`: DSpark $\tau = 1.95$, DFlash $\tau = 1.84$) và bật thinking (`VI_think`: DSpark $\tau = 2.65$, DFlash $\tau = 2.65$), nhưng chế độ thinking tiêu tốn nhiều token sinh hơn (`max_tokens=2048`). Do đó `run_week2_eval.py` tích hợp cả Pass@1, tỷ lệ cắt cụt (`truncation_pct`) lẫn $\tau/\alpha$ trung bình vào cùng bảng đối chiếu Pilot để nhóm có đủ căn cứ kỹ thuật chốt `enable_thinking`.
* **Hiện tượng bất định dấu phẩy động (Floating-Point Non-Determinism) khi verify song song trên GPU:**
  * Dù Speculative Decoding bảo toàn phân phối theo lý thuyết (Leviathan et al., ICML 2023), việc thay đổi kích thước ma trận xác minh ($K+1$ token song song) và kernel lượng tử hóa có thể làm đổi thứ tự cộng dấu phẩy động BF16/FP16 tại các bước biên có logit sát nhau. Vì vậy, ngoài `seq_exact_match_pct` và `first_div_pos`, việc tự động đánh dấu `answer_changed` trên các mẫu Toán bị lệch token giúp phân biệt ngay sai khác vô hại về diễn đạt với sai khác làm đổi đáp án số cuối.

---

## 5. Kế hoạch Tuần 3

* Ngay khi Thành (TV1) merge dữ liệu raw Lượt 1 (`results/raw/*.jsonl.gz`) lên `main`:
  1. Chạy `python -m eval_nlp.run_week2_eval --phase all` để xuất toàn bộ bảng Pilot Thinking, `results/eval/exact_match_summary.csv` (8 cặp Bước 1) và `results/eval/math_eval_summary.csv` + `math_eval_per_sample.jsonl` (Bước 1).
  2. Rà soát thủ công `exact_match_divergence_audit.md` và 5–10 mẫu sai trong `math_error_audit.md`, điền số liệu Pilot thật vào chỗ trống `% TODO(Turn 1)` trong `paper/acl_en/sections/03_methodology.tex`.
* Tiếp nhận dữ liệu **Bước 2/3** (`W4A16` và `W8A8` + 2 Drafter tốt nhất) từ Lượt 2 trên A100:
  * Chạy Phần 3A đối chiếu Quantization (`--sweep64-only`, 64 mẫu/tác vụ) và Phần 3B `math_eval` trên `global_mgsm_vi_250.jsonl` cho `W4A16` và `W8A8`.
  * Thực hiện phân tích lỗi định tính so sánh `BF16` vs. `W4A16` vs. `W8A8` và viết phần kết quả Phần 3A + Giải toán Phần 3B trong `paper/acl_en/sections/04_experiments.tex`.
