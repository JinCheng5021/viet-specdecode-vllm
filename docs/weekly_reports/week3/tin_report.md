# Báo cáo Tuần 3 — Tín (TV4)

* **Nhánh làm việc:** `ttins`
* **Thời gian:** Tuần 3 (14/12/2026 – 25/12/2026)
* **Vai trò:** Kiểm chứng Lossless Quantization (Phần 3A), Chấm Toán Bước 3B (`BF16`, `W4A16`, `W8A8`), Phân tích Lỗi Định tính & Soạn Kết quả Phần 3A/3B Giải toán (`04_experiments.tex`)

---

## 1. Công việc đã hoàn thành

1. **Đồng bộ `origin/main` trọn bộ dữ liệu GPU Lượt 2 (Phiên 1 & Phiên 2) từ TV1 (fast-forward lên commit `73dd028`):**
   * Nhận đầy đủ output GPU Lượt 2 trên `1x A100-PCIE-40GB`, gồm 12 file `results/raw/{w4a16,w8a8}__{base,dspark,small06b}__*__b1__ctxstd__cg__t0__{sum,math}.jsonl.gz`, `results/system_summary.csv`, `results/run_manifest.csv`, cùng các cập nhật Tuần 2/3 đã merge của TV2, TV3, TV5.
   * Xác nhận `git config user.email` (`nonametg1702@gmail.com`) khớp tài khoản GitHub cá nhân và giữ toàn bộ công việc trên nhánh `ttins`.
2. **Nâng cấp pipeline đánh giá & sửa lỗi phát hiện `k_mode` chuẩn Bước 1 (commit `11e22b5`):**
   * **`eval_nlp/run_week2_eval.py`:** Bổ sung `CANONICAL_K_MODE` (`base: k0`, `small06b: k5`, `eagle3: k5`, `dflash: k7`, `dspark: k7`) trong `_discover_raw_files()` để các file `sweep64` Lượt 2 như `bf16__small06b__k7` không ghi đè bản Full 300/250 `bf16__small06b__k5`.
   * **`eval_nlp/run_week3_eval.py`:** Triển khai script chạy một lệnh (`python -m eval_nlp.run_week3_eval --phase all`) tự động thực thi:
     * Phần 3A trên đủ **16 cặp** (`8 BF16 Full` + `4 W4A16 sweep64` + `4 W8A8 sweep64`, lọc `in_sweep64 == true` và join theo `sample_id`) kèm bảng đối chiếu liên Drafter và phân tích sai khác kernel theo độ chính xác.
     * Phần 3B Giải toán trên trọn bộ **250 mẫu Full** cho đủ 7 cấu hình (`5 BF16` + `w4a16__dspark__k7` + `w8a8__dspark__k7`), kèm kiểm tra đối cặp so với `bf16__base`, đối chiếu phụ `sweep64` (trong bộ nhớ, không lẫn vào CSV chuẩn) và audit định tính từng mẫu sai.
   * **`tests/test_week3_eval.py`:** Bổ sung 4 test end-to-end kiểm chứng chọn đúng `small06b__k5`, chạy 16 cặp Phần 3A, 7 cấu hình Full-250 Phần 3B, và fail sạch khi thiếu dữ liệu đầu vào.
3. **Chạy chấm thực tế trọn bộ Lượt 2 trên dữ liệu GPU thật (`results/eval/`, commit `64838f9`):**
   * **Phần 3A Quantization (`results/eval/exact_match_summary.csv`, `exact_match_divergence_audit.md`):** Hoàn tất đủ 16 dòng (100% dùng `vllm_api` token IDs), đối chiếu cả `dspark` và `small06b` với `Target-only` ở `W4A16` và `W8A8`, và đối chiếu chéo `dspark` vs. `small06b`.
   * **Phần 3B Giải toán (`results/eval/math_eval_summary.csv`, `math_eval_per_sample.jsonl`, `math_error_audit.md`):** Hoàn tất đủ 7 cấu hình Full 250 mẫu (`1.750` dòng per-sample), cung cấp đủ 3 mốc Pareto (`bf16__base`/`bf16__dspark`, `w8a8__dspark`, `w4a16__dspark`) cho TV2 vẽ biểu đồ Bước 3 và hoàn thành rà soát thủ công toàn bộ 6 mẫu suy giảm mới trên `W4A16` cũng như 10 mẫu sai không cắt cụt trên `W8A8`.
4. **Soạn thảo bản nháp Kết quả Phần 3A & Phần 3B Giải toán trong ACL (`paper/acl_en/sections/04_experiments.tex`, commit `4f1b593`):**
   * Hoàn thành hai đoạn `\paragraph{Lossless Verification Across Precisions (Part 3A).}` (kèm bảng `\label{tab:lossless_exact_match}`) và `\paragraph{Vietnamese Mathematical Reasoning Quality and Error Analysis (Part 3B).}` (kèm bảng `\label{tab:math_eval_quant}`), giữ nguyên toàn bộ nội dung của TV5 và các comment TODO của TV1/TV2/TV5.

---

## 2. Bằng chứng kiểm chứng kỹ thuật

### 2.1. Kết quả Phần 3A — Lossless Exact Match Toàn Dự án (`results/eval/exact_match_summary.csv`)

| Prec. (Scope) | Task | Drafter vs. `base` | N | Source | Seq EM (%) | Token Match (%) | Min / Mean / Med 1st Div | Pos-0 | Đổi đáp án (Non-Trunc / Trunc) | Inter-Drafter EM |
| :--- | :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `BF16` (`full`) | `sum` | `small06b`/`eagle3`/`dflash`/`dspark` | 300 | `vllm_api` | **48.67** | **77.22** | 2 / 84.99 / 86.0 | 0 | N/A | **100.00%** |
| `BF16` (`full`) | `math` | `small06b`/`eagle3`/`dflash`/`dspark` | 250 | `vllm_api` | **14.00** | **31.12** | 6 / 189.04 / 148.0 | 0 | 13 (**0** / 13) | **100.00%** |
| `W4A16` (`sweep64`) | `sum` | `dspark` / `small06b` | 64 | `vllm_api` | **48.44** | **76.18** | 18 / 82.67 / 77.0 | 0 | N/A | **100.00%** |
| `W4A16` (`sweep64`) | `math` | `dspark` / `small06b` | 64 | `vllm_api` | **12.50** | **28.91** | 10 / 184.32 / 162.0 | 0 | 7 (**2** / 5) | **100.00%** |
| `W8A8` (`sweep64`) | `sum` | `dspark` / `small06b` | 64 | `vllm_api` | **0.00** | **26.04** | 2 / 34.88 / 22.0 | 0 | N/A | **100.00%** |
| `W8A8` (`sweep64`) | `math` | `dspark` / `small06b` | 64 | `vllm_api` | **0.00** | **10.58** | 6 / 67.16 / 43.0 | 0 | 5 (**0** / 5) | **100.00%** |

* **Kiểm chứng độc lập Drafter:** Cả `dspark` và `small06b` trùng nhau **100.00%** từng token ở mọi mức nén (`BF16`, `W4A16`, `W8A8`) và có **0 mẫu lệch ở vị trí `0`**. Trên `W4A16` toán `sweep64`, chỉ `2/56` cặp không cắt cụt đổi đáp án (`mgsm_0065` đúng ở `base` và sai ở `dspark`, `mgsm_0160` sai cả hai phía với đáp án khác nhau) và Pass@1 `sweep64` giữ nguyên **82.81%** cho cả `base` lẫn `dspark`. Trên `W8A8` toán `sweep64`, **`0/53`** cặp không cắt cụt bị đổi đáp án.

### 2.2. Kết quả Phần 3B — Giải toán Bước 3 (`results/eval/math_eval_summary.csv` & `math_error_audit.md`)

| Cấu hình (`B=1, T=0`) | Speed (`tok/s`) | N | Pass@1 (%) | $\Delta$ vs. `BF16 Base` | CJK (%) | Rep Loop (%) | Truncation (%) | Mean Tok | Wrong (Non-Trunc / Trunc) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bf16__base__k0` | 75.2 | 250 | **88.80** (222/250) | +0.00 pp | 0.00 | 0.40 | 8.00 | 789.5 | 28 (8 / 20) |
| `bf16__small06b`/`eagle3`/`dflash`/`dspark` | 223.6 (`dspark`) | 250 | **87.20** (218/250) | -1.60 pp | 0.00 | 0.40 | 9.60 | 790.9 | 32 (9 / 23) |
| `w8a8__dspark__k7` | **281.6** (3.75$\times$) | 250 | **88.00** (220/250) | **-0.80 pp** | 0.00 | 0.00 | 8.00 | 777.4 | 30 (10 / 20) |
| `w4a16__dspark__k7` | **372.6** (4.96$\times$) | 250 | **85.60** (214/250) | -3.20 pp | 0.00 | 0.00 | 7.60 | 828.8 | 36 (17 / 19) |

* **Phân tích đối cặp & định tính (`math_error_audit.md`):**
  * **100% độ chính xác parser:** Mọi mẫu không cắt cụt ở cả 7 cấu hình đều khớp chuẩn `primary_prefix` (`0` lỗi trích xuất).
  * **`W8A8 + DSpark` bảo toàn suy luận gần như nguyên vẹn:** Đạt **88.00%** (`+0.80` pp so với `bf16__dspark`) và **0 mẫu suy giảm không cắt cụt** mới so với `bf16__base` (2 mẫu sai không cắt cụt thêm là `mgsm_0013` và `mgsm_0090`, vốn đã bị cắt cụt ở `bf16__base` nhưng cũng ra đáp án sai tương tự ở `bf16__dspark`).
  * **`W4A16 + DSpark` đánh đổi tốc độ lấy 6 ca suy giảm mới:** Ngoài 6 mẫu hồi phục từ nhóm cắt cụt của `bf16__base`, xuất hiện **6 ca suy giảm không cắt cụt mới** (`mgsm_0048`, `mgsm_0065`, `mgsm_0115`, `mgsm_0162`, `mgsm_0164`, `mgsm_0223`) do bỏ sót đại lượng phụ trong đề nhiều bước, làm tròn bất đẳng thức biên (`50D < 300` lấy `D <= 5` trên `mgsm_0115`), hoặc rò rỉ thẻ `<số>` từ mẫu prompt.

### 2.3. Kiểm thử tự động, Lint, Schema, Encoding & LaTeX

* `.\.venv\Scripts\pytest.exe -v tests/test_pr1_data_prompts.py tests/test_math_eval.py tests/test_exact_match.py tests/test_week2_eval.py tests/test_week3_eval.py`: **86 passed** (và **90 passed** khi chạy kèm `tests/test_tv3_demo.py`).
* `.\.venv\Scripts\ruff.exe check data/scripts/build_datasets.py data/scripts/validate_frozen.py eval_nlp/math_eval eval_nlp/exact_match eval_nlp/run_week2_eval.py eval_nlp/run_week3_eval.py tests/test_pr1_data_prompts.py tests/test_math_eval.py tests/test_exact_match.py tests/test_week2_eval.py tests/test_week3_eval.py`: **All checks passed!**
* `.\.venv\Scripts\python.exe data/scripts/validate_frozen.py`: **ALL VALIDATION CHECKS PASSED.**
* Kiểm tra toàn bộ file code, kết quả `results/eval/*`, `04_experiments.tex` và báo cáo này: **UTF-8 không BOM, 100% LF (`\n`), 100% Unicode NFC**; các dòng non-comment trong `paper/acl_en/sections/04_experiments.tex` **100% ASCII**, cân bằng ngoặc `{`/`}` và khớp toàn bộ key trong `paper/acl_en/custom.bib`.

---

## 3. Vấn đề gặp phải & Cách xử lý

1. **Xung đột tên file khi Turn 2 bổ sung `bf16__small06b__k7` (64 mẫu) vào `results/raw/`:**
   * *Vấn đề:* `K_MODE_PRIORITY` cũ trong `run_week2_eval.py` xếp `k7` ưu tiên hơn `k5`, khiến `_discover_raw_files()` có nguy cơ chọn nhầm bản `sweep64` `k7` thay vì bản Full Bước 1 `k5` của `small06b`.
   * *Xử lý:* Thêm `CANONICAL_K_MODE` ưu tiên chuẩn `k5` cho `small06b`/`eagle3` và `k7` cho `dflash`/`dspark`, kèm unit test hồi quy trong `tests/test_week3_eval.py`.
2. **Giải thích hiện tượng `W8A8` đạt `0.00% Seq EM` nhưng `100.00% Inter-Drafter EM` và `0/53` đổi đáp án không cắt cụt:**
   * *Phân tích:* Nhân CUTLASS INT8 (`W8A8`) có sai số lượng tử hóa kích hoạt nhạy hơn với kích thước batch `M=1` vs. `M=K+1` so với Marlin FP16/BF16 accumulation (`W4A16`), làm thay đổi phân phối token sớm hơn (trung vị pos `22`/`43`). Tuy nhiên, do `dspark` và `small06b` đều gửi xác minh với Target giống nhau ở mọi bước, cả hai trùng nhau 100% và mọi mẫu toán hoàn tất đều giữ nguyên đáp án số cuối.
   * *Xử lý:* Bổ sung cột `Min / Mean / Median 1st Div Pos`, `Pos-0 Divs`, `Inter-Drafter EM`, và phân tách rõ `Non-Trunc / Trunc` trong `exact_match_divergence_audit.md` và Bảng `\ref{tab:lossless_exact_match}` của `04_experiments.tex`.
3. **Ngăn dữ liệu `sweep64` của `w4a16/w8a8` `base`/`small06b` lọt vào `math_eval_summary.csv`:**
   * *Xử lý:* Đặt guardrail kiểm tra `n_samples == 250` trong `run_week3_math_eval()`, tách phần đối chiếu `sweep64` vào mục kiểm tra phụ trong `math_error_audit.md`.

---

## 4. Tài liệu / Paper đã đọc & Điểm rút ra áp dụng

* **MARLIN: Mixed-Precision Auto-Regressive Parallel Inference on Large Language Models** — Frantar et al. (2024, arXiv:2408.11743):
  * *Điểm rút ra:* Kernel giải nén trọng số 4-bit và nhân/cộng ở FP16/BF16 giúp tốc độ giải mã `W4A16 + DSpark` đạt đỉnh (`372.6 tok/s`, `4.96×`), đồng thời lý giải vì sao hành vi sai khác GEMM-vs-GEMV của `W4A16` bám sát `BF16` (`48.44%` vs. `48.67%` Seq EM), trong khi nhiễu lượng tử hóa 4-bit chủ yếu ảnh hưởng đến độ chính xác suy luận nhiều bước (`-3.20` pp).
* **SmoothQuant: Accurate and Efficient Post-Training Quantization for LLMs** — Xiao et al. (ICML 2023, arXiv:2211.10438):
  * *Điểm rút ra:* Lượng tử hóa cả trọng số lẫn kích hoạt (`W8A8` INT8) giữ vững năng lực suy luận toán tiếng Việt (`88.00%`, chỉ `-0.80` pp so với `BF16 Base`, không có hồi quy không cắt cụt mới) và trở thành điểm cân bằng chất lượng–tốc độ rất mạnh (`281.6 tok/s`) trên đường biên Pareto.
* **Language Models are Multilingual Chain-of-Thought Reasoners (`Global-MGSM`)** — Shi et al. (ICLR 2023):
  * *Điểm rút ra:* Việc rà soát lỗi định tính cần tách bạch lỗi chạm trần token (`max_tokens=2048`, chiếm `7.6%–9.6%`) với lỗi lập luận thực thụ (bỏ sót thực thể hoặc diễn giải bất đẳng thức biên trong tiếng Việt như `mgsm_0115`).

---

## 5. Kế hoạch Tuần 4

* Đồng bộ số liệu Bảng `tab:math_eval_quant` và `math_eval_summary.csv` với TV2 (`analysis/system_plots/plot_pareto.py`) và TV5 (khi hoàn tất 600 mẫu `W4A16`/`W8A8` Gemini Judge & ROUGE-vi) để khóa 100% Đường biên Pareto.
* Dịch và đồng bộ hai phần đóng góp của TV4 (`03_methodology.tex` mục Datasets/Prompting/Metrics và `04_experiments.tex` Phần 3A & 3B Toán) sang `paper/acl_vi/sections/` khớp thuật ngữ Việt–Anh toàn nhóm.
* Phối hợp kiểm tra toàn bộ bài báo ACL (tối đa 10 trang, biên dịch sạch `pdflatex`), hoàn thiện 3–4 slide thuyết trình phần TV4 trong `paper/slides/` và tổng duyệt demo cuối kỳ.
