# Báo cáo Tuần 2 — Tín (TV4)

* **Nhánh làm việc:** `ttins`
* **Thời gian:** Tuần 2 (07/12/2026 – 13/12/2026; hoàn tất chấm số liệu Lượt 1 khi TV1 merge dữ liệu GPU)
* **Vai trò:** Chấm Pilot Thinking, Kiểm chứng Lossless Bước 1 (Phần 3A), Chấm Toán BF16 (Phần 3B) & Soạn Experimental Setup (ACL)

---

## 1. Công việc đã hoàn thành

1. **Đồng bộ `origin/main` trọn bộ dữ liệu GPU Lượt 1 từ TV1 (commit `56a7b4d` merge `823df9c`):**
   * Nhận đầy đủ 40 file `results/raw/*.jsonl.gz` (Pilot 50 câu + Bước 1 Full/Sweep64 trên 1x A100-40GB), `results/run_manifest.csv` và `results/system_summary.csv`.
   * Kiểm tra `git config user.email` (`nonametg1702@gmail.com`) và giữ toàn bộ công việc trên nhánh `ttins`.
2. **Xây dựng & nâng cấp pipeline đánh giá + audit Tuần 2 (commits `eab351f`, `f5104af`):**
   * **`eval_nlp/run_week2_eval.py`:** Script chạy một lệnh (`python -m eval_nlp.run_week2_eval --phase all`) tự động chấm đủ 3 pha (`pilot`, `step1_exact`, `step1_math`), xuất các bảng CSV/JSONL chuẩn `docs/SCHEMA_CONTRACT.md` kèm các báo cáo kiểm tra định tính (`pilot_thinking_report.md`, `exact_match_divergence_audit.md`, `math_error_audit.md`).
   * **`eval_nlp/math_eval/math_eval.py`:** Bổ sung `extract_final_answer_with_method()` phục vụ rà soát lỗi thủ công và xử lý biểu thức `=` trên dòng đáp án (`Đáp án cuối cùng: 5 + 3 = 8` → `8`) trong `_first_valid_number()`.
   * **`eval_nlp/exact_match/exact_match.py`:** Bổ sung `evaluate_exact_match_pair_detailed()` (kèm `--divergent-out`, `spec_is_truncated`/`ref_is_truncated`, `answer_changed`) và đối chiếu liên Drafter.
   * **Mở rộng bộ test (`tests/test_math_eval.py`, `tests/test_exact_match.py`, `tests/test_week2_eval.py`).**
3. **Chạy chấm thực tế trọn bộ Lượt 1 trên dữ liệu A100 thật (`results/eval/`, commit `f5104af`):**
   * **Pilot Thinking (50 câu `pilot_vigsm8k_50` × 5 cấu hình × 2 chế độ = 500 mẫu):** Xuất `results/eval/pilot_thinking_summary.csv`, `pilot_thinking_per_sample.jsonl` và `pilot_thinking_report.md`, chốt **`enable_thinking: true`** (`math_thinking.yaml`, `max_tokens=2048`) cho tác vụ Giải toán.
   * **Phần 3A — Kiểm chứng Lossless Bước 1 (8 cặp = 4 Drafter BF16 × 2 tác vụ, 550 mẫu/Drafter):** Xuất `results/eval/exact_match_summary.csv` (100% dùng trực tiếp `vllm_api` token IDs) và `results/eval/exact_match_divergence_audit.md` (gồm cả bảng đối chiếu liên Drafter và phân tích nguyên nhân lệch dấu phẩy động).
   * **Phần 3B — Chấm Toán Bước 1 (250 mẫu `global_mgsm_vi_250` × 5 cấu hình BF16 = 1.250 mẫu):** Xuất `results/eval/math_eval_summary.csv`, `results/eval/math_eval_per_sample.jsonl` và `results/eval/math_error_audit.md` kèm rà soát thủ công toàn bộ 8 mẫu sai không bị cắt cụt (và 4 mẫu cắt cụt tiêu biểu) của `bf16__base`.
4. **Hoàn thiện bản nháp tiếng Anh mục Methodology ACL (`paper/acl_en/sections/03_methodology.tex`, commits `ab9c54b`, `bbb3fcc`):**
   * Điền hoàn chỉnh `\subsection{Vietnamese Datasets and Prompting Protocol}` (bảng `\label{tab:datasets}`, giao thức lọc trùng, prompting, số liệu & quyết định Pilot Thinking thật) và phần TV4 trong `\subsection{Evaluation Metrics}` (Phần 3A & Phần 3B), giữ nguyên comment TODO của TV1/TV2/TV3/TV5.

---

## 2. Bằng chứng kiểm chứng kỹ thuật

### 2.1. Kết quả Pilot Thinking thực tế (`results/eval/pilot_thinking_summary.csv` & `pilot_thinking_report.md`)

| Cấu hình | Mode | N | Pass@1 (%) | Trunc (%) | CJK (%) | Rep Loop (%) | Mean Tok | Mean $\tau$ | Mean $\alpha$ | $\Delta$ Pass@1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base` | `think` / `nothink` | 50 | **96.00** / 86.00 | 4.00 / 0.00 | 0.00 / 0.00 | 2.00 / 0.00 | 695.0 / 289.7 | — | — | **+10.00 pp** (5/0) |
| `small06b` | `think` / `nothink` | 50 | **92.00** / 86.00 | 4.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 691.2 / 288.5 | 4.21 / 4.49 | 0.642 / 0.698 | **+6.00 pp** (3/0) |
| `eagle3` | `think` / `nothink` | 50 | **92.00** / 86.00 | 4.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 691.2 / 288.5 | **3.18** / 3.09 | 0.437 / 0.418 | **+6.00 pp** (3/0) |
| `dflash` | `think` / `nothink` | 50 | **92.00** / 86.00 | 4.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 691.2 / 288.5 | **3.42** / 3.24 | 0.345 / 0.320 | **+6.00 pp** (3/0) |
| `dspark` | `think` / `nothink` | 50 | **92.00** / 86.00 | 4.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 691.2 / 288.5 | **3.88** / 3.51 | 0.412 / 0.359 | **+6.00 pp** (3/0) |

* **Kết luận chốt `enable_thinking: true`:** Bật thinking tăng Pass@1 thêm `+6.0` đến `+10.0` điểm % (0 trường hợp đảo ngược từ đúng sang sai), `0.00%` CJK leakage, cắt cụt chỉ `4.00%`, đồng thời **tăng $\tau$ cho cả 3 Drafter hiện đại** (`EAGLE-3`, `DFlash`, `DSpark`).

### 2.2. Kết quả Phần 3A — Lossless Exact Match (`results/eval/exact_match_summary.csv` & `exact_match_divergence_audit.md`)

| Task | Drafter vs. `bf16__base` | N | Source | Seq EM (%) | Token Match (%) | Mean 1st Div Pos | Median 1st Div Pos | Lệch | Đổi đáp án (Non-Trunc / Trunc) |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `sum` | `small06b` / `eagle3` / `dflash` / `dspark` | 300 | `vllm_api` | **48.67** | **77.22** | 84.99 | 86.00 | 154 | N/A |
| `math` | `small06b` / `eagle3` / `dflash` / `dspark` | 250 | `vllm_api` | **14.00** | **31.12** | 189.04 | 148.00 | 215 | **13 (0 / 13)** |

* **Đối chiếu liên Drafter (`eagle3`, `dflash`, `dspark` vs. `small06b`):** Khớp tuyệt đối **100.00% Seq EM** ở cả `sum` (`300/300`) và `math` (`250/250`).
* **Kiểm tra định tính mẫu lệch:** `0` mẫu lệch tại vị trí `0` (`sum` nhỏ nhất tại pos `2`; `math` nhỏ nhất tại pos `6`), chứng tỏ prefill giống nhau 100%; sai khác chỉ phát sinh từ token thứ 2+ do bất định dấu phẩy động BF16 giữa single-token decode (`M=1` của `base`) và multi-token verify (`M=K+1` của các Drafter). Trên `math`, ở toàn bộ `221/250` mẫu cả hai phía đều hoàn tất (`finish_reason == "stop"`), **0 mẫu bị đổi đáp án cuối** (`13/13` ca đổi đáp án đều có ít nhất 1 phía chạm trần `max_tokens=2048`).

### 2.3. Kết quả Phần 3B — Giải toán Bước 1 (`results/eval/math_eval_summary.csv` & `math_error_audit.md`)

| Cấu hình (`bf16`) | N | Pass@1 (%) | CJK (%) | Rep Loop (%) | Truncation (%) | Mean Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `base` (`k0`) | 250 | **88.80** (222/250) | 0.00 | 0.40 | 8.00 (20 mẫu) | 789.5 |
| `small06b` / `eagle3` / `dflash` / `dspark` | 250 | **87.20** (218/250) | 0.00 | 0.40 | 9.60 (24 mẫu) | 790.9 |

* **Rà soát thủ công `math_error_audit.md`:** Toàn bộ `8/8` mẫu sai không cắt cụt của `bf16__base` (`mgsm_0004`, `mgsm_0006`, `mgsm_0032`, `mgsm_0101`, `mgsm_0155`, `mgsm_0233`, `mgsm_0235`, `mgsm_0236`) đều trích xuất đúng qua `primary_prefix` (`Đáp án cuối cùng: ...`, 0 lỗi parser — sai do mô hình tự suy luận nhầm đề/phép tính hoặc làm tròn); `20/28` lỗi còn lại trên `base` (và `23/32` trên các Drafter) đều do chạm ngưỡng `max_tokens=2048` khi đang suy luận trong/ngay sau `<think>`.

### 2.4. Kiểm thử tự động, Lint, Encoding & LaTeX

* `.\.venv\Scripts\pytest.exe -v tests/test_pr1_data_prompts.py tests/test_math_eval.py tests/test_exact_match.py tests/test_week2_eval.py`: **82 passed**.
* `.\.venv\Scripts\ruff.exe check data/scripts eval_nlp/math_eval eval_nlp/exact_match eval_nlp/run_week2_eval.py tests/test_pr1_data_prompts.py tests/test_math_eval.py tests/test_exact_match.py tests/test_week2_eval.py`: **All checks passed!**.
* `.\.venv\Scripts\python.exe data/scripts/validate_frozen.py`: **ALL VALIDATION CHECKS PASSED.**
* Kiểm tra encoding (10 file code/doc/LaTeX + 8 file `results/eval/`): **UTF-8 không BOM, 0 CRLF (100% LF), 100% Unicode NFC**; `03_methodology.tex` 100% ASCII an toàn `pdflatex`, cân bằng ngoặc `{`/`}` và khớp 8/8 key với `custom.bib`.

---

## 3. Vấn đề gặp phải & Cách xử lý

1. **Giải mã nguyên nhân `seq_exact_match_pct` khác 100% giữa SpecDecode và `bf16__base` dù dùng chung $T=0$:**
   * *Phân tích:* Cả 4 Drafter có `prompt_tokens` khớp 100% `base`, `0` mẫu lệch ở token `0`, và **4/4 Drafter trùng khít nhau 100.00% từng token** (`small06b == eagle3 == dflash == dspark`). Khác biệt duy nhất giữa 4 Drafter và `base` là chiều kích thước ma trận batch xác minh ($M = K+1$ vs. $M = 1$ ở `base`), khiến phép cộng dấu phẩy động BF16 trong GEMM vs. GEMV làm lật top-1 tại những bước có hai token xác suất gần bằng nhau (chủ yếu đổi diễn đạt tự nhiên như dấu phẩy/chấm hoặc từ đồng nghĩa sau vị trí 85–189), còn các mẫu kết thúc chuẩn xác đều bảo toàn 100% đáp án số cuối.
   * *Xử lý:* Bổ sung mục đối chiếu liên Drafter và cột phân rã `(Non-Trunc / Trunc)` ngay trong `exact_match_divergence_audit.md` để minh bạch bằng chứng khoa học cho Phần 3A.
2. **Tỷ lệ cắt cụt `max_tokens=2048` ở chế độ Thinking (`8.0%` trên `base`, `9.6%` trên Drafter):**
   * *Xử lý:* Ghi nhận rõ trong `math_error_audit.md` (sắp xếp mẫu sai không cắt cụt lên đầu để kiểm tra bộ trích xuất trước, tách riêng nhóm lỗi cắt cụt) làm luận điểm quan trọng cho phần thảo luận đánh đổi Thinking budget ở Tuần 3–4.
3. **Dòng đáp án chứa phép tính (`=`) và an toàn font `pdflatex`:**
   * *Xử lý:* Ưu tiên vế sau dấu `=` cuối cùng trong `_first_valid_number()`, và giữ thuần ASCII cho nội dung tiếng Anh trong `paper/acl_en/sections/03_methodology.tex`.

---

## 4. Tài liệu / Paper đã đọc & Điểm rút ra áp dụng

* **Biên bản Go/No-Go Lượt 0 (`docs/go_nogo_week1.md`) & Báo cáo Pilot Lượt 1 (`results/run_manifest.csv`):**
  * Kết quả Pilot 50 câu xác nhận nhận định ban đầu rằng thinking mode kéo dài câu trả lời (~2.4× token) nhưng cải thiện mạnh độ chính xác (`+6` đến `+10` pp) và giúp các Drafter tận dụng hidden states / block diffusion (`EAGLE-3`, `DFlash`, `DSpark`) đạt $\tau$ cao hơn hẳn so với non-thinking CoT.
* **Bất định dấu phẩy động GPU trong xác minh song song (Leviathan et al., ICML 2023; Kwon et al., SOSP 2023):**
  * Khẳng định cách thiết kế Phần 3A đo cả `seq_exact_match_pct`, `token_match_pct`, `first_div_pos` và kiểm tra ngữ nghĩa (`answer_changed`) là cần thiết vì kiểm chứng trên phần cứng BF16 thực tế không chỉ dừng ở con số exact-match chuỗi đơn thuần.

---

## 5. Kế hoạch Tuần 3

* Tiếp nhận kết quả **Bước 2/3** (`W4A16` và `W8A8` + 2 Drafter tốt nhất được chốt sau Tuần 2) từ Lượt 2 trên GPU A100:
  1. Chạy Phần 3A đối chiếu Quantization (`--sweep64-only`, 64 mẫu/tác vụ) so khớp `w4a16/w8a8 + Best Drafter` với `w4a16/w8a8 Target-only`.
  2. Chạy Phần 3B `math_eval` trên trọn bộ 250 mẫu `global_mgsm_vi_250.jsonl` cho `W4A16` và `W8A8`, bổ sung số liệu chất lượng Giải toán cho Đường biên Pareto.
  3. Thực hiện phân tích lỗi định tính so sánh sự suy giảm/bảo toàn suy luận giữa `BF16`, `W4A16` và `W8A8`.
* Hoàn thiện bản nháp kết quả Phần 3A và Phần 3B Giải toán trong `paper/acl_en/sections/04_experiments.tex`.
