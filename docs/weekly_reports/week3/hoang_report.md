# Báo cáo Tuần 3 — Hoàng (TV5)

* **Nhánh làm việc:** `hoang`
* **Thời gian:** Tuần 3 (14/12/2026 – 20/12/2026; cập nhật đến 18/12/2026)
* **Vai trò:** Summarization Eval (`ROUGE-vi`, `Gemini Judge`), VN Linguistic Analysis & ACL Paper Drafting

---

## 1. Công việc đã hoàn thành

1. **Đồng bộ toàn bộ kết quả Tuần 2 của cả nhóm từ `origin/main` (commit `64f809f`):**
   * Nhận đầy đủ output GPU Lượt 1 (`results/raw/*.jsonl.gz`), kết quả Phần 3A (`results/eval/exact_match_summary.csv`, `exact_match_divergence_audit.md`) và Phần 3B Toán BF16 từ Tín, khung `custom.bib` mở rộng (`lin2004rouge`, `zheng2023judge`) từ Quang, và `analysis/system_plots/plot_step1.py` từ Sơn.
2. **Kiểm chứng bảo toàn ROUGE-vi trên bản BF16 Speculative (`bf16__dspark`) vs. `bf16__base`:**
   * Đối chiếu kết quả `exact_match_summary.csv` (nơi sai số dấu phẩy động BF16 GEMM vs. GEMV làm `seq_exact_match_pct = 48.67%` trên `sum`, trong khi 4/4 drafter trùng nhau 100.00% từng token) bằng `eval_nlp.sum_eval.rouge_vi`:
   * `bf16__base`: `ROUGE-1 = 21.2887`, `ROUGE-2 = 8.8601`, `ROUGE-L = 13.8510` (`mean_completion_tokens = 160.65`, `trunc = 0.0%`).
   * `bf16__dspark`: `ROUGE-1 = 21.2521`, `ROUGE-2 = 8.8002`, `ROUGE-L = 13.8565` (`mean_completion_tokens = 159.44`, `trunc = 0.0%`) $\to$ chênh lệch $|\Delta\text{ROUGE}| \le 0.06$, xác nhận chất lượng tóm tắt được bảo toàn hoàn toàn.
3. **Hoàn thiện & đồng bộ bài báo ACL (tiếng Anh `paper/acl_en/` & tiếng Việt `paper/acl_vi/`):**
   * **`03_methodology.tex`:** Bổ sung trích dẫn chuẩn `\citep{lin2004rouge}` và `\citep{zheng2023judge}` (đã khớp `custom.bib`), giải thích rõ lý do kết hợp ROUGE âm tiết với LLM-as-a-Judge do độ dài bản tham chiếu `XL-Sum` ngắn (31,3 âm tiết vs. tóm tắt 3–5 câu).
   * **`04_experiments.tex`:** Bổ sung 2 bảng LaTeX chuẩn `booktabs` (`tab:vn_fertility` và `tab:vn_tau_corr`) tổng hợp trọn bộ số liệu thực tế từ `vn_fertility_summary.csv` và `vn_tau_correlation.csv`.
   * **`05_discussion.tex`:** Bổ sung phân tích đối chiếu ROUGE (tác động lệch độ dài $4.1\times$) với Gemini Judge (`4.92/5`) và bằng chứng bảo toàn ROUGE dưới sai số dấu phẩy động BF16.
4. **Soạn sẵn bản nháp 4 slides thuyết trình phần TV5 (`paper/slides/hoang_slides.md`):**
   * Hoàn thành khung nội dung + lời thoại cho 4 slides của Hoàng (Tokenizer Fertility, Tương quan $\tau$, Phương pháp đánh giá kép & Bảo toàn BF16, Bảng Pareto & Phân tích lỗi định tính từ `gemini_judge_raw.jsonl`), chừa sẵn các ô `[TBD Bước 2]` cho `W4A16` / `W8A8`.
5. **Live Dry-run & Chấm xong 300/300 mẫu Gold Baseline `bf16__base` với `gemini-3.5-flash-lite` *(đã hợp nhất vào `main` tại `62fa443`)*:**
   * `results/eval/sum_judge_summary.csv`: `faithfulness = 4.8267`, `coverage = 4.9467`, `naturalness = 4.9900`, `overall = 4.9211` ($n=300$).

---

## 2. Bằng chứng kiểm chứng kỹ thuật

* **Kiểm tra LaTeX (`paper/acl_en/` & `paper/acl_vi/`):** Không còn citation thiếu trong `custom.bib`, toàn bộ `\input` tồn tại, ngoặc `{}` cân bằng, `paper/acl_en/sections/03_methodology.tex`, `04_experiments.tex`, `05_discussion.tex` an toàn biên dịch `pdflatex`.
* **Kiểm tra Lint & Pytest:** `ruff check` sạch và `pytest` pass toàn bộ test liên quan trên Python 3.12 (`.venv`).
* **Kiểm tra định dạng:** 100% file sửa/tạo mới thuần **UTF-8**, xuống dòng **LF (`\n`)**, chuẩn hóa **Unicode NFC**.

---

## 3. Điểm đang chờ (Bước tiếp theo khi có dữ liệu Bước 2)

1. **Chấm 600 mẫu còn lại của Bước 3B (`W4A16` + `W8A8` $\times$ 300 bài `xlsum`):** Chờ Thành (TV1) đẩy log Bước 2 (`results/raw/w4a16__*__sum.jsonl.gz` và `w8a8__*__sum.jsonl.gz`) lên `main`, sau đó chạy `rouge_vi.py` và chia 2 ngày chạy `gemini_judge.py` (`300` mẫu/ngày $\le 500$ RPD).
2. **Hoàn thiện Mục 4.3 (Pareto), Mục 6 (`06_conclusion.tex`) & Slide (`paper/slides/`):** Khi có đủ bảng điểm 3 cấu hình (`sum_rouge_summary.csv`, `sum_judge_summary.csv`) và biểu đồ Pareto từ Sơn (`results/figures/`).
