# Báo cáo Tuần 4 — Hoàng (TV5)

* **Nhánh làm việc:** `hoang` (đã đồng bộ `origin/main` ở commit `c162f66`)
* **Thời gian:** Tuần 4 (21/12/2026 – 27/12/2026; hoàn tất 100% phần số liệu ngày 26/12/2026)
* **Vai trò:** Summarization Eval Bước 3B (`ROUGE-vi`, `Gemini Judge` 900/900), Đối chiếu `MGSM-EN-64` vs. `VI-64`, Slides 17–20 & Báo cáo ACL

---

## 1. Công việc đã hoàn thành

1. **Hoàn tất 100% `ROUGE-vi` cho đủ 4 cấu hình Pareto (`results/eval/sum_rouge_summary.csv`):**
   * `bf16__base__k0`: `R1 = 21.2887`, `R2 = 8.8601`, `RL = 13.8510`, `trunc = 0.0%`, `mean_tok = 160.65`.
   * `bf16__dspark__k7`: `R1 = 21.2521`, `R2 = 8.8002`, `RL = 13.8565`, `trunc = 0.0%`, `mean_tok = 159.44`.
   * `w4a16__dspark__k7`: `R1 = 21.0398`, `R2 = 8.6441`, `RL = 13.7638`, `trunc = 0.0%`, `mean_tok = 158.14`.
   * `w8a8__dspark__k7`: `R1 = 21.5548`, `R2 = 9.0657`, `RL = 14.0970`, `trunc = 0.0%`, `mean_tok = 153.40`.
2. **Hoàn tất 900/900 mẫu `Gemini Judge` (`gemini-3.5-flash-lite`) sớm trước hạn (`results/eval/gemini_judge_raw.jsonl`, `sum_judge_summary.csv`):**
   * `bf16__base__k0` (`300/300`): `faithfulness = 4.8267`, `coverage = 4.9467`, `naturalness = 4.9900`, **`overall = 4.9211`**.
   * `w4a16__dspark__k7` (`300/300`, `w4a16_dspark_judge_log.json`): `faithfulness = 4.8033`, `coverage = 4.9267`, `naturalness = 4.9800`, **`overall = 4.9033`** (`-0.0178` ở tốc độ `2.36×`).
   * `w8a8__dspark__k7` (`300/300`, `w8a8_dspark_judge_log.json`): `faithfulness = 4.8300`, `coverage = 4.9433`, `naturalness = 4.9900`, **`overall = 4.9211`** (giữ nguyên 100% chất lượng ở tốc độ `1.89×`).
3. **Hoàn tất phân tích đối chiếu `MGSM-EN-64` vs. `MGSM-VI-64` (`eval_nlp/vn_analysis/en_vi_comparison.py`):**
   * Xuất `results/eval/en_vi_mgsm64_fertility.csv` (tiếng Việt tốn `4,419` vs. `3,295` token đề `+34.1%`, đa subword lời văn `17.24%` vs. `3.90%`) và `results/eval/en_vi_mgsm64_tau_comparison.csv` (phân mảnh lời giải CoT `18.06%` vs. `5.26%`, $\Delta\tau$ `EAGLE-3 = +0.3918`, `DSpark = +0.4125`, `Small06B = +0.0469`).
4. **Hoàn thiện bài báo ACL (EN + VI) & Slides 17–20 (`paper/slides/tv5_slides_17_20.{md,tex}`):**
   * Gộp sạch `04_experiments.tex` (EN + VI) với phần của Tín, điền đầy đủ bảng `tab:sum_quality_pareto` + phân tích `en_vi_mgsm64`, viết hoàn chỉnh bản nháp `06_conclusion.tex` (EN + VI), và đóng gói Slides 17–20 theo chuẩn Marp + Beamer kèm lời thoại.

---

## 2. Bằng chứng kiểm chứng kỹ thuật

* **`results/eval/gemini_judge_raw.jsonl`:** `900` dòng hợp lệ (`900` unique `judge_uid`), đủ `300` mẫu cho mỗi cấu hình (`bf16__base`, `w4a16__dspark__k7`, `w8a8__dspark__k7`).
* **`ruff check eval_nlp/ tests/test_tv5_eval_vn.py`:** `All checks passed!`
* **`pytest -v tests/test_tv5_eval_vn.py`:** **7/7 passed** (gồm cả `test_en_vi_mgsm64_comparison_schema`).
* **Audit LaTeX & Định dạng:** Toàn bộ file mới/sửa đều chuẩn **UTF-8**, **LF (`\n`)**, **Unicode NFC**; 100% citation khớp `custom.bib`, ngoặc `{}` cân bằng, body `acl_en/sections/` thuần ASCII an toàn `pdflatex`.

---

## 3. Bước phối hợp cuối cùng với nhóm (27/12 – 02/01)

* **Sơn (TV2):** Merge `hoang` vào `main` xong chạy ngay `analysis/system_plots/plot_pareto.py` (đã đủ `sum_rouge_summary.csv`, `sum_judge_summary.csv`, `math_eval_summary.csv`).
* **Quang (TV3):** Ghép `results/figures/step3_pareto_frontier.{pdf,png}` vào Slide 20 / Mục 4.3, rà soát tổng thể 10 trang PDF ACL EN + VI và 20 slides trước tổng duyệt 30/12.
