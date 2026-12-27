# Báo cáo tiến độ công việc — TV2 (Sơn) — Tuần 4 (27/12/2026)

* **Nhánh:** `son` (đã đồng bộ `origin/main` `e1273b4`, hoàn thành 100% đầu ra Tuần 4)
* **Báo cáo chi tiết Tuần 4:** `docs/weekly_reports/week4/son_report.md`

---

## 1. Hạng mục đã hoàn thành (100% trước mốc 28/12)

* **Biểu đồ Bước 2 — Trục 3 (`CUDA Graph vs. Eager`) & Trục 4 (`Context Length 1K–16K`):**
  * `results/figures/step2_cudagraph_vs_eager.{pdf,png}`
  * `results/figures/step2_context_length_1k_16k.{pdf,png}`
* **Biểu đồ & bảng Profiling `nsys` (8 điểm đo trên A100):**
  * `results/figures/nsys_step_breakdown.{pdf,png}`
  * `results/figures/nsys_hw_bottleneck.{pdf,png}`
  * `analysis/system_plots/nsys_summary_table.{csv,md,tex}`
* **Đối chứng cặp `MGSM-EN-64` vs. `MGSM-VI-64` (khớp 64 `sample_id` `in_sweep64`):**
  * `analysis/system_plots/plot_en_vi_control.py`
  * `results/figures/step2_mgsm_en_vs_vi.{pdf,png}`
  * `analysis/system_plots/step2_mgsm_en_vs_vi_table.{csv,md,tex}`
* **Đường biên Pareto thật (`analysis/system_plots/plot_pareto.py`):**
  * Sử dụng Pass@1 đo thật `87,2%` của `bf16__dspark` (`results/eval/math_eval_summary.csv`), 4-config ROUGE-vi và 900/900 Gemini Judge (`results/eval/sum_judge_summary.csv`).
  * `results/figures/step3_pareto_frontier.{pdf,png}` (tổng đủ 14/14 hình thật trong `results/figures/`)
  * `analysis/system_plots/step3_pareto_table.{csv,md,tex}`
* **Bài báo ACL (`EN` & `VI`):**
  * Điền mục *Serving Benchmark Harness and Profiling* (`03_methodology.tex`), kết quả Bước 1, Bước 2, `nsys` và nhúng đủ hình kể cả `step3_pareto_frontier.pdf` (`04_experiments.tex`) cho cả `paper/acl_en/` và `paper/acl_vi/`.
* **Slides 5–8:**
  * `paper/slides/tv2_slides_5_8.md` (Marp + speaker notes)
  * `paper/slides/tv2_slides_5_8.tex` (XeLaTeX Beamer 16:9)

---

## 2. Kết quả kiểm chứng kỹ thuật

* **Pytest (`tests/test_step1_plots.py`, `tests/test_step2_nsys_pareto_plots.py`, `test_real_figures_and_all_14_plot_labels`):** 9/9 PASSED (xác minh đủ 14/14 hình thật khớp nhãn Tab 2 Demo App, 8 điểm `nsys`, `MGSM-EN-64 vs. VI-64`, và Pareto dùng đúng `87,2%` Pass@1 đo thật).
* **Ruff lint:** `All checks passed!`
* **LaTeX & định dạng:** 0 lỗi cân bằng ngoặc `{}`, 0 đường dẫn `\includegraphics` thiếu, 100% UTF-8 / LF / Unicode NFC.

---

## 3. Hạng mục còn lại theo timeline

| Mốc | Công việc | Trạng thái | Ghi chú |
| :--- | :--- | :---: | :--- |
| **30/12 – 02/01** | Tổng duyệt thuyết trình (30/12), phối hợp kiểm tra tổng số trang PDF ACL ($\le 10$ trang) & nộp bài (03/01) | Sắp tới | Phối hợp TV3 sau khi merge `son -> main`. |
