# Báo cáo tiến độ công việc — TV2 (Sơn) — Tuần 4 (26/12/2026)

* **Nhánh:** `son` (đã đồng bộ `origin/main` `6b00917`, commit mới nhất: `aca989f`)
* **Báo cáo chi tiết Tuần 4:** `docs/weekly_reports/week4/son_report.md`

---

## 1. Hạng mục đã hoàn thành

* **Biểu đồ Bước 2 — Trục 3 (`CUDA Graph vs. Eager`) & Trục 4 (`Context Length 1K–16K`):**
  * Đã chạy `analysis/system_plots/plot_step2.py` xuất `.pdf` (vector, `fonttype=42`) và `.png` (300 DPI):
    * `results/figures/step2_cudagraph_vs_eager.{pdf,png}`
    * `results/figures/step2_context_length_1k_16k.{pdf,png}`
* **Biểu đồ & bảng Profiling `nsys` (8 điểm đo trên A100):**
  * Đã chạy `analysis/system_plots/plot_nsys.py` (tinh chỉnh nhãn trục X 3 dòng gọn, không chồng chữ):
    * `results/figures/nsys_step_breakdown.{pdf,png}`
    * `results/figures/nsys_hw_bottleneck.{pdf,png}`
    * `analysis/system_plots/nsys_summary_table.{csv,md,tex}`
* **Đối chứng cặp `MGSM-EN-64` vs. `MGSM-VI-64` (khớp 64 `sample_id` `in_sweep64`):**
  * Bổ sung `analysis/system_plots/plot_en_vi_control.py` và xuất:
    * `results/figures/step2_mgsm_en_vs_vi.{pdf,png}`
    * `analysis/system_plots/step2_mgsm_en_vs_vi_table.{csv,md,tex}`
* **Bài báo ACL (`EN` & `VI`, không xung đột với vùng sửa của TV4/TV5):**
  * Điền mục *Serving Benchmark Harness and Profiling*: `paper/acl_en/sections/03_methodology.tex`, `paper/acl_vi/sections/03_methodology.tex`.
  * Điền kết quả tốc độ/throughput Bước 1, toàn bộ Bước 2 và phân tích `nsys` (nhúng đủ 8 cụm hình `.pdf`): `paper/acl_en/sections/04_experiments.tex`, `paper/acl_vi/sections/04_experiments.tex`.
* **Slides 5–8:**
  * `paper/slides/tv2_slides_5_8.md` (Marp + speaker notes)
  * `paper/slides/tv2_slides_5_8.tex` (XeLaTeX Beamer 16:9 đồng bộ với `tv4_slides_1_4`)

---

## 2. Kết quả kiểm chứng kỹ thuật

* **Pytest (`tests/test_step1_plots.py`, `tests/test_step2_nsys_pareto_plots.py`):** 8/8 passed (gồm kiểm chứng 8 điểm `nsys` thật, `MGSM-EN-64 vs. VI-64` thật, và xác minh `plot_pareto.py` ưu tiên lấy Pass@1 đo thật `87,2%` của `bf16__dspark`).
* **Ruff lint:** `All checks passed!`
* **LaTeX & định dạng:** 0 lỗi cân bằng ngoặc `{}`, 0 đường dẫn `\includegraphics` thiếu, 100% UTF-8 / LF / Unicode NFC.

---

## 3. Hạng mục còn lại theo timeline

| Mốc | Công việc | Trạng thái | Ghi chú |
| :--- | :--- | :---: | :--- |
| **Tối 28/12** | Xuất Đường biên Pareto thật (`results/figures/step3_pareto_frontier.{pdf,png}` & `step3_pareto_table.{csv,md,tex}`) | Chờ merge `hoang` | Nhánh `origin/hoang` (`a393932`) đã hoàn tất 900/900 Gemini Judge & 4-config ROUGE-vi; ngay khi merge vào `main` sẽ chạy `uv run python -m analysis.system_plots.plot_pareto` và mở PR `son -> main`. |
| **30/12 – 02/01** | Tổng duyệt thuyết trình (30/12), phối hợp rà soát tổng số trang PDF ACL ($\le 10$ trang) & Tab 2 `demo_app/` | Sắp tới | Phối hợp TV3 sau khi gộp đầy đủ hình và section. |
