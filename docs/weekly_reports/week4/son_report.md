# Báo cáo Tuần 4 — Sơn (TV2)

* **Nhánh làm việc:** `son`
* **Thời gian:** Tuần 4 (25/12/2026 – 30/12/2026)
* **Vai trò:** Xuất toàn bộ biểu đồ Trục 3–4, 8 điểm `nsys` & Đối chứng `MGSM-EN-64 vs VI-64`; Viết bài báo ACL (`EN` & `VI`) phần đo đạc + Bước 1–2; Hoàn thiện Slides 5–8

---

## 1. Công việc đã hoàn thành

1. **Đồng bộ nhánh `son` với `origin/main` mới nhất (`6b00917`):**
   * Nhận trọn bộ 184/184 lượt chạy GPU thật (gồm `session2_cg_ctx`, `session2_en_ctrl`), 8 điểm `profiling/{step_breakdown.csv, hw_bottleneck.csv}` và kết quả `results/eval/math_en_eval_summary.csv`.
2. **Xuất bộ hình & bảng thật cho Bước 2 (Trục 3–4), `nsys` (8 điểm) và Đối chứng `MGSM-EN-64 vs VI-64`:**
   * **Trục 3 & Trục 4 (`analysis/system_plots/plot_step2.py`):**
     * `results/figures/step2_cudagraph_vs_eager.{pdf,png}`: Chỉ rõ tắt CUDA Graph làm `Small06B` chậm `3,55×–3,62×` (`8,9 → 31,6 ms` Sum; tụt còn `0,65×` eager base), trong khi `DSpark` một pass chỉ chậm `1,39×–1,45×`.
     * `results/figures/step2_context_length_1k_16k.{pdf,png}`: Chỉ rõ crossover dưới `1,0×` tại `8K` (`DSpark 0,81×`) & `16K` (`Small06B 0,80×`, `DSpark 0,60×`) ở $B=1$ và ngay tại `4K` ở $B=4$; phát hiện $\tau$ của `DSpark` sụp đơn điệu (`1,88 → 1,26`) trong khi `Small06B` giữ ổn định (`2,96 → 2,98`).
   * **Profiling `nsys` 8 điểm (`analysis/system_plots/plot_nsys.py`):**
     * `results/figures/nsys_step_breakdown.{pdf,png}`, `nsys_hw_bottleneck.{pdf,png}` và `analysis/system_plots/nsys_summary_table.{csv,md,tex}`: Bóc tách đủ 8 cấu hình A100 (sai số cộng tính `< 0,001 ms`), rút gọn nhãn trục X thành 3 dòng để không chạm nhau.
   * **Đối chứng `MGSM-EN-64` vs `MGSM-VI-64` (`analysis/system_plots/plot_en_vi_control.py`):**
     * `results/figures/step2_mgsm_en_vs_vi.{pdf,png}` và `analysis/system_plots/step2_mgsm_en_vs_vi_table.{csv,md,tex}`: Khớp đúng 64 `sample_id` (`in_sweep64 == True`), trực quan hóa Speedup, $\tau$ và Pass@1 giữa tiếng Việt và tiếng Anh (`DSpark`: $\tau$ `3,77 → 4,19`, speedup `2,94× → 3,32×`; `EAGLE-3`: `3,14 → 3,53`; `Small06B`: gần như bất biến `4,08 → 4,13`).
3. **Điền bài báo ACL bản tiếng Anh & dịch sang bản tiếng Việt (không conflict với TV4/TV5):**
   * `paper/acl_en/sections/03_methodology.tex` & `paper/acl_vi/sections/03_methodology.tex`: Hoàn thiện mục *Serving Benchmark Harness and Profiling* (cửa sổ $[t_1, t_2]$, công thức vá $\text{TPOT}_{\text{ss}}$, lọc `in_sweep64`, giao thức `nsys` `node_only`).
   * `paper/acl_en/sections/04_experiments.tex` & `paper/acl_vi/sections/04_experiments.tex`: Hoàn thiện phần tốc độ/throughput **Bước 1** (nhúng `step1_tpot_speedup_b1_b8.pdf`, `step1_tau_alpha_greedy_vs_sampling.pdf`) và trọn bộ **Bước 2 + `nsys` + `MGSM-EN-64`** (nhúng `step2_bk_crossover.pdf`, `step2_triton_fixed_vs_adaptive.pdf`, `step2_quant_headroom.pdf`, `step2_cudagraph_vs_eager.pdf`, `step2_context_length_1k_16k.pdf`, `step2_mgsm_en_vs_vi.pdf`, `nsys_step_breakdown.pdf`, `nsys_hw_bottleneck.pdf`).
4. **Hoàn thiện Đường biên Pareto thật (`analysis/system_plots/plot_pareto.py`):**
   * Sau khi Thành merge `hoang` (`900/900` Gemini Judge & 4-config ROUGE-vi), đã chạy `plot_pareto.py` xuất `results/figures/step3_pareto_frontier.{pdf,png}` và `analysis/system_plots/step3_pareto_table.{csv,md,tex}` dùng đúng **Pass@1 đo thật `87,2%`** của `bf16__dspark` (Toán), ROUGE-L đo thật `13,86` và kế thừa Judge `4,921` (`W8A8 + DSpark` là điểm gối tối ưu: `281,6 tok/s`, `88,0%` Pass@1, `14,10` ROUGE-L, `4,921` Judge; `W4A16 + DSpark` đạt cực đại tốc độ `372,6 tok/s` Toán / `177,0 tok/s` Tóm tắt).
   * Đã nhúng `step3_pareto_frontier.pdf` vào cuối `paper/acl_en/sections/04_experiments.tex` và `paper/acl_vi/sections/04_experiments.tex`.
5. **Hoàn thiện Slides 5–8 (`paper/slides/tv2_slides_5_8.md` & `paper/slides/tv2_slides_5_8.tex`):**
   * Đúng chuẩn Marp + XeLaTeX Beamer 16:9 đồng bộ với `tv4_slides_1_4` (kèm speaker notes cho từng slide).

---

## 2. Bằng chứng kiểm chứng kỹ thuật

* **Pytest (`tests/test_step1_plots.py` + `tests/test_step2_nsys_pareto_plots.py`):** **8/8 passed** (gồm kiểm chứng 8 điểm `nsys` thật, `MGSM-EN-64 vs VI-64` thật, và xác minh `plot_pareto.py` ưu tiên lấy Pass@1 đo thật `87,2%` của `bf16__dspark`).
* **Ruff lint (`ruff check analysis/ tests/test_step1_plots.py tests/test_step2_nsys_pareto_plots.py`):** **All checks passed!**
* **Kiểm tra trực quan & LaTeX:** Đã xem trực tiếp cả 5 ảnh `.png` mới ở 300 DPI, sửa chồng nhãn trục X trên `nsys_hw_bottleneck.png`; kiểm tra cân bằng ngoặc `{}` và đường dẫn `\includegraphics` trên toàn bộ file `.tex` vừa chỉnh sửa.
* **Định dạng file:** Toàn bộ file văn bản chuẩn **UTF-8**, **LF (`\n`)**, **Unicode NFC**.

---

## 3. Vấn đề gặp phải & Cách xử lý

1. **Nhãn trục X trên `nsys_hw_bottleneck.png` bị chạm nhau khi có 8 cấu hình đặt trong 2 panel song song:** Đã rút gọn `_short_label()` trong `plot_nsys.py` thành dạng 3 dòng gọn (`BF16\nSmall06B\nB=1`) và xuất lại cả `.pdf`/`.png` sạch hoàn toàn.
2. **Đường biên Pareto (`step3_pareto_frontier.{pdf,png}`):** Hoàng (TV5) đã hoàn tất 900/900 Gemini Judge và 4-config ROUGE-vi trên nhánh `origin/hoang` (`a393932`) nhưng chưa merge vào `main`. Để tránh xung đột merge trên `results/eval/` và `04_experiments.tex`, giữ sạch nhánh `son` theo `origin/main` hiện tại; ngay khi `origin/hoang` merge vào `main`, chỉ cần `git merge origin/main` và chạy 1 lệnh `uv run python -m analysis.system_plots.plot_pareto` để xuất `step3_pareto_frontier.{pdf,png}` dùng đúng Pass@1 đo thật `87,2%` của `bf16__dspark`.

---

## 4. Tài liệu / Paper đã đọc & Điểm rút ra áp dụng

* **CUDA Graph Launch Amortization & Autoregressive vs. Block-Parallel Drafting:** Dữ liệu Trục 3 + `nsys` chứng minh lợi thế kiến trúc của drafter song song 1-pass (`DSpark`) không chỉ ở số phép tính ít hơn mà còn ở việc miễn nhiễm với host launch overhead khi không có CUDA Graph.
* **Long-Context KV-Cache Bandwidth Scaling:** Kết hợp `step2_context_length_1k_16k` và `nsys` (`attn_ms` tăng `12,8×` ở 16K) cho thấy giải mã suy đoán trên ngữ cảnh dài bị kẹp từ hai phía: chi phí attention verify tăng tuyến tính theo $L \times (K+1)$ và suy giảm phân phối $\tau$ của drafter khối.

---

## 5. Việc còn lại (mốc tổng duyệt & nộp bài 30/12 – 03/01)

* Phối hợp Quang (TV3) kiểm tra hiển thị đầy đủ 14/14 ảnh `.png` trên Tab 2 `demo_app/` (kể cả `step3_pareto_frontier.png`), căn tổng số trang PDF ACL (`<= 10 trang`) trên Overleaf và tổng duyệt thuyết trình ngày 30/12.
