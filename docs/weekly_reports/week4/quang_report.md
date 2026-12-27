# Báo cáo Tuần 4 — Quang (TV3)

- **Nhánh:** `quang` (đã đồng bộ `origin/main` ở commit `6b00917`)
- **Thời gian:** Tuần 4 (21/12/2026 – 27/12/2026)

---

## 1. Công việc đã hoàn thành

- **Hoàn thiện Tab 2 `demo_app/` & kiểm thử với bộ hình/CSV Turn 2 (`demo_app/client.py`, `tests/test_tv3_demo.py`):**
  - Bổ sung đủ **14 caption tiếng Việt chính xác** khớp từng tên file xuất từ các script của Sơn (`step1_*`, `step2_*` Trục 1–4 & `mgsm_en_vs_vi`, `nsys_step_breakdown`, `nsys_hw_bottleneck`, `step3_pareto_frontier`).
  - Nạp thêm 2 bảng profiling thật (`profiling/step_breakdown.csv`, `profiling/hw_bottleneck.csv`) vào nhóm hiệu năng của Tab 2; giữ nguyên bản fix đếm token thật từ `usage` / `mean_itl_ms` của Thành (`6b00917`).
- **Hoàn thiện trọn bộ Slides 13–16 của TV3 (`paper/slides/tv3_slides_13_16.md`, `paper/slides/tv3_slides_13_16.tex`):**
  - Đồng bộ giao diện Marp Markdown (có Speaker Notes từng slide cho buổi tổng duyệt 30/12) và XeLaTeX Beamer cùng bảng màu `#1B365D / #00796B / #D55E00` với các thành viên còn lại.
  - Đưa số liệu đo thật từ Turn 2 (`step2_axis2_quant_table.md`, `math_eval_summary.csv`, `quant_verification_report.md`) và nhúng trực tiếp biểu đồ `step2_quant_headroom.{png,pdf}`.
- **Chuẩn bị sẵn hạ tầng Video Demo & Biên dịch ACL (`demo_app/video_script.md`, `demo_app/video_subtitles.srt`, `paper/acl_en/`, `paper/acl_vi/`, `README.md`):**
  - Tạo sẵn file phụ đề chuẩn `demo_app/video_subtitles.srt` (15 đoạn, khớp mốc `0:00 – 2:45`) và cập nhật `video_script.md` cho buổi quay thô live A100 cùng Thành.
  - Tải và bổ sung sẵn `acl.sty` và `acl_natbib.bst` chính thức từ `acl-org/acl-style-files` vào cả `paper/acl_en/` và `paper/acl_vi/`, chuyển `\usepackage[preprint]{acl}` để hiển thị đầy đủ tên 5 thành viên và số trang, bỏ trùng lặp `\usepackage{hyperref}`.
  - Cập nhật `README.md` khớp toàn bộ cấu trúc repo sau Turn 2 (`profiling/*.csv`, 4 script vẽ biểu đồ, `paper/slides/`, `acl.sty`, `video_subtitles.srt`).

---

## 2. Bằng chứng kiểm chứng kỹ thuật

### 2.1. Chạy `pytest tests/test_tv3_demo.py` (5/5 passed)
```text
tests/test_tv3_demo.py::test_build_payload_disables_thinking_by_default PASSED          [ 20%]
tests/test_tv3_demo.py::test_load_frozen_samples_and_prompts PASSED                     [ 40%]
tests/test_tv3_demo.py::test_dashboard_reads_real_step1_csvs_and_ignores_dry_run PASSED [ 60%]
tests/test_tv3_demo.py::test_real_figures_and_all_14_plot_labels PASSED                 [ 80%]
tests/test_tv3_demo.py::test_mock_server_streaming_and_no_think_block PASSED            [100%]
5 passed in 4.71s
```
- Xác nhận toàn bộ 8 hình `.png` thật đang có trên `main`, 6 nhãn hình sắp merge từ nhánh `son`, và 11 bảng CSV (gồm cả `profiling/*.csv`) đều đọc sạch không lỗi; `import demo_app.app` trong `.venv` đạt `APP_IMPORT_OK`.

### 2.2. Kiểm tra Lint, Encoding & Bộ file LaTeX/Slides
- `ruff check --no-cache` trên toàn bộ mã Python của TV3: **All checks passed!**
- Đã có đủ `acl.sty` (`11,615 bytes`) và `acl_natbib.bst` (`45,442 bytes`) trong cả `paper/acl_en/` và `paper/acl_vi/`.
- `paper/slides/tv3_slides_13_16.tex`: cân bằng ngoặc `{}`, ảnh `../../results/figures/step2_quant_headroom.pdf` tồn tại hợp lệ (`MISSING_IMGS: []`).
- Toàn bộ file tạo mới/chỉnh sửa tuân thủ **UTF-8**, xuống dòng **LF (`\n`, 0 CRLF)** và **Unicode NFC**.

---

## 3. Vấn đề gặp phải & Cách xử lý

- **Tùy chọn `[review]` của `acl.sty` tự động ẩn danh tác giả & trùng `\usepackage{hyperref}`:** Khi kiểm tra trực tiếp `acl.sty` tải về từ `acl-org/acl-style-files`, phát hiện `[review]` ẩn tên nhóm thành *Anonymous ACL submission* và `acl.sty` đã tự nạp `hyperref` sẵn. Đã chuyển sang `[preprint]` (hiện đủ tên 5 thành viên + số trang) và gỡ `\usepackage{hyperref}` thừa trong cả `paper/acl_en/main.tex` và `paper/acl_vi/main.tex`.
- **Chưa merge nhánh `son` & `hoang` vào `main` và đang chờ video quay thô từ Thành:** Đã hoàn tất trước toàn bộ phần độc lập (Slides 13–16, phụ đề `.srt`, `acl.sty`/`acl_natbib.bst`, `README.md`, caption đủ 14 hình) để khi `son`/`hoang` merge và Thành gửi video thô ngày 27–28/12 là ráp hoàn thiện ngay.

---

## 4. Tài liệu / Kết quả đã đọc & Điểm rút ra áp dụng

- Đối chiếu số liệu thật Turn 2 từ `analysis/system_plots/step2_axis2_quant_table.md`, `results/eval/math_eval_summary.csv`, `profiling/*.csv` và quy chuẩn slide của nhóm trong `paper/slides/tv4_slides_1_4.{md,tex}`.
- **Điểm áp dụng trực tiếp:**
  1. Đưa đúng bộ số liệu tương tác Quant × SpecDecode (`W4A16+DSpark` đỉnh `371,5 tok/s` ở `B=1` nhưng gãy `0,94×` ở `B=32`; `W8A8+DSpark` đạt `3.453,6 tok/s` ở `B=32` và giữ `Pass@1 = 88,0%`) vào Slide 14.
  2. Giữ đúng phong cách Marp + Beamer của nhóm để ghép trọn bộ 20 slide không lệch bố cục.

---

## 5. Kế hoạch nước rút (28/12 – 03/01)

- Nhận file quay màn hình thô live A100 từ Thành → lồng giọng đọc TTS + phụ đề `video_subtitles.srt` thành **Video Demo 2–3 phút** hoàn chỉnh (xong tối 28/12).
- Kéo `main` sau khi `son`, `hoang` (và `step3_pareto_frontier.png`) merge → kiểm tra đủ 14/14 hình trên Tab 2, ghép & biên dịch PDF hoàn chỉnh **`paper/acl_en/` & `paper/acl_vi/` (≤ 10 trang)** trên Overleaf.
- Tổng duyệt 20 slides ngày 30/12, chỉnh sửa lần cuối theo góp ý và chốt nộp bài ngày 03/01/2027.
