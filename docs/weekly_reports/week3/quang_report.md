# Báo cáo Tuần 3 — Quang (TV3)

- **Nhánh:** `quang` (đã đồng bộ `origin/main` ở commit `64f809f`)
- **Thời gian:** Tuần 3

---

## 1. Công việc đã hoàn thành

- **Nâng cấp Tab 2 `demo_app/` hiển thị dữ liệu Bước 1 thật (`demo_app/client.py`, `demo_app/app.py`, `tests/test_tv3_demo.py`):**
  - Giữ nguyên cờ `enable_thinking: False` mặc định ở Tab 1 cho cả 2 cột streaming.
  - Bổ sung dải 4 chỉ số nổi bật Bước 1 đọc tự động từ `results/system_summary.csv`, `results/eval/math_eval_summary.csv` và `results/eval/sum_judge_summary.csv` (`DSpark 2.98×` Toán B=1, `Small06B 1.49×` Tóm tắt B=1, `Pass@1 BF16 88.8%`, `Gemini Judge BF16 4.92/5.0`).
  - Phân nhóm hiển thị ảnh `.png` theo đúng từng bước (`Bước 1`, `Bước 2 & nsys`, `Bước 3 Pareto`) khớp tên file xuất từ `analysis/system_plots/plot_step1.py` (`step1_tpot_speedup_b1_b8.png`, `step1_throughput_b1_b8.png`, `step1_tau_alpha_greedy_vs_sampling.png`) để khi Sơn đẩy ảnh lên `results/figures/` là lên giao diện ngay không lỗi đường dẫn.
  - Chia 9 file CSV thật hiện có trên `main` thành 3 tab con rõ ràng (`Hiệu năng hệ thống`, `Toán & Lossless`, `Tóm tắt & Tiếng Việt`), loại trừ `results/eval/dry_run/`.
- **Soạn kịch bản chi tiết Video Demo 2–3 phút (`demo_app/video_script.md`):**
  - Chốt mốc thời gian `0:00 – 2:45`, cấu hình 2 server vLLM (port `8001` Baseline BF16 vs. port `8002` cấu hình tối ưu `DSpark`), 2 mẫu prompt cố định lấy từ tập đóng băng (`xlsum_0004` và `mgsm_0006`), điểm nhấn số liệu cần chỉ trên màn hình và hướng dẫn ghép giọng đọc/phụ đề cho Tuần 4.
- **Đồng bộ Khung LaTeX ACL & Dịch Related Work sang tiếng Việt (`paper/acl_vi/sections/02_related_work.tex`, `paper/acl_en/custom.bib`):**
  - Dịch hoàn chỉnh bản nháp `paper/acl_vi/sections/02_related_work.tex` khớp 1–1 với bản tiếng Anh (gồm cả bảng phân loại 4 thế hệ Drafter và đầy đủ 13 key trích dẫn).
  - Rà soát toàn bộ các section mới Tín và Hoàng đã merge (`03_methodology.tex`, `04_experiments.tex`, `05_discussion.tex`), sửa lỗi định dạng tác giả BibTeX `Cheng, et al.` → `Cheng and others` trong `paper/acl_en/custom.bib` để `acl_natbib.bst` hiển thị đúng chuẩn.
  - Sửa lỗi gõ nhầm ký tự thừa đầu dòng 1 của `README.md`.

---

## 2. Bằng chứng kiểm chứng kỹ thuật

### 2.1. Chạy `pytest tests/test_tv3_demo.py` trên dữ liệu Bước 1 thật
```text
tests/test_tv3_demo.py::test_build_payload_disables_thinking_by_default PASSED          [ 20%]
tests/test_tv3_demo.py::test_load_frozen_samples_and_prompts PASSED                     [ 40%]
tests/test_tv3_demo.py::test_dashboard_reads_real_step1_csvs_and_ignores_dry_run PASSED [ 60%]
tests/test_tv3_demo.py::test_group_plot_files_and_captions PASSED                       [ 80%]
tests/test_tv3_demo.py::test_mock_server_streaming_and_no_think_block PASSED            [100%]
5 passed in 6.72s
```
- Kiểm tra `import demo_app.app` trong `.venv` cài Streamlit: `APP_IMPORT_OK`.

### 2.2. Kiểm tra Lint, Encoding & Khung LaTeX EN/VI
- `ruff check --no-cache` trên toàn bộ file Python của TV3: **All checks passed!**
- Kiểm tra định dạng file: 100% **UTF-8**, xuống dòng **LF (`\n`, 0 CRLF)**, chuẩn **Unicode NFC**.
- Kiểm tra tự động toàn bộ `paper/acl_en/` & `paper/acl_vi/`:
  - `acl_en`: `13` citations, `0` thiếu, `0` lỗi `\input`, `0` lỗi ngoặc `{}`.
  - `acl_vi`: `13` citations, `0` thiếu, `0` lỗi `\input`, `0` lỗi ngoặc `{}`.
  - `custom.bib`: `13` entries, `0` trùng key.

---

## 3. Vấn đề gặp phải & Cách xử lý

- **Ảnh `.png` Bước 1 chưa có sẵn trong `results/figures/` tại thời điểm đầu tuần:** Sơn đã đẩy script `analysis/system_plots/plot_step1.py` nhưng chưa đẩy file ảnh `.png` sinh ra. Mình đã đọc trực tiếp tên file chuẩn trong `plot_step1.py` (`step1_tpot_speedup_b1_b8.png`, `step1_throughput_b1_b8.png`, `step1_tau_alpha_greedy_vs_sampling.png`) để map sẵn caption + nhóm hiển thị và viết test bằng file tạm (`tmp_path`), đảm bảo khi Sơn merge ảnh lên là Tab 2 hiển thị chuẩn ngay.
- **Định dạng tác giả `Cheng, et al.` trong BibTeX:** Khi rà lại `custom.bib` phát hiện cách viết `Cheng, et al.` sẽ bị BibTeX hiểu nhầm `et al.` là tên gọi khi biên dịch ACL; đã đổi sang cú pháp chuẩn `Cheng and others`.

---

## 4. Tài liệu / Kết quả đã đọc & Điểm rút ra áp dụng

- Đọc các báo cáo phân tích Bước 1 mới merge của nhóm: `results/eval/pilot_thinking_report.md`, `exact_match_divergence_audit.md`, `math_error_audit.md` và phần viết mới của Tín & Hoàng trong `paper/acl_en/sections/03_methodology.tex`, `04_experiments.tex`, `05_discussion.tex`.
- **Điểm áp dụng trực tiếp:**
  1. Chọn đúng cấu hình dẫn đầu Bước 1 (`DSpark`, đạt `2.98×` trên Toán và `1.48×` trên Tóm tắt) cùng 2 mẫu `xlsum_0004` và `mgsm_0006` đưa vào kịch bản quay live `demo_app/video_script.md`.
  2. Thống nhất thuật ngữ Việt – Anh trong `paper/acl_vi/sections/02_related_work.tex` khớp với các phần dịch `03_methodology.tex` / `04_experiments.tex` mà Hoàng và Tín đang viết.
  3. Tổ chức lại Tab 2 thành các tab con thay vì trải dài 9 bảng CSV giúp phần quay Tab 2 trong video demo gọn gàng, dễ theo dõi hơn.

---

## 5. Kế hoạch Tuần 4

- Kiểm tra hiển thị thực tế toàn bộ ảnh Bước 1, Bước 2, `nsys` và Đường biên Pareto trên Tab 2 ngay khi Sơn đẩy ảnh `.png` lên `results/figures/`.
- Chốt lịch với Thành chạy `demo_app/app.py` trên 2 server A100 theo `demo_app/video_script.md`, nhận video quay thô về biên tập, lồng giọng đọc và ghép phụ đề hoàn chỉnh Video Demo 2–3 phút.
- Phối hợp cùng cả nhóm ghép đầy đủ các mục vào `paper/acl_en/` & `paper/acl_vi/`, tải `acl.sty` biên dịch PDF trên Overleaf và căn chỉnh hình/bảng nằm gọn trong giới hạn 10 trang ACL.
