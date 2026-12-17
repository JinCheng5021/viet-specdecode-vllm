# Báo cáo Tuần 2 — Sơn (TV2)

* **Nhánh làm việc:** `son`
* **Thời gian:** Tuần 2 (07/12/2026 – 13/12/2026)
* **Vai trò:** Sửa lỗi kỹ thuật Tuần 1 (`run_bench.py`, `build_longctx.py`) & Pipeline vẽ Biểu đồ Bước 1 (`analysis/system_plots/`)

---

## 1. Công việc đã hoàn thành

1. **Đồng bộ nhánh `son` với `origin/main`:**
   * Đã `git merge origin/main` (fast-forward lên commit `6b1cc6a` bao gồm toàn bộ PR Tuần 1 của TV1–TV5) và kiểm tra `git config user.email` (`24022441@vnu.edu.vn`).
2. **Sửa 2 lỗi kỹ thuật phát sinh từ code Tuần 1 (`benchmarks/`):**
   * **Sửa lỗi chụp sớm mốc `t1` trong `benchmarks/run_bench.py` & `benchmarks/metrics_scraper.py`:**
     * Bổ sung coroutine `_steady_state_starter()` bất đồng bộ chỉ mở cửa sổ $[t_1, t_2]$ khi server vLLM thực tế đã đạt `vllm:num_requests_running >= min(B, total_pending)` (thay vì chụp ngay khi client lấy slot lúc server còn rỗng `0`).
     * Giới hạn concurrency pha warm-up theo `batch_size` (mặc định `max(4, batch_size)`), tái sử dụng snapshot `snap_t1` vừa poll qua `SteadyStateMonitor.start_window(t1_ts=..., snap_t1=...)`, và đẩy `monitor.stop_window()` sang `asyncio.to_thread` để không nghẽn event loop.
   * **Sửa lỗi tải `csebuetnlp/xlsum` & unwrap `BatchEncoding` trong `benchmarks/build_longctx.py`:**
     * Thay thế lệnh `load_dataset("csebuetnlp/xlsum", "vietnamese")` (bị từ chối trên `datasets` mới) bằng hàm `load_xlsum_vietnamese_test()` đọc trực tiếp nguồn Parquet chuẩn (`hf://datasets/csebuetnlp/xlsum@refs/convert/parquet/vietnamese/test/0000.parquet`), kèm cơ chế fallback sang `huggingface_hub` + `pyarrow.parquet`.
     * Bổ sung bước unwrap `Mapping` / `BatchEncoding` (`input_ids` và danh sách lồng nhau `[[...]]`) trong `make_prompt_token_counter()` để tương thích các phiên bản `transformers` mới.
3. **Xây dựng pipeline vẽ Biểu đồ & Bảng tổng hợp Bước 1 (`analysis/system_plots/plot_step1.py`):**
   * Đọc tự động từ `results/system_summary.csv` (không nhập số tay), lọc đúng phạm vi Bước 1 (`bf16`, `ctxstd`, `cg`, `sum`/`math`, `B in {1, 8}`, `T in {0.0, 0.6}`), chọn `pr_tpot_mean_ms` ở $B=1$ và `ss_tpot_ms` ở $B=8$ đúng `docs/SCHEMA_CONTRACT.md` §5.
   * Xuất đồng thời **`.pdf` (vector font chuẩn ACL `fonttype=42`)** và **`.png` (300 DPI)** với bảng màu đồng nhất (Okabe-Ito colorblind-safe) cho 5 cấu hình (`base`, `small06b`, `eagle3`, `dflash`, `dspark`):
     * `step1_tpot_speedup_b1_b8.{pdf,png}`: So sánh TPOT (ms/tok) và Actual Speedup ($\times$) ở $B=1$ và $B=8$ trên Tóm tắt vs. Toán.
     * `step1_throughput_b1_b8.{pdf,png}`: So sánh Throughput (tokens/s) ở $B=1$ và $B=8$ trên 2 tác vụ.
     * `step1_tau_alpha_greedy_vs_sampling.{pdf,png}`: So sánh Mean Acceptance Length ($\tau$) và Acceptance Rate ($\alpha$) giữa Greedy ($T=0$) và Sampling ($T=0.6, p=0.95, k=0$) ở $B=1$.
   * Xuất bộ bảng tổng hợp sạch `step1_summary_table.{csv,md,tex}` (LaTeX `booktabs`) sẵn sàng đưa vào Mục 4 báo cáo ACL.
4. **Mở rộng bộ kiểm thử tự động (`tests/test_tv2_benchmarks.py`, `tests/test_step1_plots.py`):**
   * Thêm test mock server theo dõi `vllm:num_requests_running` động (bắt đầu từ `0`, tăng/giảm theo request thực tế ở $B=8$) chứng minh `mean_running_batch >= 0.9 * B` và `ss_valid == "true"`.
   * Thêm test kiểm chứng unwrap `BatchEncoding` và loader Parquet của `build_longctx.py`.
   * Thêm test end-to-end kiểm chứng toàn bộ 9 đầu ra (`.pdf`, `.png`, `.csv`, `.md`, `.tex`) của `plot_step1.py`.

---

## 2. Bằng chứng kiểm chứng kỹ thuật

* **Pytest (`tests/test_tv2_benchmarks.py` + `tests/test_step1_plots.py`):** **8/8 passed (`14.25s`)** trên Python 3.12.13 (`.venv`, `--extra bench --extra plots --extra dev`):
  * `test_prometheus_parse_and_ss_tpot_formula` — `PASSED`
  * `test_upsert_system_summary_and_speedup` — `PASSED`
  * `test_expand_work_items_b32_repeat_and_payload` — `PASSED`
  * `test_run_bench_end_to_end_and_resume_b32` — `PASSED`
  * `test_build_longctx_packing_and_exclusion` — `PASSED`
  * `test_steady_state_waits_for_dynamic_running_batch` — `PASSED` (xác minh `peak_running == 8`, `mean_running_batch >= 7.2`, `ss_valid == "true"`)
  * `test_build_longctx_batch_encoding_and_parquet_loader` — `PASSED` (xác minh unwrap `BatchEncoding` và đọc nguồn Parquet `refs/convert/parquet`)
  * `test_generate_all_step1_artifacts` — `PASSED` (xác minh đủ 9 đầu ra `.pdf`, `.png`, `.csv`, `.md`, `.tex` từ bảng 30 dòng Bước 1)
* **Ruff lint (`.venv\Scripts\ruff.exe check benchmarks/ analysis/ tests/test_tv2_benchmarks.py tests/test_step1_plots.py`):** **All checks passed!**
* **Định dạng file:** Toàn bộ 8 file sửa/tạo mới đều thuần **UTF-8**, xuống dòng **LF (`\n`)**, chuẩn hóa **Unicode NFC**.

---

## 3. Vấn đề gặp phải & Cách xử lý

1. **Dữ liệu thật `results/system_summary.csv` Bước 1 chưa có trên `origin/main`:** Tại thời điểm khóa PR, Thành (TV1) mới đẩy runner `run_turn1.sh` trên nhánh `origin/thanh` và chưa đẩy `results/system_summary.csv` từ GPU A100 lên `main`. Đã kiểm chứng toàn bộ pipeline `plot_step1.py` bằng bộ test end-to-end với 30 cấu hình giả lập đúng schema trong `tmp_path` (tuyệt đối không commit số liệu giả vào `results/figures/`). Ngay khi Thành đẩy `results/system_summary.csv`, chỉ cần chạy `uv run python -m analysis.system_plots.plot_step1` để sinh trọn bộ hình thật.
2. **Đồng bộ bản vá với nhánh `origin/thanh`:** Thành đã vá tạm lỗi `t1` và `build_longctx.py` trên `origin/thanh` để kịp chạy thử trên lab. Đã đối chiếu thiết kế tương thích hoàn toàn để khi cả 2 nhánh merge vào `main` không xảy ra xung đột logic.

---

## 4. Tài liệu / Paper đã đọc & Điểm rút ra áp dụng

* **vLLM V1 Engine & Prometheus Metrics Specification (`vllm 0.34.0`):** Hiểu rõ vòng đời metric `vllm:num_requests_running` và sự khác biệt giữa `inter_token_latency_seconds` (tính theo bước decode) và TPOT thực tế (tính theo token pha decode) dưới Speculative Decoding.
* **ACL Publication Visualization Guidelines (Okabe-Ito Colorblind-Safe Palette & Vector PDF `fonttype=42`):** Áp dụng mã màu phân biệt tốt cả khi in đen trắng/mù màu và nhúng font chuẩn TrueType vào file PDF vector để không bị lỗi chữ khi biên dịch LaTeX trên Overleaf.

---

## 5. Kế hoạch Tuần 3

* Ngay khi Thành (TV1) đẩy `results/system_summary.csv` Bước 1 lên `main`: chạy `plot_step1.py` xuất toàn bộ biểu đồ & bảng số liệu Bước 1 thật vào `results/figures/`.
* Xây dựng bộ script vẽ biểu đồ **Bước 2** (5 trục tối ưu: Batch Size `1..32` có lọc `in_sweep64 == true` cho `B=1` từ file `full`, Fixed-$K$ vs. Adaptive, Quantization `BF16/W4A16/W8A8`, CUDA Graph vs. Eager, Context Length `1K..16K`).
* Xây dựng script vẽ biểu đồ **Profiling `nsys`** từ `profiling/step_breakdown.csv` và `profiling/hw_bottleneck.csv` (Draft vs. Verify vs. CPU Idle; DRAM BW / SM / Tensor Core) và chuẩn bị khung vẽ **Pareto Frontier** (Bước 3).
