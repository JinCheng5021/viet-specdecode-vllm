# Báo cáo Tuần 3 — Sơn (TV2)

* **Nhánh làm việc:** `son`
* **Thời gian:** Tuần 3 (14/12/2026 – 24/12/2026)
* **Vai trò:** Xuất bộ hình Bước 1 thật, Pipeline & Biểu đồ Bước 2 (`Batch × K`, `Adaptive`, `Quantization`, `CUDA Graph`, `Context Length`), Profiling `nsys` & Đường biên Pareto (`analysis/system_plots/`)

---

## 1. Công việc đã hoàn thành

1. **Đồng bộ nhánh `son` với `origin/main` mới nhất:**
   * Đã `git merge origin/main` (fast-forward lên `73dd028`) tiếp nhận toàn bộ dữ liệu **Turn 1 (Pilot + Bước 1)** và **Turn 2 (`session1_quant` + `session2_batch_k`, tổng 144 lượt chạy thật trên `A100-PCIE-40GB`)** cùng `results/system_summary.csv`, `results/run_manifest.csv` và `results/raw/*.jsonl.gz`.
   * Xác nhận `git config user.email` (`24022441@vnu.edu.vn`) khớp tài khoản GitHub cá nhân (`sonlu-god`).

2. **Xuất trọn bộ Biểu đồ & Bảng tổng hợp Bước 1 thật (`analysis/system_plots/plot_step1.py`):**
   * Cập nhật bộ lọc `STEP1_K_MODE` chuẩn hóa theo từng drafter (`base: k0`, `small06b: k5`, `eagle3: k5`, `dflash: k7`, `dspark: k7`) để tránh trùng khóa khi `results/system_summary.csv` có thêm các cấu hình Bước 2 (`k3`, `k7triton`, `adapt`).
   * Xuất đủ 6 file hình Bước 1 thật (`.pdf` vector `fonttype=42` + `.png` 300 DPI) vào `results/figures/` và 3 bảng tổng hợp (`step1_summary_table.{csv,md,tex}`) vào `analysis/system_plots/`:
     * `step1_tpot_speedup_b1_b8.{pdf,png}`
     * `step1_throughput_b1_b8.{pdf,png}`
     * `step1_tau_alpha_greedy_vs_sampling.{pdf,png}`
   * **Điểm nhấn số liệu Bước 1 thật:** Trên Toán (`Global-MGSM`, $B=1, T=0$), `DSpark (K=7)` đạt **`2.98×`** (`4.47 ms/tok`, $\tau = 3.80$) và giữ **`2.58×`** ở $B=8$ (`1,444 tok/s`). Trên Tóm tắt (`XL-Sum`, $B=1, T=0$), `Small06B (K=5)` (`1.49×`, $\tau = 2.96$) và `DSpark (K=7)` (`1.48×`, $\tau = 1.94$) dẫn đầu, khẳng định quyết định chốt cặp **`dspark` + `small06b`** sang Bước 2.

3. **Xây dựng Pipeline & Xuất Biểu đồ Bước 2 thật (`analysis/system_plots/plot_step2.py`):**
   * Triển khai `compute_b1_sweep64_metrics()` đọc trực tiếp `results/raw/{config_id}.jsonl.gz` và lọc đúng 64 mẫu **`in_sweep64 == True`** cho mọi lượt `dataset_scope == full` ở $B=1$ (tuân thủ tuyệt đối `docs/SCHEMA_CONTRACT.md` §2 & §8 khi ghép trục $B=1..32$ và đối chiếu Quantization).
   * Xuất **10 file hình Bước 2 thật** (`.pdf` + `.png`) vào `results/figures/` và **6 file bảng** (`step2_axis1_batch_k_table.{csv,md,tex}`, `step2_axis2_quant_table.{csv,md,tex}`) vào `analysis/system_plots/`:
     * **Trục 1 — Batch Size × Depth $K$ & Adaptive Verification:**
       * `step2_batch_scaling_b1_b32.{pdf,png}`: TPOT & Speedup xuyên suốt $B \in \{1, 2, 4, 8, 16, 32\}$.
       * `step2_bk_crossover.{pdf,png}`: Quét $K \in \{3, 5, 7\}$ và đường cong **Speedup theo tải kiểm chứng $B \times (K + 1)$** (chỉ rõ điểm crossover `< 1.0×` khi tải vượt vùng compute-bound trên `XL-Sum`).
       * `step2_triton_fixed_vs_adaptive.{pdf,png}`: Đối chiếu cặp **`dspark__k7triton`** vs. **`dspark__adapt`** trên cùng `TRITON_ATTN` từ $B=1..32$ — chứng minh Adaptive Verification kéo ngược Speedup ở $B=32$ từ `0.90×` lên **`1.03×`** (Tóm tắt) và từ `1.63×` lên **`1.74×`** (Toán).
     * **Trục 2 — Target Quantization (`BF16 / W8A8 / W4A16`) & Speedup Headroom:**
       * `step2_quant_tpot_throughput.{pdf,png}`: TPOT ($B=1$) và Throughput ($B=32$) across `BF16`, `W8A8`, `W4A16`.
       * `step2_quant_headroom.{pdf,png}`: Định lượng rõ hiệu ứng thu hẹp Speedup Headroom khi nén Target (ví dụ `DSpark` trên Tóm tắt $B=1$: **`1.45×` (`BF16`) $\to$ `1.31×` (`W8A8`) $\to$ `1.08×` (`W4A16`)**; trên Toán $B=1$: `W4A16 + DSpark` đạt tốc độ tuyệt đối cao nhất **`2.68 ms/tok` / `373 tok/s`**).
     * **Trục 3 & Trục 4 (`CUDA Graph vs. Eager` & `Context Length 1K–16K`):** Đã hoàn thiện sẵn `plot_cudagraph_vs_eager()` và `plot_context_length_sweep()` trong `plot_step2.py` (tự động xuất `step2_cudagraph_vs_eager.{pdf,png}` và `step2_context_length_1k_16k.{pdf,png}` ngay khi Thành đẩy dữ liệu Phiên 3 lên `main`).

4. **Hoàn thiện sẵn Pipeline Profiling `nsys` & Đường biên Pareto (`plot_nsys.py`, `plot_pareto.py`):**
   * `analysis/system_plots/plot_nsys.py`: Đọc `profiling/{step_breakdown.csv, hw_bottleneck.csv}`, kiểm tra ràng buộc `|draft_ms + verify_ms + cpu_overhead_ms - total_step_ms| < 0.05 ms` (§6.1), xuất `nsys_step_breakdown.{pdf,png}`, `nsys_hw_bottleneck.{pdf,png}` và `nsys_summary_table.{csv,md,tex}`.
   * `analysis/system_plots/plot_pareto.py`: Ghép tốc độ $B=1, T=0$ với `math_eval_summary.csv`, `sum_rouge_summary.csv`, `sum_judge_summary.csv`, áp dụng đúng quy tắc thừa hưởng chất lượng lossless cho `BF16 + DSpark` (§7.1), tính biên Pareto tối ưu và xuất `step3_pareto_frontier.{pdf,png}` + `step3_pareto_table.{csv,md,tex}`.

---

## 2. Bằng chứng kiểm chứng kỹ thuật

* **Pytest (`tests/test_tv2_benchmarks.py` + `tests/test_step1_plots.py` + `tests/test_step2_nsys_pareto_plots.py`):** **17/17 passed** trên Python 3.12.13 (`.venv`):
  * 10 test `benchmarks/` (Prometheus `ss_tpot_ms`, dynamic `running_batch` $B=8$, resume $B=32$, Parquet & `BatchEncoding` loader) — `PASSED`.
  * 2 test `plot_step1.py` (cả dữ liệu giả lập lẫn `results/system_summary.csv` thật 144 dòng) — `PASSED`.
  * 5 test `plot_step2.py`, `plot_nsys.py`, `plot_pareto.py` (lọc đúng 64 mẫu `in_sweep64` trên `.jsonl.gz` thật, xuất trọn bộ hình Trục 1–4, kiểm tra invariant `< 0.05 ms` cho `nsys`, kiểm tra thừa hưởng lossless & đường biên Pareto) — `PASSED`.
* **Ruff lint (`ruff check analysis/ tests/test_step1_plots.py tests/test_step2_nsys_pareto_plots.py`):** **All checks passed!**
* **Kiểm tra trực quan (Visual Inspection):** Đã rà soát ảnh `.png` xuất ra ở 300 DPI (`step1_tpot_speedup_b1_b8.png`, `step2_bk_crossover.png`, `step2_triton_fixed_vs_adaptive.png`, `step2_quant_headroom.png`) và tinh chỉnh vị trí legend/annotation động để không chồng chữ.
* **Định dạng file:** Toàn bộ script, bảng `.csv/.md/.tex` và báo cáo đều chuẩn **UTF-8**, **LF (`\n`)**, **Unicode NFC**.

---

## 3. Vấn đề gặp phải & Cách xử lý

1. **Va chạm khóa khi `system_summary.csv` chứa chung Bước 1 và Bước 2:** Ban đầu `plot_step1.py` chỉ lọc theo `bf16` và `B in {1, 8}` nên khi Thành đẩy thêm `small06b__k3/k7` và `dspark__k7triton/adapt` vào `system_summary.csv`, `set_index("drafter")` sẽ bị trùng khóa. Đã khóa cứng map `STEP1_K_MODE` chuẩn Bước 1 trong `load_step1_dataframe()` và bổ sung test trực tiếp trên CSV thật.
2. **Chồng nhãn chú thích trên đồ thị đường cong sát nhau (`TRITON_ATTN` & `Quant Headroom`):** Khi kiểm tra ảnh `.png` 300 DPI phát hiện nhãn hai đường `Fixed-K=7` và `Adaptive` cắt nhau ở $B=2..8$ và legend che nhẹ đường `DSpark K=7` ở đồ thị $B \times (K+1)$. Đã nâng cấp đặt offset nhãn động theo giá trị cao/thấp giữa 2 đường và dời legend sang `lower left`.
3. **Dữ liệu Phiên 3 (`eager`, `longctx`, `profiling/*.csv`) & Bước 3B (`W4A16/W8A8` eval) chưa có trên `main`:** Không commit số liệu giả; đã hoàn thiện và kiểm thử end-to-end toàn bộ script (`plot_step2.py` Trục 3–4, `plot_nsys.py`, `plot_pareto.py`) trên fixture chuẩn schema trong `tmp_path` để chạy 1 lệnh xuất hình ngay khi Thành, Tín và Hoàng đẩy dữ liệu.

---

## 4. Tài liệu / Paper đã đọc & Điểm rút ra áp dụng

* **Roofline Model & Speculative Decoding Compute-Bound Crossover ($B \times (K+1)$):** Khi tải kiểm chứng $B \times (K+1)$ tăng vượt điểm bão hòa Tensor Core của A100 SM80 (đặc biệt trên tác vụ $\tau$ thấp như `XL-Sum`, $\tau \approx 1.9$), chi phí verify tuyến tính vượt lợi ích chấp nhận khiến speedup tụt dưới `1.0×` — đây là lý do trực quan hóa trục $B \times (K+1)$ theo thang $\log_2$ và đối chiếu cặp `Adaptive Verification` giúp làm rõ cơ chế phục hồi tốc độ ở $B=16, 32$.
* **Memory-Bandwidth Compression under Quantization (W4A16 Marlin / W8A8 CUTLASS):** Khi Target được nén trọng số giảm thời gian đọc VRAM, phần headroom dành cho Speculative Decoding thu hẹp rõ rệt, đặc biệt ở vùng $\tau$ thấp (Tóm tắt), trong khi ở vùng $\tau$ cao (Toán, $\tau \approx 3.8$) `W4A16 + DSpark` vẫn mang lại tốc độ tuyệt đối cao nhất.

---

## 5. Kế hoạch Tuần 4

* Ngay khi Thành đẩy Phiên 3 (`step2_cg`, `step2_ctx`, `profiling/{step_breakdown.csv, hw_bottleneck.csv}`) và Tín/Hoàng đẩy kết quả Bước 3B (`W4A16`, `W8A8`): chạy một lượt `plot_step2.py`, `plot_nsys.py`, và `plot_pareto.py` để hoàn tất 100% biểu đồ cuối cùng trong `results/figures/`.
* Phối hợp với Quang (TV3) kiểm tra hiển thị toàn bộ hình thật trên Tab 2 `demo_app/` và chèn các bảng `.tex` + hình `.pdf` vào `paper/acl_en/sections/04_experiments.tex` & `paper/acl_vi/`.
* Hỗ trợ rà soát số liệu thống nhất toàn bài báo ACL và slide thuyết trình cuối kỳ.
