---
marp: true
theme: default
paginate: true
size: 16:9
style: |
  section {
    font-size: 21px;
    padding: 34px 46px;
  }
  h1, h2 {
    color: #1B365D;
  }
  table {
    font-size: 16px;
  }
  .cols {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 22px;
  }
---

# Slide 5 — Hệ thống đo đạc chuẩn xác & Quy trình Benchmark (`vLLM 0.34.0`)

*Phần trình bày **Sơn (TV2)** — Slides 5–8: Hạ tầng đo đạc, Kết quả Bước 1, Bước 2 (5 trục) & Profiling `nsys`*

<div class="cols">
<div>

### Kiến trúc Harness (`benchmarks/`)
- **Hạ tầng khóa cứng:** `1x A100-PCIE-40GB` (SM80), NUMA `taskset`, `--disable-prefix-caching`, `VLLM_USE_FLASHINFER_SAMPLER=0`, bật `--enable-per-request-metrics` (`<0,25%` overhead ở $B=32$).
- **Cửa sổ ổn định $[t_1, t_2]$ (`run_bench.py`):** Sau $\max(4, B)$ warm-up, poll `/metrics` chờ `num_requests_running >= min(B, N)` mới mở $t_1$; mọi lượt $B \ge 2$ đạt $B_{\text{eff}} \ge 0,9B$ (`ss_valid = true`).
- **Tái sử dụng công bằng:** Lọc đúng 64 mẫu `in_sweep64 == true` từ file `full` ở $B=1$ khi ghép trục Bước 2 & đối chứng `MGSM-EN-64`.

</div>
<div>

### Vá công thức TPOT dưới SpecDecode (`metrics_scraper.py`)
- Trong `vLLM 0.34.0`, `inter_token_latency_seconds` chỉ ghi **1 lần / bước decode** dù bước đó sinh $\tau$ token $\to$ $\Delta\text{sum}/\Delta\text{count}$ là **`ss_step_ms`** (ms/bước).
- Công thức chuẩn xác khớp `0,00 ms` với `mean_itl_ms`:
$$\text{TPOT}_{\text{ss}} = \frac{\Delta(\texttt{itl\_seconds\_sum})}{\Delta(\texttt{gen\_tokens}) - \Delta(\texttt{ttft\_count})} \times 1000$$
- **Tổng quy mô dữ liệu:** **184 lượt chạy GPU thật** + **8 điểm chụp `nsys`** (`node_only`, sai số cộng tính $<0,001\text{ ms}$).

</div>
</div>

<!-- Speaker Notes (Slide 5, ~40s):
Chuyển sang phần hệ thống đo đạc và kết quả hiệu năng. Toàn bộ 184 lượt benchmark chính thức và 8 điểm chụp Nsight Systems được tự động hóa trên một GPU A100 40GB với client bất đồng bộ kiểm soát đúng mức đồng thời B từ 1 đến 32. Một đóng góp kỹ thuật quan trọng của nhóm là phát hiện metric inter_token_latency của vLLM chỉ ghi một lần mỗi bước giải mã, tức đo ms/bước chứ không phải ms/token dưới Speculative Decoding; chúng em đã vá mẫu số thành số token pha decode thực tế, cho sai số 0,00 ms so với per-request TPOT, đồng thời lọc đúng 64 mẫu in_sweep64 khi so sánh B=1 với B=2 đến 32.
-->

---

# Slide 6 — Bước 1: So sánh 4 thế hệ Drafter & Đối chứng Anh–Việt

<div class="cols">
<div>

### Kết quả Bước 1 (`BF16`, $T=0$, `XL-Sum` vs `Global-MGSM`)

| Cấu hình | Sum $B=1$ | Sum $B=8$ | Math $B=1$ | Math $B=8$ |
| :--- | :---: | :---: | :---: | :---: |
| `BF16 Base` | 13,36 ms (`1,00×`) | 459 tok/s | 13,30 ms (`1,00×`) | 567 tok/s |
| `Small06B (K=5)` | **8,99 ms (`1,49×`)** | 516 (`1,17×`) | 6,16 ms (`2,16×`) | 953 (`1,70×`) |
| `EAGLE-3 (K=5)` | 10,84 ms (`1,23×`) | 487 (`1,08×`) | 6,39 ms (`2,08×`) | 1.089 (`1,94×`) |
| `DFlash (K=7)` | 9,27 ms (`1,44×`) | 534 (`1,19×`) | 4,89 ms (`2,72×`) | 1.316 (`2,35×`) |
| **`DSpark (K=7)`** | **9,03 ms (`1,48×`)** | **541 (`1,21×`)** | **4,47 ms (`2,98×`)** | **1.444 (`2,58×`)** |

- **Sampling ($T=0,6$):** Giữ nguyên **96–100%** tốc độ Greedy (`DSpark`: `2,88×` Toán, `1,46×` Tóm tắt).

</div>
<div>

### Đối chứng cặp `MGSM-VI-64` vs `MGSM-EN-64` ($B=1$)

| Drafter | $\tau$ (VI → EN) | Speedup (VI → EN) |
| :--- | :---: | :---: |
| `Small06B` | `4,08 → 4,13` (+0,05) | `2,13× → 2,15×` |
| `EAGLE-3` | `3,14 → 3,53` (**+0,39**) | `2,07× → 2,35×` |
| **`DSpark`** | `3,77 → 4,19` (**+0,41**) | `2,94× → 3,32×` |

- **Chốt Bước 1:** Chọn **`DSpark`** (nhanh nhất nhóm khối song song) & **`Small06B`** (mạnh nhất tự hồi quy trên Tóm tắt, bền vững đa ngữ) vào Bước 2.

</div>
</div>

<!-- Speaker Notes (Slide 6, ~45s):
Ở Bước 1 trên BF16, hai tác vụ tiếng Việt thể hiện sự tương phản rất rõ. Trên giải toán Global-MGSM, DSpark K=7 đạt tới 2,98 lần ở B=1 (4,47 ms/token) và giữ 2,58 lần ở B=8 (1.444 token/giây). Trong khi đó trên tóm tắt XL-Sum, độ dài chấp nhận tau thấp hơn khiến Small06B (1,49 lần) và DSpark (1,48 lần) bám sát nhau ở B=1, nhưng khi lên B=8 DSpark vẫn dẫn đầu. Khi đối chiếu cùng 64 bài toán giữa tiếng Việt và tiếng Anh, nhóm drafter dùng hidden states như EAGLE-3 và DSpark bị hụt khoảng 0,4 token chấp nhận trên tiếng Việt, còn Qwen3-0.6B đa ngữ gần như bất biến. Từ đây nhóm chốt cặp DSpark và Small06B sang Bước 2.
-->

---

# Slide 7 — Bước 2 (Trục 1 & 2): Crossover $B \times (K+1)$, Adaptive & Quantization

<div class="cols">
<div>

### Trục 1 — Batch × $K$ & Adaptive (`TRITON_ATTN`)
- **Điểm gãy $B \times (K+1)$:** Trên Tóm tắt ($\tau \approx 1,9$), `DSpark K=7` tụt xuống **`0,85×`** ở $B=32$ ($B(K+1)=256$); giảm $K=3$ kéo lại **`0,97×`**.
- **Adaptive Verification cứu nguy ở lô lớn ($B=32$):**
  - Tóm tắt: `0,90×` (`k7triton`) $\to$ **`1,03×`** (`adapt`, `1.052 tok/s`).
  - Toán: `1,63×` (`k7triton`) $\to$ **`1,74×`** (`adapt`, `3.132 tok/s`).

</div>
<div>

### Trục 2 — Quantization & Thu hẹp Headroom
- **Thu hẹp Headroom nội bộ (`DSpark`, Sum $B=1$):**
  - **`BF16: 1,45×`** $\to$ **`W8A8: 1,31×`** $\to$ **`W4A16: 1,08×`** (tụt `0,80×` ở $B=8$, `0,67×` ở $B=32$ trên `W4A16`).
- **2 cấu hình tốc độ tuyệt đối đỉnh cao (Toán):**
  - **Độ trễ thấp nhất ($B=1$):** **`W4A16 + DSpark`** đạt **`2,68 ms/tok`** (`373 tok/s`, **`4,96×`** so với `BF16 Base`).
  - **Thông lượng cao nhất ($B=32$):** **`W8A8 + DSpark`** đạt **`3.454 tok/s`** (`1,48×` `W8A8 Base`, INT8 Tensor Core).

</div>
</div>

<!-- Speaker Notes (Slide 7, ~45s):
Sang Bước 2, ở Trục 1 khi mở rộng Batch Size từ 1 đến 32, tải kiểm chứng B nhân (K+1) đẩy GPU sang vùng compute-bound làm fixed-K trên tác vụ tóm tắt tụt dưới 1 lần ở B=32. Đối chiếu cặp trên cùng backend TRITON_ATTN chứng minh Adaptive Verification của DSpark tự động tiết chế độ sâu đoán ở lô lớn, kéo speedup tại B=32 từ 0,90 lần lên 1,03 lần cho tóm tắt và từ 1,63 lên 1,74 lần cho toán. Ở Trục 2, lượng tử hóa mô hình đích thu hẹp dư địa tăng tốc nội bộ của SpecDecode do target đã nhanh lên sẵn, nhưng trên giải toán, W4A16+DSpark vẫn đạt độ trễ kỷ lục 2,68 ms/token ở B=1, còn W8A8+DSpark đạt thông lượng đỉnh 3.454 token/giây ở B=32.
-->

---

# Slide 8 — Bước 2 (Trục 3 & 4) & Phân tích Phần cứng `Nsight Systems`

<div class="cols">
<div>

### Trục 3 & 4 — CUDA Graph & Ngữ cảnh `1K–16K`
- **Tắt CUDA Graph (`--enforce-eager`, $B=1$):**
  - `Small06B` (5 bước tự hồi quy): chậm đi **`3,55×–3,62×`** (`8,9 → 31,6 ms` Sum; tụt còn `0,65×` eager base).
  - `DSpark` (1 pass khối): chỉ chậm `1,39×–1,45×` (`9,2 → 12,8 ms`), giữ speedup `1,60×` Sum / `3,17×` Math.
- **Ngữ cảnh `1K → 16K`:**
  - $B=1$: `DSpark` tụt từ `1,45×` (1K) $\to$ `0,81×` (8K) $\to$ **`0,60×` (16K)** do **$\tau$ sụp dần (`1,88 → 1,26`)** + Attention phình to.
  - $B=4$: cả 2 drafter đều `< 1,0×` ngay từ **4K**.

</div>
<div>

### 8 điểm Profiling `Nsight Systems` (`A100 SM80`)

| Cấu hình (`node_only`) | Draft / Verify / Total | DRAM% / TC% |
| :--- | :---: | :---: |
| `BF16 Base B=1` | `0,0 / 13,0 / 13,4 ms` | **74,0%** / 23,6% |
| `BF16 Small06B B=1` | **`12,5 (48%)`** / 12,3 / 26,2 | 52,3% / 17,2% |
| `BF16 DSpark B=1` | **`3,3 (20%)`** / 13,3 / 16,8 | **74,6%** / 24,4% |
| `BF16 DSpark B=16` | `4,8 / 20,2 / 25,5 ms` | 56,7% / **45,8%** |
| `W4A16 DSpark B=1` | **`3,3 (33%)`** / **6,4** / 9,9 | 59,2% / 15,1% |
| `BF16 DSpark 16K` | `5,0 / 25,5 / 30,7 ms` | **Attn: 15,15 ms (12,8×)** |

</div>
</div>

<!-- Speaker Notes (Slide 8, ~45s):
Cuối cùng là Trục 3, Trục 4 và bằng chứng phần cứng từ 8 điểm chụp Nsight Systems. Tắt CUDA Graph làm Small06B chậm hơn 3,5 lần do phải phóng 5 bước draft tuần tự từ CPU, trong khi DSpark một pass hầu như miễn nhiễm. Ở ngữ cảnh 16K, DSpark giảm xuống 0,60 lần vì cả hai lý do: tau suy giảm từ 1,88 xuống 1,26 và thời gian nhân Attention trong nsys tăng vọt 12,8 lần lên 15,15 ms, vượt cả GEMM. Bảng nsys cũng khẳng định ba quy luật phần cứng: Small06B mất 48% mỗi bước để draft so với 20% của DSpark; tăng batch lên 16 đẩy Tensor Core từ 24% lên 46%; và nén W4A16 cắt đôi pha verify khiến tỷ trọng draft tăng từ 20% lên 33%, lý giải trực tiếp hiện tượng thu hẹp headroom.
-->
