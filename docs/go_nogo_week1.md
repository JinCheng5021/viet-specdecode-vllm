# Biên bản Chốt Cổng Go/No-Go Tuần 1 (`docs/go_nogo_week1.md`)

* **Dự án:** `viet-specdecode-vllm` — Đánh giá các phương pháp Drafter và tối ưu Speculative Decoding cho tiếng Việt trên `Qwen/Qwen3-8B` với `vLLM`
* **Người lập:** TV1 — Tech Lead (Core LLM Inference & Profiling `nsys`)
* **Máy chủ kiểm chứng:** `MV-DZ-A100-01` (`NVIDIA A100-PCIE-40GB`, Compute Capability `8.0` / SM80, 2x AMD EPYC 7413, Ubuntu 20.04.6 LTS, `GLIBC 2.31`, Driver `580.82.09`)
* **Ngày chốt kỹ thuật Lượt 0:** 03/12/2026 *(Cổng Tuần 1 dự kiến đóng hoàn toàn sau khi đủ 5 PR của TV1–TV5 vào `main`, hạn Chủ nhật 06/12/2026)*
* **Trạng thái Lượt 0 (Phụ lục Mục 11):** **GO — PASS 100% (5/5 hạng mục Mục 11 + Kiểm chứng Sampler & Metrics)**

---

## 1. Bảng Tổng hợp Quyết định Go/No-Go (Phụ lục Mục 11)

| Hạng mục | Nội dung kiểm chứng trên A100 | Kết quả đo thực tế | Trạng thái | Quyết định khóa cấu hình |
| :--- | :--- | :--- | :---: | :--- |
| **11.1** | `GLIBC 2.31` & wheel CUDA 13.x (`vllm==0.34.0`, `torch==2.14.0+cu132`) | Pass 4/4 (`silu_and_mul`, BF16 matmul, Triton PTX JIT, SM80) | **PASS** | Giữ nguyên `.venv` CUDA 13.2 (`uv`), không cần fallback CUDA 12.x |
| **Weights** | Tải 7 checkpoint chính về `$HOME/hf_cache` (tránh `/dev/shm`) | Đủ 7/7 (`42G`), xác minh `local_files_only=True` OK | **PASS** | Cố định `HF_HOME=/home/thanhlt/hf_cache`, `VLLM_CACHE_ROOT=/home/thanhlt/vllm_cache` |
| **Mục 1** | Baseline `Qwen/Qwen3-8B` BF16, CUDA Graph, API & Prometheus | `FLASH_ATTN`, `FULL_AND_PIECEWISE`, `13.07 ms/tok`, 74 metric `vllm:*` | **PASS** | Khóa `return_token_ids=True`, `per-request-metrics`, `--disable-prefix-caching`, `--generation-config vllm` |
| **11.2 (Mục 2)** | 4 Drafter BF16 (`draft_model`, `eagle3`, `dflash`, `dspark` Fixed-$K$ & Adaptive) + sweep $K$ | Đủ 4/4 chạy sạch; `eagle3` qua plugin `+1`; `dspark` Adaptive qua `TRITON_ATTN`; $K=5$ trên `block7` giữ nguyên `5` | **PASS** | `eagle3` chạy `method="deepspec_eagle3"`; `dflash` chạy `method="dspark"`; Adaptive đối chiếu cặp trên `TRITON_ATTN` |
| **11.3 (Mục 3)** | `W4A16` Marlin + `W8A8` CUTLASS INT8 + ghép `dspark` BF16 (`lm_head` BF16) | `MarlinLinearKernel` (`6.05 ms`, `2.16×`), `CutlassInt8ScaledMMLinearKernel` (`9.22 ms`), `+2.32 GiB` drafter BF16 sạch | **PASS** | Giữ nguyên `RedHatAI` `W4A16` (không đổi AWQ) và `nytopop` `W8A8` |
| **Sampler & Metrics** | `VLLM_USE_FLASHINFER_SAMPLER=0`, `top_k` cho `t06`, công thức Prometheus `ss_tpot_ms` | `RejectionSampler` luôn dùng Triton Qrita; Sampling `k=0` chỉ `+0.46%` Base / `+0.88%` DSpark; vá mẫu số `ss_tpot_ms` khớp `0.00 ms` | **PASS** | Giữ `VLLM_USE_FLASHINFER_SAMPLER=0`, chốt `top_k=0` cho `t06`, vá `SCHEMA_CONTRACT.md` |
| **11.5 (Mục 4)** | Overhead `--enable-per-request-metrics` + `summary` ở $B=32$ (`BF16 + dspark K=7`) | 3 reps: `-0.25%` throughput, `+0.13%` TPOT (`< 1%`) | **PASS** | Bật cố định `--enable-per-request-metrics` xuyên suốt $B = 1..32$ |
| **11.4 (Mục 5)** | `nsys` `--cuda-graph-trace=node` vs. `graph`, `ga100` metrics, `CLOCK_MONOTONIC`, NVTX | `node` (`16.234 ms`) vs. `graph` (`16.152 ms`) lệch `+0.51%` ($\ll 5\%$); `ga100` DRAM/SM/Tensor & NVTX OK | **PASS** | Chốt chụp 1 lượt `--cuda-graph-trace=node` (`node_only`), lọc `GPU_METRICS` theo `[t_start, t_end]` |

---

## 2. Chi tiết Bằng chứng Kiểm chứng trên A100

### 2.1. Hạ tầng & Checkpoint (Mục 11.1 & Weights)
* **Môi trường `.venv`:** `vllm==0.34.0`, `torch==2.14.0+cu132`, `triton==3.8.0`, `flashinfer-python==0.7.3`, `compressed-tensors==0.17.0`, `ninja==1.13.2`, `huggingface-hub==2.5.0`, `hf-xet==1.8.0`, `prometheus-client==0.26.0` (Python 3.12 qua `uv 0.12.18` tại `/run/user/1010/uv/python/...`).
* **7 Checkpoint (`42G` tại `/home/thanhlt/hf_cache`):** `Qwen/Qwen3-8B` (`15.27 GB`), `Qwen/Qwen3-0.6B` (`1.41 GB`), `deepseek-ai/eagle3_qwen3_8b_ttt7` (`2.88 GB`), `deepseek-ai/dflash_qwen3_8b_block7` (`4.27 GB`), `deepseek-ai/dspark_qwen3_8b_block7` (`4.42 GB`), `RedHatAI/Qwen3-8B-quantized.w4a16` (`5.69 GB`), `nytopop/Qwen3-8B.w8a8` (`8.81 GB`).
* **CPU Pinning & Lưu trữ:** `configs/serving/serve_wrapper.sh` ánh xạ động `GPU 0 -> taskset -c 0-23`, `GPU 1/2/3 -> taskset -c 24-47`. Tuyệt đối không ghi vào `/dev/shm` (đã chạm `92%` trên máy dùng chung).

### 2.2. Mục 1 & Mục 2 — Baseline + 4 Drafter BF16 ($B = 1$, Greedy $T = 0$, `enable_thinking=False` trừ cột Think)

| Cấu hình | `method` / Backend | `K` | `EN_no_think` (`ITL` / `tok/s` / $\tau$) | `VI_no_think` (`ITL` / `tok/s` / $\tau$) | `VI_think` (`ITL` / `tok/s` / $\tau$) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`Qwen3-8B` Baseline** | — / `FLASH_ATTN` | `0` | — | `13.07 ms` / `75.47` / — *(EN/VI chung)* | — |
| **Small Draft (`Qwen3-0.6B`)** | `draft_model` / `FLASH_ATTN` | `5` | — | `10.38 ms` / `83.51` / `2.52` *(64 tok)* | — |
| **EAGLE-3 (`eagle3_qwen3_8b_ttt7`)** | `deepspec_eagle3` (plugin) / `FLASH_ATTN` | `5` | `4.41 ms` / `220.45` / `4.64` | `11.37 ms` / `87.47` / `1.69` | `9.35 ms` / `106.11` / `2.05` |
| **DFlash (`dflash_qwen3_8b_block7`)** | `dspark` / `FLASH_ATTN` | `7` | `2.37 ms` / `400.42` / `7.00` | `8.47 ms` / `117.22` / `1.84` | `5.88 ms` / `167.80` / `2.65` |
| **DSpark Fixed (`dspark_qwen3_8b_block7`)** | `dspark` / `FLASH_ATTN` | `7` | `2.03 ms` / `467.80` / `7.94` | `8.19 ms` / `121.06` / `1.95` | `6.05 ms` / `162.87` / `2.65` |
| **DSpark Adaptive (`dspark_qwen3_8b_block7`)** | `dspark` (`adaptive=true`) / `TRITON_ATTN` | `7` | `2.06 ms` / `446.66` / `7.94` | `9.09 ms` / `108.45` / `1.78` | `5.82 ms` / `168.23` / `2.87` |

* **Plugin `vllm_deepspec_eagle3` (`plugins/vllm_deepspec_eagle3/`):** Đăng ký `Qwen3Eagle3Model -> Eagle3Qwen3ForCausalLM` và `method="deepspec_eagle3"` trong bộ nhớ, ánh xạ `target_layer_ids: [1, 9, 17, 25, 33]` sang `eagle_aux_hidden_state_layer_ids: [2, 10, 18, 26, 34]` (né bẫy lệch `±1`, 16/16 tensor khớp 1-đối-1, log xác nhận `Using Eagle3 auxiliary layers from config: (2, 10, 18, 26, 34)`).
* **DSpark Adaptive Verification trên A100 SM80:** `FLASH_ATTN` và `FLASHINFER` đều từ chối varlen decode CUDA graph cho Adaptive Verification; `TRITON_ATTN` chạy PASS với Full CUDA Graph. Ngoài ra test $K=5$ trên `block7` giữ nguyên `num_spec_tokens=5`, mở khóa nhánh sweep $K \in \{3, 5, 7\}$ ở Bước 2 Trục 1.

### 2.3. Mục 3 — Quantization (`W4A16`, `W8A8`) & ghép `dspark` BF16

| Cấu hình | Kernel thực tế xác nhận từ log | VRAM (Model / KV Cache) | `VI_no_think` (`ITL` / `tok/s` / $\tau$) | `VI_math` (`ITL` / `tok/s` / $\tau$) | `EN_no_think` (`ITL` / `tok/s` / $\tau$) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`W4A16` Base** (`RedHatAI`) | `MarlinLinearKernel` | `5.97` / `28.45 GiB` | `6.05 ms` / `163.51` / — | `6.05 ms` / `163.55` / — | `6.26 ms` / `157.97` / — |
| **`W4A16` + `dspark`** | `MarlinLinearKernel` + BF16 `dspark` | `8.29` / `26.04 GiB` (`+2.32 GiB`) | `4.81 ms` / `205.14` / `1.90` | `3.01 ms` / `323.05` / `3.02` | `1.43 ms` / `644.85` / `6.68` |
| **`W8A8` Base** (`nytopop`) | `CutlassInt8ScaledMMLinearKernel` | `9.04` / `25.37 GiB` | `9.22 ms` / `108.08` / — | `9.21 ms` / `107.90` / — | `9.22 ms` / `107.96` / — |
| **`W8A8` + `dspark`** | `CutlassInt8ScaledMMLinearKernel` + BF16 `dspark` | `11.36` / `22.97 GiB` (`+2.32 GiB`) | `6.67 ms` / `148.46` / `1.84` | `3.77 ms` / `258.31` / `3.28` | `1.82 ms` / `515.73` / `7.06` |

* Cả 2 bản Quant đều giữ `lm_head` BF16 (`ignore: ["lm_head"]`, né `#68711`) và drafter BF16 (`+2.32 GiB` đồng nhất, né `#61003`).
* Bằng chứng sớm cho RQ2: Speedup nội bộ của `dspark` trên `VI_no_think` thu hẹp dần khi nén Target (`BF16: 1.60×` $\to$ `W8A8: 1.38×` $\to$ `W4A16: 1.26×`).

### 2.4. Kiểm chứng Sampler, `top_k=0` & Công thức Prometheus TPOT (trước Mục 4)
* **`VLLM_USE_FLASHINFER_SAMPLER=0`:** Mã nguồn `vllm 0.34.0` (`rejection_sampler.py:273-307`, `model_runner.py:486-487`, `topk_topp_sampler.py:212-215`) xác nhận `RejectionSampler` luôn dùng kernel Triton Qrita (`apply_top_k_top_p_triton`), không bao giờ dùng FlashInfer. Giữ `=0` đảm bảo Baseline và 4 Drafter dùng cùng họ kernel Triton Qrita (đối xứng thực nghiệm).
* **Thực đo Sampling ở $B=1$ (`enable_thinking=False`, trung bình 3 req sau warm-up):**
  * `BF16 Base`: `greedy_T0 = 13.09 ms`; `samp_p95_k0 (T=0.6, top_p=0.95, top_k=0) = 13.15 ms` (**`+0.46%`**); `samp_p95_k20 = 13.26 ms` (`+1.30%`).
  * `BF16 + dspark (K=7)`: `greedy_T0 = 9.45 ms` (`15.99 ms/step`, `τ=1.69`); `samp_p95_k0 = 9.66 ms` (`16.13 ms/step`, **`+0.88%`**, `τ=1.67`); `samp_p95_k20 = 9.60 ms` (`16.19 ms/step`, `+1.25%`, `τ=1.69`).
  * **Chốt kỹ nghệ `t06`:** Truyền tường minh `temperature=0.6, top_p=0.95, top_k=0` cùng `--generation-config vllm`.
* **Vá công thức Prometheus `ss_tpot_ms` (`SCHEMA_CONTRACT.md` §5):** `vllm:inter_token_latency_seconds` chỉ `append(itl)` 1 lần mỗi bước decode (`stats.py:559-560`), nên $\Delta\text{sum} / \Delta\text{count}$ là `ms/step` (`15.99 ms`) chứ không phải `ms/token` (`9.45 ms`). Công thức đã vá:
  $$\text{ss\_tpot\_ms} = \frac{\Delta(\texttt{vllm:inter\_token\_latency\_seconds\_sum})}{\Delta(\texttt{vllm:generation\_tokens\_total}) - \Delta(\texttt{vllm:time\_to\_first\_token\_seconds\_count})} \times 1000$$
  (khớp sai số `0.00 ms` với `mean_itl_ms` per-request), kèm cột phụ `ss_step_ms` ($\Delta\text{itl\_sum} / \Delta\text{itl\_count} \times 1000$).

### 2.5. Mục 4 — Overhead `--enable-per-request-metrics` ở $B = 32$ (`BF16 + dspark K=7`)

| Chế độ (3 reps, $B=32$, $N=128$) | `B_eff` | `ss_thr (tok/s)` | `ss_tpot (ms)` | `ss_step (ms)` | `wall (s)` | $\tau$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **OFF** (`pr=0/128`) | `31.12–31.44 / 32` | `1772.789 ± 13.988` | `17.396 ± 0.098` | `35.214 ± 0.166` | `10.198 ± 0.034` | `2.031–2.038` |
| **ON** (`pr=128/128`) | `31.24–31.56 / 32` | `1768.373 ± 26.358` | `17.418 ± 0.149` | `35.272 ± 0.259` | `10.216 ± 0.047` | `2.033–2.039` |
| **Delta (ON vs. OFF)** | — | **`-0.25%`** | **`+0.13%`** | **`+0.16%`** | **`+0.18%`** | — |

* Mọi sai lệch $\le 0.25\%$ (thấp hơn rất nhiều ngưỡng `> 1%`) $\to$ bật cố định `--enable-per-request-metrics` (và `--per-request-spec-decode-metrics summary` với SpecDecode) ở mọi mức $B = 1..32$.

### 2.6. Mục 5 — Profiling `Nsight Systems` (`nsys 2026.2.1.210`, `BF16 + dspark K=7`, $B=1$, 40 bước decode)

| Chế độ | `total_step_ms` (40 bước) | Delta vs. `NO_NSYS` | `gpu_busy_ms` | `cpu_overhead_ms` | Phân tách `graphId` (`Target` / `Draft` / `Eager`) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **NO_NSYS** (`80 steps` Prom) | `16.038 ms` | — | — | — | — |
| **`nsys` `--cuda-graph-trace=graph`** | `16.152 ms` | **`+0.71%`** | `16.022 ms` | `0.131 ms` (`0.81%`) | `11.835` (`5803`) / `3.227` (`5947`) / `0.959` (`801` kernels) |
| **`nsys` `--cuda-graph-trace=node`** | `16.234 ms` | **`+1.22%`** (`+0.51%` vs. `graph`) | `16.051 ms` | `0.182 ms` (`1.12%`) | `11.904` (`5804`) / `3.237` (`5948`) / `0.958` (`801` kernels) |

* **Chốt chụp `node_only`:** Độ lệch `node` vs. `graph` chỉ `+0.51%` ($\ll 5\%$) $\to$ dùng 1 lượt chụp duy nhất `--cuda-graph-trace=node` qua [`profiling/run_nsys.sh`](../profiling/run_nsys.sh) và bóc tách tự động bằng [`profiling/parse_nsys_sqlite.py`](../profiling/parse_nsys_sqlite.py).
* **Kết quả chạy thực tế `parse_nsys_sqlite.py --inspect` trên `smoke_dspark_b1_node.sqlite` (`[102222125, 751565520]` ns, `n=6,151` mẫu metrics):**
  * *Phân rã bước decode (`step_breakdown.csv`):* `draft_ms = 3.2341 ms`, `verify_ms = 12.8171 ms`, `cpu_overhead_ms = 0.1824 ms`, `total_step_ms = 16.2336 ms` (`n_steps_measured = 40`, sai số tổng = `0.0000 ms`).
  * *Nút cổ chai phần cứng (`hw_bottleneck.csv`):* **`dram_bw_pct = 76.88%`** (`DRAM Read 75.89% + Write 0.99%`), **`sm_active_pct = 74.56%`**, **`tensor_core_pct = 24.62%`**, `GR Active = 99.36%`; phân bổ kernel: `gemm_ms = 14.5898 ms`, `attn_ms = 0.6164 ms`, `other_kernel_ms = 0.8450 ms` (xác nhận `Kernel2` `280x / 16.931 ms` là `cutlass_80_wmma_tensorop_bf16_s161616gemm` thuộc nhóm `[gemm]`).
* **Xác nhận kỹ thuật:** `CLOCK_MONOTONIC` nanosecond hoạt động chuẩn; NVTX `execute_context_*` đếm đúng `40` bước; bắt buộc lọc `GPU_METRICS` theo `WHERE timestamp BETWEEN t_start AND t_end` để cắt đệm rìa capture (chỉ số thô chưa lọc là `DRAM Read 63.41%`, `SMs Active 62.29%`, `Tensor Active 20.55%` trên `n=7,397` mẫu); `cudaProfilerStop()` gây nhịp flush `~9.5s` ở request cuối nên chỉ đọc step latency từ SQLite.

---

## 3. Bảng Sai khác giữa Proposal v3 và Thực tế `vllm 0.34.0` (Đồng bộ cho Cả Nhóm & Báo cáo ACL)

| Hạng mục | Ghi trong Proposal v3 | Thực tế đã chốt & kiểm chứng trên `vllm 0.34.0` |
| :--- | :--- | :--- |
| Cờ tắt Prefix Caching | `--no-enable-prefix-caching` | **`--disable-prefix-caching`** |
| Tải nhanh HuggingFace | `HF_HUB_ENABLE_HF_TRANSFER=1` | **`HF_XET_HIGH_PERFORMANCE=1`** (`huggingface-hub==2.5.0`) |
| Nạp `eagle3_qwen3_8b_ttt7` | `method="eagle3"` trực tiếp | **`method="deepspec_eagle3"`** qua plugin `vllm_deepspec_eagle3` (ánh xạ `+1` `target_layer_ids -> eagle_aux_hidden_state_layer_ids`) |
| Nạp `dflash_qwen3_8b_block7` | `method="dflash"` trực tiếp | **`method="dspark"`** (`config.json` dùng `Qwen3DSparkModel`, `markov_rank=0`) |
| Adaptive Verification DSpark trên SM80 | Bắt buộc `FLASH_ATTN` | **`--attention-backend TRITON_ATTN`** + Full CUDA Graph (cả `FLASH_ATTN` và `FLASHINFER` từ chối varlen decode CUDA graph) |
| Sweep $K$ cho DSpark `block7` | Chờ Lượt 0 test có nhận $K < 7$ không | **Xác nhận nhận $K=5$** $\to$ mở khóa sweep $K \in \{3, 5, 7\}$ ở Bước 2 Trục 1 |
| Thông số `RedHatAI` `W4A16` | GPTQ `gs=64` | **`group_size: 128`, `symmetric: false`, `actorder: "weight"`** (chạy đúng `MarlinLinearKernel`) |
| Công thức Prometheus `ss_tpot_ms` | `Δsum / Δcount` trên `inter_token_latency_seconds` | **`Δitl_sum / (Δgen_tok - Δttft_count) * 1000`** (`Δsum / Δcount` là `ss_step_ms`) |
| Chiến lược chụp `nsys` | Tách `graph` + `node` nếu lệch $> 5\%$ | **Chụp 1 lượt `node_only`** (lệch chỉ `+0.51%` $\ll 5\%$) |
| Chế độ `t06` với `--generation-config vllm` | `T=0.6, top_p=0.95` | Truyền tường minh **`temperature=0.6, top_p=0.95, top_k=0`** |

---

## 4. Điều kiện Đóng hoàn toàn Cổng Tuần 1 (Hạn Chủ nhật 06/12/2026)

* [x] **TV1:** Hoàn tất 100% Lượt 0 trên `MV-DZ-A100-01`; đóng khung `SCHEMA_CONTRACT.md`, `vllm_deepspec_eagle3`, `profiling/run_nsys.sh`, `profiling/parse_nsys_sqlite.py`, `docs/go_nogo_week1.md`.
* [ ] **Đồng bộ code & PR Tuần 1 vào `main`:**
  * **TV2:** Nộp `benchmarks/run_bench.py`, `metrics_scraper.py` (áp dụng công thức `ss_tpot_ms` đã vá + `ss_step_ms`), `build_longctx.py`.
  * **TV3:** Nộp `configs/serving/quant_check.py`, khung `demo_app/`, `README.md`, khung LaTeX ACL.
  * **TV4:** Nộp `data/frozen/` (đủ 5 tập `.jsonl` giữ `sample_id`) + `configs/prompts/`, `eval_nlp/math_eval/`, `eval_nlp/exact_match/`.
  * **TV5:** Nộp `eval_nlp/sum_eval/` (`rouge_vi.py`, `gemini_judge.py` dry-run 10–15 mẫu) & `eval_nlp/vn_analysis/`.
* **Sẵn sàng bước sang Tuần 2 (Lượt 1 GPU Lab):** Chạy **Pilot Thinking (50 câu Toán `vi_gsm8k`)** $\to$ chốt `enable_thinking` $\to$ chạy **Bước 1** (Full 550 mẫu $B=1, T=0$; 64 mẫu/tác vụ ở $B=8, T=0$ và $B=1, T=0.6, top\_p=0.95, top\_k=0$).
