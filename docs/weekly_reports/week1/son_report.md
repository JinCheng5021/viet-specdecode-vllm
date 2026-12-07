# Báo cáo Tuần 1 — Sơn (TV2)

* **Nhánh làm việc:** `son`
* **Thời gian:** Tuần 1 (01/12/2026 – 06/12/2026)
* **Vai trò:** Async Benchmark Client, Metrics Scraper & Long-Context Builder

---

## 1. Công việc đã hoàn thành

1. **Bộ thu thập & tổng hợp metric hệ thống (`benchmarks/metrics_scraper.py`):**
   * Xây dựng parser đọc Prometheus `/metrics` từ `vllm 0.34.0` và `SteadyStateMonitor` poll `vllm:num_requests_running` mỗi 1 giây trong cửa sổ steady-state $[t_1, t_2]$.
   * Áp dụng chính xác công thức `ss_tpot_ms` đã vá theo `docs/SCHEMA_CONTRACT.md` §5 (chia cho số token pha decode $\Delta\texttt{generation\_tokens\_total} - \Delta\texttt{time\_to\_first\_token\_seconds\_count}$, không chia cho `inter_token_latency_seconds_count`), kèm cột `ss_step_ms` ($\Delta\text{itl\_sum}/\Delta\text{itl\_count}\times 1000$).
   * Tổng hợp chỉ số cấp request (`pr_ttft_*`, `pr_tpot_*`, `pr_queue_mean_ms`, `pr_tau_mean`, `pr_alpha_mean`) từ `results/raw/{config_id}.jsonl.gz`, upsert vào `results/system_summary.csv` và tự động tính `actual_speedup` theo đúng quy tắc ($B=1$ dùng `pr_tpot_mean_ms`, $B \ge 2$ dùng `ss_tpot_ms`).

2. **Client Benchmark bất đồng bộ (`benchmarks/run_bench.py`):**
   * Tách dữ liệu sạch từ `data/frozen/*.jsonl` và lắp `messages` từ `configs/prompts/*.yaml` (`summarization.yaml`, `longctx_summarization.yaml`, `math_cot.yaml`, `math_thinking.yaml`).
   * Gửi request bất đồng bộ qua `httpx.AsyncClient` với mức đồng thời $B \in \{1, 2, 4, 8, 16, 32\}$, truyền tường minh `return_token_ids=True`, `chat_template_kwargs={"enable_thinking": ...}`, và `temperature=0.6, top_p=0.95, top_k=0` cho chế độ `t06`.
   * Hỗ trợ lặp 2 vòng (`repeat_idx = 0, 1`) cho `sweep64` ở $B=32$ (128 request) và cơ chế **resume an toàn theo `req_uid`** (`{sample_id}__r{repeat_idx}`), ghi nguyên tử ra `results/raw/{config_id}.jsonl.gz` (UTF-8, LF).

3. **Script tạo tập Long-Context (`benchmarks/build_longctx.py`):**
   * Tải `csebuetnlp/xlsum` (`vietnamese`), loại bỏ toàn bộ `orig_id` đã có trong `data/frozen/xlsum_vi_300.jsonl` để chống rò rỉ dữ liệu.
   * Chuẩn hóa Unicode NFC và ghép nối các bài báo khớp chính xác 4 ngưỡng token `Qwen/Qwen3-8B`: `1k` (24 mẫu, $[950, 1050]$), `4k` (24 mẫu, $[3900, 4100]$), `8k` (24 mẫu, $[7800, 8200]$), `16k` (16 mẫu, $[15600, 16200]$), xuất ra `data/frozen/longctx_xlsum_{1k,4k,8k,16k}.jsonl`.

4. **Bộ kiểm thử tự động (`tests/test_tv2_benchmarks.py`):**
   * Kiểm thử công thức Prometheus `ss_tpot_ms` / `ss_step_ms`, `actual_speedup`, logic lặp $B=32$ & payload `t06`, chạy end-to-end `run_bench.py` kèm resume theo `req_uid` với mock HTTP server, và logic đóng gói/loại trùng của `build_longctx.py`.

---

## 2. Bằng chứng kiểm chứng kỹ thuật

* **Pytest (`tests/test_tv2_benchmarks.py`):** **5/5 passed (`4.61s`)** trên Python 3.12.13 (`.venv`, `--extra bench --extra dev`):
  * `test_prometheus_parse_and_ss_tpot_formula` — `PASSED`
  * `test_upsert_system_summary_and_speedup` — `PASSED`
  * `test_expand_work_items_b32_repeat_and_payload` — `PASSED`
  * `test_run_bench_end_to_end_and_resume_b32` — `PASSED`
  * `test_build_longctx_packing_and_exclusion` — `PASSED`
* **Ruff lint (`.venv\Scripts\ruff.exe check benchmarks/ tests/test_tv2_benchmarks.py`):** **All checks passed!**
* **Định dạng file:** Toàn bộ 6 file mới đều thuần **UTF-8**, xuống dòng **LF (`\n`)**, chuẩn hóa **Unicode NFC** đúng `docs/SCHEMA_CONTRACT.md`.

---

## 3. Kế hoạch Tuần 2

* Phối hợp với TV1 (Thành) chạy `benchmarks/run_bench.py` cho Pilot Thinking, Bước 1 và Bước 2 trên `MV-DZ-A100-01`.
* Sinh 4 tập `data/frozen/longctx_xlsum_{1k,4k,8k,16k}.jsonl` bằng `benchmarks/build_longctx.py` trên máy lab có sẵn cache `Qwen/Qwen3-8B`.
* Xây dựng các script vẽ biểu đồ Bước 1, Bước 2 (lọc `in_sweep64 == true` cho `B=1`), profiling `nsys`, và Pareto frontier trong `analysis/`.
