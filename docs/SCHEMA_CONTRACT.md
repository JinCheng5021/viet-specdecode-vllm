# Data & Interface Schema Contract (`docs/SCHEMA_CONTRACT.md`)


Tài liệu này là **hợp đồng giao tiếp dữ liệu duy nhất** giữa các module trong repository. Mọi script đọc/ghi file ở `data/`, `results/`, `profiling/`, `eval_nlp/` và `analysis/` bắt buộc tuân thủ đúng tên file, tên cột, kiểu dữ liệu và quy ước khóa dưới đây.

---

## 0. Quy ước chung bắt buộc

1. **Mã hóa & định dạng file:**
   * Toàn bộ file text (`.jsonl`, `.csv`, `.yaml`, `.md`) dùng **UTF-8**, xuống dòng **LF (`\n`)**.
   * Văn bản tiếng Việt trong dataset và pipeline đánh giá phải chuẩn hóa **Unicode NFC** (`unicodedata.normalize("NFC", s)`).
   * File CSV dùng dấu phẩy (`,`), luôn có dòng header, giá trị thiếu ghi ô rỗng (`""`). Trong JSON/JSONL, giá trị thiếu ghi `null`.
2. **Chính sách lưu trữ & bàn giao output thô qua Git:**
   * Toàn bộ kết quả thô của mỗi lượt chạy GPU được nén gzip và lưu tại **`results/raw/{config_id}.jsonl.gz`** để **commit trực tiếp lên Git** (tổng dung lượng dự kiến $\approx 3\text{–}5$ MB cho cả dự án). Không gửi file dữ liệu qua chat/Google Drive để tránh lệch phiên bản.
   * Không commit file `.jsonl` thô chưa nén trong `results/raw/` và không commit file `.nsys-rep` / `.sqlite`.
3. **Tách dữ liệu sạch khỏi Prompt & Giữ nguyên `<think>`:**
   * `data/frozen/*.jsonl` chỉ lưu dữ liệu thô đã làm sạch, **không nhúng** system prompt hay thẻ chat template.
   * `benchmarks/run_bench.py` (TV2) chịu trách nhiệm lắp `messages` từ `configs/prompts/` và truyền `extra_body={"chat_template_kwargs": {"enable_thinking": ...}}`.
   * Server `vllm serve` khi chạy benchmark **TUYỆT ĐỐI KHÔNG bật `--reasoning-parser`** để toàn bộ nội dung sinh ra (kể cả thẻ `<think>...</think>` ở Pilot nếu có) nằm nguyên vẹn trong `output_text`, phục vụ chính xác việc đo Exact Match (Phần 3A) và kiểm soát lỗi cắt cụt.

---

## 1. Quy ước khóa chính `config_id` (8 đoạn cố định)

Mọi bảng tổng hợp, tên file raw và khóa join giữa TV1, TV2, TV4, TV5 đều dùng chung khóa chính **`config_id`** gồm đúng **8 đoạn nối nhau bằng dấu gạch dưới kép (`__`)**:

```text
{target_quant}__{drafter}__{k_mode}__b{batch}__ctx{ctx}__{cg}__t{temp}__{task}
```

### Bảng giá trị hợp lệ (Enum bắt buộc)

| Đoạn | Ý nghĩa | Giá trị hợp lệ |
| :--- | :--- | :--- |
| `target_quant` | Độ chính xác Target `Qwen3-8B` | `bf16`, `w4a16`, `w8a8` |
| `drafter` | Kiến trúc Drafter | `base` (Target-only), `small06b` (`Qwen3-0.6B`), `eagle3`, `dflash`, `dspark` |
| `k_mode` | Chế độ Speculative Depth | `k0` (chỉ dùng cho `base`), `k3`, `k5`, `k6`, `k7`, `k7triton` (DSpark Fixed-$K=7$ trên `--attention-backend TRITON_ATTN` để đối chiếu cặp với `adapt`), `adapt` (DSpark Adaptive Verification trên `TRITON_ATTN`) |
| `b{batch}` | Mức đồng thời (Batch Size $B$) | `b1`, `b2`, `b4`, `b8`, `b16`, `b32` |
| `ctx{ctx}` | Độ dài ngữ cảnh đầu vào | `ctxstd` (chuẩn tập dataset), `ctx1k`, `ctx4k`, `ctx8k`, `ctx16k` |
| `cg` | Chế độ CUDA Graph | `cg` (Full CUDA Graph), `eager` (`--enforce-eager`) |
| `t{temp}` | Chế độ Decoding / Sampling | `t0` (`temperature=0.0`), `t06` (`temperature=0.6, top_p=0.95, top_k=0` — truyền tường minh cùng `--generation-config vllm`) |
| `task` | Tác vụ / Mục đích chạy | `sum`, `math`, `math_en` (đối chứng 64 câu Global-MGSM tiếng Anh khớp `sample_id` với `global_mgsm_vi_sweep64.jsonl`), `pilot_math_think`, `pilot_math_nothink`, `longctx`, `prof` |

### Ví dụ `config_id` hợp lệ

* Bước 1 Baseline BF16, Tóm tắt, $B=1, T=0$: `bf16__base__k0__b1__ctxstd__cg__t0__sum`
* Bước 1 DSpark Fixed-$K$ ($K=6$), Toán, $B=8, T=0$: `bf16__dspark__k6__b8__ctxstd__cg__t0__math`
* Bước 1 EAGLE-3 Sampling ($T=0.6$), Tóm tắt, $B=1$: `bf16__eagle3__k5__b1__ctxstd__cg__t06__sum`
* Pilot Thinking (50 câu Toán): `bf16__dspark__k6__b1__ctxstd__cg__t0__pilot_math_think`
* Bước 2 Quantization W4A16 + DSpark Adaptive, Toán, $B=1$: `w4a16__dspark__adapt__b1__ctxstd__cg__t0__math`
* Bước 2 Eager Mode (Trục 3), EAGLE-3, Tóm tắt, $B=1$: `bf16__eagle3__k5__b1__ctxstd__eager__t0__sum`
* Bước 2 Context Sweep 16K (Trục 4), $B=4$: `bf16__dspark__k6__b4__ctx16k__cg__t0__longctx`
* Chụp trace `nsys` steady-state, W8A8 + EAGLE-3, $B=16$: `w8a8__eagle3__k5__b16__ctxstd__cg__t0__prof`

---

## 2. Manifest quản lý toàn bộ lượt chạy (`results/run_manifest.csv`)

* **Người tạo:** TV1 (tự động cập nhật sau mỗi lượt chạy trên lab)
* **Người đọc:** TV2, TV4, TV5

| Cột | Kiểu | Mô tả / Giá trị hợp lệ |
| :--- | :--- | :--- |
| `config_id` | `str` (PK) | Khóa chính 8 đoạn (duy nhất 1 dòng cho mỗi lượt chạy hợp lệ). |
| `step` | `str` | `pilot` \| `step1` \| `step2_batch_k` \| `step2_quant` \| `step2_cg` \| `step2_ctx` \| `step2_en_ctrl` \| `prof` |
| `task` | `str` | Khớp đoạn `task` trong `config_id`. |
| `dataset_scope` | `str` | `full` (300 sum / 250 math) \| `sweep64` (64 mẫu/tác vụ, lặp $2\times$ ở $B=32$) \| `pilot50` \| `longctx` \| `prof_synth` |
| `target_quant` | `str` | `bf16` \| `w4a16` \| `w8a8` |
| `target_model_id` | `str` | Repo HuggingFace đầy đủ của Target (ví dụ `Qwen/Qwen3-8B`). |
| `drafter` | `str` | `base` \| `small06b` \| `eagle3` \| `dflash` \| `dspark` |
| `draft_model_id` | `str` | Repo HuggingFace của Drafter (rỗng nếu `drafter == base`). |
| `k_mode` | `str` | `k0` \| `k3` \| `k5` \| `k6` \| `k7` \| `k7triton` \| `adapt` |
| `num_spec_tokens` | `int` | Số token draft truyền cho vLLM (`0` với `base`; trần $K_{\max}$ nếu `adapt`). |
| `batch_size` | `int` | `1, 2, 4, 8, 16, 32` |
| `context_len` | `str` | `std` \| `1k` \| `4k` \| `8k` \| `16k` |
| `cuda_graph` | `bool` | `true` \| `false` |
| `temperature` | `float` | `0.0` \| `0.6` |
| `top_p` | `float` | `1.0` (khi $T=0$) \| `0.95` (khi $T=0.6$; kèm `top_k=0` truyền tường minh với `--generation-config vllm`) |
| `enable_thinking` | `bool` | `true` \| `false` |
| `max_tokens` | `int` | `384` (sum), `1024` (math CoT), `2048` (pilot think), `128` (longctx/prof). |
| `ignore_eos` | `bool` | `false` (thực nghiệm chuẩn) \| `true` (longctx và prof). |
| `per_req_metrics_enabled` | `bool` | `true` (đã xác minh Lượt 0 Mục 4: overhead `< 0.25%` ở $B=32$, chốt bật xuyên suốt $B = 1..32$) \| `false` |
| `gpu_id` | `int` | `0`, `1`, `2`, hoặc `3`. |
| `cpu_mask` | `str` | `0-23` (GPU 0) hoặc `24-47` (GPU 1–3). |
| `vllm_version` | `str` | Phiên bản vLLM thực tế (ví dụ `0.34.0`). |
| `raw_path` | `str` | Đường dẫn tương đối tới file `.jsonl.gz` (rỗng nếu `step == prof`). |
| `status` | `str` | `ok` \| `failed` |
| `run_timestamp_utc` | `str` | ISO-8601 UTC (ví dụ `2026-12-08T02:15:00Z`). |

### Quy tắc tái sử dụng dữ liệu $B = 1, T = 0$ cho đồ thị Sweep Bước 2

* Các cấu hình đã chạy **`dataset_scope == full`** ở $B = 1, T = 0$ (`BF16` ở Bước 1; `W4A16/W8A8 + Best Drafter` ở Bước 2) sẽ **KHÔNG chạy lặp lại** một lượt `sweep64` riêng trên GPU.
* Khi vẽ các biểu đồ sweep đối chiếu $B = 1$ với $B \in \{2, 4, 8, 16, 32\}$, script tổng hợp của TV2 sẽ lọc đúng 64 mẫu có **`in_sweep64 == true`** từ file `full` (vì ở $B = 1$, các request hoàn toàn độc lập nhau).

---

## 3. Schema Dataset đầu vào đóng băng (`data/frozen/*.jsonl`)

* **Người tạo:** TV4 (tập chuẩn + sweep64 + pilot50) và TV2 (`longctx` qua `benchmarks/build_longctx.py`)
* **Người đọc:** TV1, TV2, TV4, TV5

### Danh sách file bắt buộc trong `data/frozen/`

| File | Quy mô | Người tạo | Ràng buộc bất biến (Invariants) |
| :--- | :---: | :---: | :--- |
| `xlsum_vi_300.jsonl` | 300 dòng | TV4 | Phân tầng theo độ dài bài gốc (`seed=42`); đúng 64 dòng có `in_sweep64: true`. |
| `global_mgsm_vi_250.jsonl` | 250 dòng | TV4 | Toàn bộ tập test `vi`; đúng 64 dòng có `in_sweep64: true`. |
| `xlsum_vi_sweep64.jsonl` | 64 dòng | TV4 | Bản sao chính xác 64 dòng `in_sweep64: true` từ `xlsum_vi_300.jsonl`, **giữ nguyên 100% `sample_id`**. |
| `global_mgsm_vi_sweep64.jsonl` | 64 dòng | TV4 | Bản sao chính xác 64 dòng `in_sweep64: true` từ `global_mgsm_vi_250.jsonl`, **giữ nguyên 100% `sample_id`**. |
| `global_mgsm_en_sweep64.jsonl` | 64 dòng | TV1 | Từ `CohereLabs/global-mgsm` (config `en`), giữ nguyên 100% `sample_id`, `orig_id`, `ground_truth_num` của `global_mgsm_vi_sweep64.jsonl`; `task: "math_en"`. |
| `pilot_vigsm8k_50.jsonl` | 50 dòng | TV4 | Lấy từ `hllj/vi_gsm8k`, đã lọc trùng 0% giao với `global_mgsm_vi_250.jsonl`. |
| `longctx_xlsum_1k.jsonl` | 24 dòng | TV2 | Ghép bài từ `xlsum` (`vi`) ngoài 300 mẫu chính; độ dài prompt $\in [950, 1050]$ token `Qwen3-8B`. |
| `longctx_xlsum_4k.jsonl` | 24 dòng | TV2 | Tương tự; độ dài prompt $\in [3900, 4100]$ token. |
| `longctx_xlsum_8k.jsonl` | 24 dòng | TV2 | Tương tự; độ dài prompt $\in [7800, 8200]$ token. |
| `longctx_xlsum_16k.jsonl` | 16 dòng | TV2 | Tương tự; độ dài prompt $\in [15600, 16200]$ token. |

### 3.1. Schema cho Tóm tắt (`xlsum_vi_300.jsonl`, `xlsum_vi_sweep64.jsonl`)

```json
{
  "sample_id": "xlsum_0001",
  "task": "sum",
  "in_sweep64": true,
  "length_bin": "medium",
  "title": "Tiêu đề bài báo gốc",
  "source_text": "Toàn bộ nội dung bài báo tiếng Việt đã chuẩn hóa NFC...",
  "reference_summary": "Bản tóm tắt tham chiếu từ XL-Sum...",
  "source_char_len": 2450,
  "source_token_len": 612,
  "orig_id": "vietnamese-12345678"
}
```
*(Ghi chú: Giữ đầy đủ `source_text` là bắt buộc để TV5 tính n-gram overlap và truyền vào Gemini Judge đánh giá Faithfulness.)*

### 3.2. Schema cho Giải toán (`global_mgsm_vi_250.jsonl`, `global_mgsm_vi_sweep64.jsonl`, `pilot_vigsm8k_50.jsonl`)

```json
{
  "sample_id": "mgsm_0001",
  "task": "math",
  "in_sweep64": true,
  "length_bin": "short",
  "question": "Nội dung bài toán tiếng Việt đã chuẩn hóa NFC...",
  "ground_truth_num": "42",
  "reference_solution": null,
  "question_token_len": 78,
  "orig_id": "0"
}
```
*(Với `pilot_vigsm8k_50.jsonl`: dùng `sample_id` dạng `pilot_0001`..`pilot_0050`, `task: "pilot_math"`, `in_sweep64: false`. `ground_truth_num` luôn là chuỗi số đã chuẩn hóa dạng chuẩn quốc tế không có dấu phẩy phân tách hàng nghìn, ví dụ `"1250"` hoặc `"3.5"`.)*

### 3.3. Schema cho Context Length Sweep (`longctx_xlsum_{1k,4k,8k,16k}.jsonl`)

```json
{
  "sample_id": "longctx_4k_0001",
  "task": "longctx",
  "in_sweep64": false,
  "target_ctx_bucket": "4k",
  "source_text": "Văn bản ghép nối nhiều bài báo XL-Sum ngoài tập 300...",
  "prompt_token_len": 4018,
  "source_orig_ids": ["vietnamese-9001", "vietnamese-9002", "vietnamese-9003"]
}
```

---

## 4. Schema Output thô của Benchmark (`results/raw/{config_id}.jsonl.gz`)

* **Người tạo:** TV2 (viết `benchmarks/run_bench.py`) / TV1 (chạy trên máy lab)
* **Người đọc:** TV2, TV4, TV5

Mỗi dòng là một JSON object đại diện cho **một request hoàn chỉnh** gửi tới `/v1/chat/completions` (`stream=False`, `n=1`).

### Quy tắc khóa chống trùng ở $B = 32$ & Cơ chế Resume

* Khi `dataset_scope == sweep64` và $B = 32$, tập 64 mẫu được lặp 2 vòng (`repeat_idx = 0, 1` $\to$ 128 request).
* **Khóa duy nhất trong file raw là `req_uid = "{sample_id}__r{repeat_idx}"`** (ví dụ `xlsum_0001__r0`, `xlsum_0001__r1`).
* `run_bench.py` bắt buộc kiểm tra resume theo `req_uid` (tuyệt đối không deduplicate theo `sample_id`). Các script đánh giá NLP (TV4, TV5) chỉ chạy trên lượt $B = 1$ (nơi mọi dòng có `repeat_idx == 0`).

### Schema chi tiết 1 dòng trong `results/raw/{config_id}.jsonl.gz`

```json
{
  "req_uid": "xlsum_0001__r0",
  "sample_id": "xlsum_0001",
  "repeat_idx": 0,
  "in_sweep64": true,
  "config_id": "bf16__dspark__k6__b1__ctxstd__cg__t0__sum",
  "task": "sum",
  "output_text": "Bản tóm tắt nguyên văn mô hình sinh ra...",
  "output_token_ids": [151644, 8948, 198],
  "token_id_source": "vllm_api",
  "finish_reason": "stop",
  "prompt_tokens": 654,
  "completion_tokens": 112,
  "http_status": 200,
  "error_msg": null,
  "client_send_ts": 1765160100.123,
  "client_recv_ts": 1765160101.456,
  "client_e2e_ms": 1333.0,
  "in_steady_window": true,
  "ttft_ms": 48.2,
  "tpot_ms": 11.45,
  "queue_time_ms": 1.1,
  "generation_time_ms": 1270.95,
  "num_drafts": 28,
  "num_draft_tokens": 168,
  "num_accepted_tokens": 84,
  "mean_acceptance_length": 4.0,
  "acceptance_rate": 0.5
}
```

### Lưu ý ánh xạ kỹ thuật (cố định ở Lượt 0)

1. **`output_token_ids` & `token_id_source` (đã xác minh PASS trên `vllm 0.34.0`):** Truyền `extra_body={"return_token_ids": True}` (không bật `logprobs` để né lỗi #51303 của DSpark).
   * vLLM trả về danh sách token ID hợp lệ tại `choices[0]["token_ids"]`: điền vào `output_token_ids` và đặt `token_id_source = "vllm_api"`.
   * Nếu thiếu/null ở request lỗi: đặt `output_token_ids = null` và `token_id_source = "none"` (TV4 tự fallback sang retokenize bằng tokenizer `Qwen/Qwen3-8B` với `add_special_tokens=False`).
2. **Ánh xạ chính xác các trường `response["metrics"]` trên `vllm 0.34.0` khi bật `--enable-per-request-metrics --per-request-spec-decode-metrics summary`:**
   * Timing cấp request (`serving.py:84-90`): `metrics["time_to_first_token_ms"]` $\to$ `ttft_ms`; `metrics["mean_itl_ms"]` $\to$ `tpot_ms` *(công thức `(last_token_ts - first_token_ts) / (num_generation_tokens - 1) * 1000`, chính xác là ms/token dưới cả SpecDecode)*; `metrics["queue_time_ms"]` $\to$ `queue_time_ms`; `metrics["generation_time_ms"]` $\to$ `generation_time_ms`.
   * Speculative decoding (`metrics["speculative_decoding"]`, `stats.py:410-418`): `num_spec_steps` $\to$ `num_drafts`; `num_draft_tokens` $\to$ `num_draft_tokens`; `num_accepted_draft_tokens` $\to$ `num_accepted_tokens`; `mean_acceptance_length` $\to$ `mean_acceptance_length`; `draft_acceptance_rate` $\to$ `acceptance_rate`.
   * Với cấu hình `drafter == base`, 5 trường spec-decode có giá trị `null`.
   * Đã xác minh ở Lượt 0 Mục 4 (`BF16 + dspark K=7`, $B=32$, lặp 3 lượt): overhead chỉ `-0.25%` throughput / `+0.13%` TPOT (`< 1%`), nên **chốt bật `--enable-per-request-metrics` xuyên suốt mọi mức $B = 1..32$**. Nếu một run sau này chủ động tắt cờ này (`per_req_metrics_enabled = false`), toàn bộ các trường timing/spec-decode phía server được ghi `null` và số liệu tốc độ/$\tau$/$\alpha$ lấy từ `results/system_summary.csv` (Prometheus).

---

## 5. Bảng tổng hợp hiệu năng hệ thống (`results/system_summary.csv`)

* **Người tạo:** TV2 (viết `benchmarks/metrics_scraper.py` + `run_bench.py`) / TV1 (chạy trên lab)
* **Người đọc:** TV2 (vẽ biểu đồ Bước 1, Bước 2 và trục X của Đường biên Pareto)

Mỗi dòng tương ứng với **1 `config_id`**. Để loại bỏ pha xả đuôi mà không dính *length bias*, toàn bộ nhóm cột `ss_*` được tính từ hiệu số snapshot Prometheus `/metrics` giữa đúng 2 mốc:
* **$t_1$:** Sau warm-up và toàn bộ $B$ slot đang chạy đồng thời.
* **$t_2$:** Đúng lúc client vừa đẩy request thứ $N$ vào server (hàng đợi pending phía client vừa về $0$).

> **Ràng buộc cứng cho `metrics_scraper.py` (đã xác minh mã nguồn `vllm 0.34.0`):**
> * Các tên metric Prometheus chuẩn trên `vllm 0.34.0`: `vllm:inter_token_latency_seconds_sum`/`_count`, `vllm:generation_tokens_total`, `vllm:time_to_first_token_seconds_sum`/`_count`, `vllm:spec_decode_num_drafts_total`, `vllm:spec_decode_num_draft_tokens_total`, `vllm:spec_decode_num_accepted_tokens_total`, `vllm:num_requests_running`.
> * **BẪY DƯỚI SPECDECODE (`stats.py:559-560`):** `vllm:inter_token_latency_seconds` chỉ `append(itl)` **1 lần mỗi bước decode** dù bước đó sinh $\tau$ token. Do đó $\Delta\text{sum} / \Delta\text{count}$ là **thời gian mỗi bước (`ms/step` $\approx \tau \times \text{TPOT}$)** chứ không phải `ms/token`. **`ss_tpot_ms` BẮT BUỘC phải chia cho số token pha decode** $\Delta\texttt{vllm:generation\_tokens\_total} - \Delta\texttt{vllm:time\_to\_first\_token\_seconds\_count}$ (tuyệt đối không chia cho `_count`).
> * **KHÔNG** dùng các metric chỉ ghi nhận lúc request kết thúc (như `vllm:e2e_request_latency_seconds`, `vllm:request_time_per_output_token_seconds`) cho cửa sổ $[t_1, t_2]$.

| Nhóm | Cột | Kiểu | Mô tả |
| :--- | :--- | :---: | :--- |
| **Định danh** | `config_id` | `str` (PK) | Khóa join với `run_manifest.csv`. |
| | `dataset_scope` | `str` | `full` \| `sweep64` \| `pilot50` \| `longctx` |
| | `n_requests_total` | `int` | Tổng số request gửi đi (không tính warm-up). |
| | `n_requests_ok` | `int` | Số request có `http_status == 200`. |
| **Steady-State $[t_1, t_2]$ (Prometheus)** | `t1_utc` | `str` | Mốc bắt đầu cửa sổ steady-state (ISO-8601). |
| | `t2_utc` | `str` | Mốc kết thúc cửa sổ steady-state (ISO-8601). |
| | `ss_duration_s` | `float` | $t_2 - t_1$ tính bằng giây. |
| | `mean_running_batch` | `float` | Trung bình $B_{\text{eff}}$ từ poll `vllm:num_requests_running` mỗi 1 giây trong $[t_1, t_2]$. |
| | `ss_valid` | `bool` | `true` nếu $B = 1$ hoặc $B_{\text{eff}} \ge 0.9 \times B$; nếu `false` phải cảnh báo. |
| | `ss_ttft_ms` | `float` | $\Delta(\texttt{vllm:time\_to\_first\_token\_seconds\_sum}) / \Delta(\texttt{vllm:time\_to\_first\_token\_seconds\_count}) \times 1000$ (ms). |
| | `ss_tpot_ms` | `float` | **Chỉ số TPOT chính cho $B \ge 2$ (ms/token):** $\Delta(\texttt{vllm:inter\_token\_latency\_seconds\_sum}) / (\Delta(\texttt{vllm:generation\_tokens\_total}) - \Delta(\texttt{vllm:time\_to\_first\_token\_seconds\_count})) \times 1000$ (đồng nhất đại số với `mean_itl_ms` cho cả Baseline và SpecDecode; tuyệt đối không chia cho `_count`). |
| | `ss_step_ms` | `float` | Mean Decode Step Latency trong $[t_1, t_2]$: $\Delta(\texttt{vllm:inter\_token\_latency\_seconds\_sum}) / \Delta(\texttt{vllm:inter\_token\_latency\_seconds\_count}) \times 1000$ (ms/step; dùng đối chiếu với `total_step_ms` của `nsys`). |
| | `ss_throughput_tok_s` | `float` | $\Delta(\texttt{vllm:generation\_tokens\_total}) / (t_2 - t_1)$ (tokens/s). |
| | `ss_mean_acceptance_len` | `float` | $1.0 + \Delta(\texttt{vllm:spec\_decode\_num\_accepted\_tokens\_total}) / \Delta(\texttt{vllm:spec\_decode\_num\_drafts\_total})$ ($\tau$, `""` với `base`). |
| | `ss_acceptance_rate` | `float` | $\Delta(\texttt{vllm:spec\_decode\_num\_accepted\_tokens\_total}) / \Delta(\texttt{vllm:spec\_decode\_num\_draft\_tokens\_total})$ ($\alpha \in [0, 1]$, `""` với `base`). |
| **Per-Request (từ `.jsonl.gz`)** | `pr_ttft_mean_ms` | `float` | Mean TTFT cấp request (rỗng nếu tắt per-request metrics). |
| | `pr_ttft_p50_ms` | `float` | Trung vị TTFT cấp request (ms). |
| | `pr_ttft_p95_ms` | `float` | Phân vị 95 TTFT cấp request (ms). |
| | `pr_tpot_mean_ms` | `float` | **Chỉ số TPOT chính cho $B = 1$** (ms/token). |
| | `pr_tpot_p50_ms` | `float` | Trung vị TPOT cấp request (ms/token). |
| | `pr_tpot_p95_ms` | `float` | Phân vị 95 TPOT cấp request (ms/token). |
| | `pr_queue_mean_ms` | `float` | Mean Queue Time cấp request (ms). |
| | `pr_tau_mean` | `float` | Mean $\tau$ cấp request (`""` với `base` hoặc khi tắt per-request). |
| | `pr_alpha_mean` | `float` | Mean $\alpha$ cấp request (`""` với `base` hoặc khi tắt per-request). |
| **Đối chiếu Speedup** | `baseline_config_id` | `str` | `config_id` của Target-only Baseline cùng `(target_quant, batch, ctx, cg, temp, task)`. |
| | `actual_speedup` | `float` | $\text{TPOT}_{\text{base}} / \text{TPOT}_{\text{spec}}$ (`1.0` cho Baseline; tính trên `pr_tpot_mean_ms` ở $B=1$ và `ss_tpot_ms` ở $B \ge 2$). |

---

## 6. Schema Profiling `Nsight Systems` (`profiling/*.csv`)

* **Người tạo:** TV1 (xuất từ `profiling/parse_nsys_sqlite.py` và kiểm chứng trên GUI)
* **Người đọc:** TV2 (vẽ biểu đồ phân rã thời gian bước decode và nút cổ chai phần cứng; TV2 **không** đọc `.nsys-rep`)

Hai file CSV này được thiết kế **tự khép kín** (mang sẵn các cột định cấu hình) vì workload profiling dùng `task == prof` (`ignore_eos=True, max_tokens=128`), không phải join cưỡng bức với các run `sum`/`math`.

### 6.1. `profiling/step_breakdown.csv` (Phân rã Draft vs. Verify vs. CPU Idle)

```text
config_id,target_quant,drafter,k_mode,batch_size,context_len,cuda_graph,trace_mode,draft_ms,verify_ms,cpu_overhead_ms,total_step_ms,n_steps_measured
```

* `trace_mode`: `graph_only` \| `node_only` \| `split_graph_node` *(dùng `split_graph_node` khi Lượt 0 phát hiện độ lệch `node` vs. `graph` $> 5\%$, trong đó `total_step_ms` & `cpu_overhead_ms` lấy từ `graph`, còn tỷ lệ `draft_ms` / `verify_ms` lấy từ `node` và quy chiếu về thời gian GPU thực của `graph`)*.
* `draft_ms`: `0.0` với `drafter == base`.
* Ràng buộc kiểm tra: $|\text{draft\_ms} + \text{verify\_ms} + \text{cpu\_overhead\_ms} - \text{total\_step\_ms}| < 0.05\text{ ms}$.

### 6.2. `profiling/hw_bottleneck.csv` (Hardware Metrics & GEMM vs. Attention)

```text
config_id,target_quant,drafter,k_mode,batch_size,context_len,cuda_graph,trace_mode,dram_bw_pct,sm_active_pct,tensor_core_pct,gemm_ms,attn_ms,other_kernel_ms
```

* Đơn vị: `dram_bw_pct`, `sm_active_pct`, `tensor_core_pct` theo thang phần trăm `0.0` đến `100.0` (trích từ `--gpu-metrics-devices=cuda-visible` trong cửa sổ decode ổn định).
* `gemm_ms`, `attn_ms`, `other_kernel_ms`: thời gian GPU trung bình mỗi bước decode (ms) cho nhóm kernel GEMM/Linear (BF16, Marlin, CUTLASS INT8), Attention (`FLASH_ATTN`), và các kernel còn lại (RMSNorm, RoPE, sampling/verification).

---

## 7. Schema Đánh giá NLP & Quy tắc khóa nguồn Bước 3 (`results/eval/`)

### 7.1. Khóa nguồn dữ liệu đánh giá (Chống chấm nhầm & đốt nhầm quota)

1. **Phần 3A — Kiểm chứng bảo toàn Lossless (TV4):**
   * *Target BF16 (Full 550 mẫu, $B=1, T=0$):* So sánh lần lượt 4 Drafter (`small06b`, `eagle3`, `dflash`, `dspark`) với mốc tham chiếu **`bf16__base__k0__b1__ctxstd__cg__t0__{sum|math}`**.
   * *Đối chiếu Quantization (64 mẫu/tác vụ = 128 mẫu tổng, $B=1, T=0$):* Lọc 64 dòng `in_sweep64 == true` từ file Full của **`w4a16/w8a8 + Best Drafter`** và join trực tiếp theo **`sample_id`** với file `sweep64` của **`w4a16/w8a8 Target-only`** (`drafter == base`).
2. **Phần 3B — Đánh giá Chất lượng Toán, ROUGE & 900 mẫu Gemini Judge (TV4 & TV5):**
   * Khóa cứng đúng **3 cấu hình** (Full 300 Tóm tắt + Full 250 Toán, $B=1, T=0$):
     1. **`bf16__base__k0__b1__ctxstd__cg__t0__{sum|math}`** *(Gold Baseline — điểm chất lượng của `BF16 + Best Drafter` trên Đường biên Pareto được thừa hưởng trực tiếp từ mốc này sau khi Phần 3A xác nhận lossless, không chạy thêm 300 request Gemini Judge)*.
     2. **`w4a16__{best_drafter}__{best_k}__b1__ctxstd__cg__t0__{sum|math}`**
     3. **`w8a8__{best_drafter}__{best_k}__b1__ctxstd__cg__t0__{sum|math}`**

### 7.2. Phần 3A — Exact Match (`results/eval/exact_match_summary.csv`, TV4)

* **Quy tắc lấy chuỗi token ID:** Nếu cả 2 file (`spec` và `ref`) đều có `output_token_ids != null`, so sánh trực tiếp 2 mảng ID và ghi `token_id_source = "vllm_api"`. Ngược lại, dùng tokenizer `Qwen/Qwen3-8B` (`add_special_tokens=False`) trên `output_text` và ghi `token_id_source = "retokenized"`.

```text
spec_config_id,ref_config_id,task,target_quant,drafter,n_samples,token_id_source,seq_exact_match_pct,token_match_pct,mean_first_div_pos,median_first_div_pos
```
*(Ghi chú: `mean_first_div_pos` và `median_first_div_pos` tính trên tập các mẫu có xảy ra sai khác; nếu 100% mẫu khớp tuyệt đối thì để ô rỗng.)*

### 7.3. Phần 3B — Giải toán (`results/eval/math_eval_summary.csv`, TV4)

* Ngoài bảng tổng hợp CSV, TV4 xuất file chi tiết từng mẫu `results/eval/math_eval_per_sample.jsonl` (mỗi dòng gồm `config_id`, `sample_id`, `pred_num`, `ground_truth_num`, `is_correct`, `has_cjk`, `has_rep_loop`, `is_truncated`).

```text
config_id,target_quant,drafter,n_samples,pass_at_1_pct,cjk_leakage_pct,repetition_loop_pct,truncation_pct,mean_completion_tokens
```
* Định nghĩa bắt buộc:
  * `has_cjk`: chuỗi `output_text` chứa ít nhất 1 ký tự khớp regex `[\u4e00-\u9fff]`.
  * `has_rep_loop`: có chuỗi 8-gram từ/token lặp liên tiếp $\ge 3$ lần trong `output_text`.
  * `is_truncated`: `finish_reason == "length"`.

### 7.4. Phần 3B — ROUGE Tóm tắt (`results/eval/sum_rouge_summary.csv`, TV5)

* **Chuẩn tách đơn vị tiếng Việt bắt buộc (không dùng thư viện tách từ ngoài như `underthesea`/`pyvi` để đảm bảo tái lập 100%):**
  1. Chuẩn hóa Unicode NFC $\to$ chuyển chữ thường (`lower()`) $\to$ thay mọi dấu câu bằng khoảng trắng $\to$ tách theo khoảng trắng thành chuỗi **âm tiết tiếng Việt**.
  2. Tính ROUGE-1, ROUGE-2, ROUGE-L (F1, thang `0.0` đến `100.0`) trên chuỗi âm tiết đó.

```text
config_id,target_quant,drafter,n_samples,rouge1_f1,rouge2_f1,rougel_f1,truncation_pct,mean_completion_tokens
```

### 7.5. Phần 3B — Gemini Judge (`results/eval/gemini_judge_raw.jsonl` & `sum_judge_summary.csv`, TV5)

* **Cấu hình API bắt buộc:** Model `gemini-3.5-flash-lite`, `temperature=0.0`, rate limit tối đa **12 RPM**, chạy chia 2 ngày (450 request/ngày $\times 2 = 900$ request), bật **Structured Outputs (JSON Schema)** và exponential backoff khi gặp HTTP `429`/`5xx`.
* **Schema JSON Structured Output yêu cầu Gemini trả về:**
  ```json
  {
    "type": "object",
    "properties": {
      "faithfulness": { "type": "integer", "minimum": 1, "maximum": 5 },
      "coverage": { "type": "integer", "minimum": 1, "maximum": 5 },
      "naturalness": { "type": "integer", "minimum": 1, "maximum": 5 },
      "brief_rationale": { "type": "string", "description": "Nhận xét ngắn gọn tối đa 25 từ tiếng Việt nêu rõ lỗi chính nếu có." }
    },
    "required": ["faithfulness", "coverage", "naturalness", "brief_rationale"]
  }
  ```
* **File checkpoint từng mẫu (`results/eval/gemini_judge_raw.jsonl`):** Dùng khóa **`judge_uid = "{config_id}__{sample_id}"`** để resume an toàn sau mỗi request.
  ```json
  {
    "judge_uid": "w4a16__dspark__adapt__b1__ctxstd__cg__t0__sum__xlsum_0001",
    "config_id": "w4a16__dspark__adapt__b1__ctxstd__cg__t0__sum",
    "sample_id": "xlsum_0001",
    "judge_model": "gemini-3.5-flash-lite",
    "faithfulness": 5,
    "coverage": 4,
    "naturalness": 5,
    "brief_rationale": "Trung thực với bài báo, giữ đủ 3 ý chính, câu văn tiếng Việt tự nhiên.",
    "judged_at_utc": "2026-12-18T09:12:04Z"
  }
  ```
* **File tổng hợp cho TV2 vẽ Đường biên Pareto (`results/eval/sum_judge_summary.csv`):**
  ```text
  config_id,target_quant,drafter,n_samples,faithfulness_mean,coverage_mean,naturalness_mean,overall_mean
  ```
  *(Với `overall_mean = (faithfulness_mean + coverage_mean + naturalness_mean) / 3.0`.)*

### 7.6. Phân tích Ngôn ngữ tiếng Việt Bước 1 (`eval_nlp/vn_analysis/`, TV5)

1. **`results/eval/vn_fertility_summary.csv`:**
   ```text
   dataset,segment_type,n_samples,total_words_or_syllables,total_qwen3_tokens,fertility,multi_subword_ratio_pct
   ```
   *(Trong đó `segment_type` phân biệt `vi_text`, `math_expr_digits`, `overall`.)*
2. **`results/eval/vn_tau_correlation.csv`** *(tính trên Bước 1 Full 550 mẫu, $B=1, T=0$, join trực tiếp từ `mean_acceptance_length` cấp request trong `.jsonl.gz`)*:
   ```text
   config_id,task,drafter,feature_name,n_samples,spearman_rho,spearman_p,pearson_r,q1_tau_mean,q2_tau_mean,q3_tau_mean,q4_tau_mean
   ```
   * Các giá trị `feature_name` chuẩn:
     * `sum`: `ngram_overlap_2`, `extractive_density`, `source_token_len`, `vn_subword_frag_ratio`
     * `math`: `numeric_symbol_token_ratio`, `output_token_len`, `vn_subword_frag_ratio`

---

## 8. Checklist kiểm thử bắt buộc trước khi mở Pull Request

Mọi thành viên phải tự kiểm tra các điều kiện sau trước khi merge vào `main`:

* **TV1:** `run_manifest.csv` không trùng `config_id`; mọi dòng `status == ok` có file `raw_path` tồn tại và đọc được bằng `gzip`; 2 file `profiling/*.csv` thỏa mãn tổng `draft_ms + verify_ms + cpu_overhead_ms == total_step_ms` (sai số $< 0.05$ ms).
* **TV2:** `run_bench.py` resume chính xác theo `req_uid` khi test lặp 2 vòng ($B=32$); `metrics_scraper.py` chỉ lấy Prometheus metric cấp step/token trong $[t_1, t_2]$, tính `ss_tpot_ms` bằng $\Delta\text{itl\_sum} / (\Delta\text{gen\_tok} - \Delta\text{ttft\_count}) \times 1000$ (tuyệt đối không chia cho $\Delta\text{itl\_count}$) và xuất đủ cột `system_summary.csv` (bao gồm `ss_step_ms`); biểu đồ Bước 2 lọc đúng `in_sweep64 == true` cho các run `full` ở $B=1$.
* **TV3:** `quant_check.py` xác minh `lm_head` nằm trong danh sách ignore/BF16; `demo_app/` chạy độc lập được với mock server mà không cần GPU.
* **TV4:** `set(sweep64.sample_id)` là tập con tuyệt đối của `set(full.sample_id)`; 0 mẫu trùng giữa `pilot_vigsm8k_50.jsonl` và `global_mgsm_vi_250.jsonl`; mọi văn bản đã chuẩn hóa Unicode NFC; `exact_match/` chạy pass cả nhánh `vllm_api` lẫn nhánh fallback `retokenized`.
* **TV5:** `rouge_vi.py` không import thư viện tách từ ngoài; `gemini_judge.py` pass dry-run 10 mẫu với JSON Schema, rate limit $\le 12$ RPM và resume đúng theo `judge_uid`.