# Báo cáo Tuần 1 — Tín (TV4)

* **Nhánh làm việc:** `ttins`
* **Thời gian:** Tuần 1 (01/12/2026 – 06/12/2026)
* **Vai trò:** Dataset Freeze, Prompting, Math Eval (Phần 3B) & Lossless Exact Match (Phần 3A)

---

## 1. Công việc đã hoàn thành

### 1.1. PR 1 — Đóng băng 5 tập dữ liệu tiếng Việt & Bộ Prompt chuẩn *(đã merge vào `main` tại commit `a55cc57`)*
1. **Bộ Prompt tiếng Việt chuẩn (`configs/prompts/`, commit `c74bc7b`):**
   * Hoàn thiện 4 template YAML: `summarization.yaml` (tóm tắt 3–5 câu, `enable_thinking: false`), `longctx_summarization.yaml` (cho bài đo ngữ cảnh dài 1K–16K của TV2), `math_cot.yaml` (`enable_thinking: false`, yêu cầu CoT tiếng Việt từng bước) và `math_thinking.yaml` (`enable_thinking: true`, dùng cho Pilot 50 câu).
   * Chuẩn hóa dòng đáp án cuối ở cả hai prompt toán thành `Đáp án cuối cùng: <số>` (`answer_prefix`), giúp trích xuất tự động ổn định và hạn chế trộn ngôn ngữ.
2. **Script xây dựng & kiểm chứng dữ liệu tái lập (`data/scripts/`, commit `05725d1`):**
   * `data/scripts/build_datasets.py`: Tải, làm sạch Unicode NFC, kiểm tra lỗi dấu gạch dưới tách từ, lọc trùng giữa `vi_gsm8k` và `global-mgsm`, chia tầng theo độ dài token `Qwen/Qwen3-8B` với `seed=42`.
   * `data/scripts/validate_frozen.py`: Tự động kiểm chứng toàn bộ ràng buộc bất biến trong `docs/SCHEMA_CONTRACT.md` §3 và §8.
3. **Đóng băng 5 tập dữ liệu chuẩn (`data/frozen/`, commit `cf03a7f`):**
   * `xlsum_vi_300.jsonl` (300 mẫu phân tầng) và `xlsum_vi_sweep64.jsonl` (64 mẫu sao chép chính xác `in_sweep64: true`, giữ nguyên `sample_id`).
   * `global_mgsm_vi_250.jsonl` (trọn bộ 250 mẫu) và `global_mgsm_vi_sweep64.jsonl` (64 mẫu phân tầng `in_sweep64: true`, giữ nguyên `sample_id`).
   * `pilot_vigsm8k_50.jsonl` (50 mẫu pilot từ `hllj/vi_gsm8k`, lọc trùng 0% giao với `global_mgsm_vi_250.jsonl`).
4. **Unit test PR 1 (`tests/test_pr1_data_prompts.py`, commit `e97d71c`):** 13 test kiểm tra bất biến dữ liệu, cân bằng phân tầng `sweep64`, render prompt, chuẩn hóa số và NFC.

### 1.2. PR 2 — Bộ chấm Toán (3B), Exact Match cấp token (3A) & Báo cáo Tuần 1 *(trên nhánh `ttins` đồng bộ từ `main` `2cdb71b`)*
1. **Bộ chấm tự động Giải toán (`eval_nlp/math_eval/math_eval.py` — `SCHEMA_CONTRACT.md` §7.3):**
   * Loại bỏ block `<think>...</think>` (kể cả trường hợp bị cắt cụt chưa kịp đóng `</think>`) trước khi trích xuất đáp án cuối.
   * Trích xuất số theo thứ tự ưu tiên: `Đáp án cuối cùng:` → `####` → `\boxed{...}` → `Đáp án:`/`Kết quả:` → số cuối cùng; chuẩn hóa cả định dạng số tiếng Việt (`1.200.000`, `70.000`, `12,5`, `1.250,5`) lẫn quốc tế (`1,250.5`, `3.5`, `0.125`, số âm `−7,5`, đơn vị) và so sánh chính xác bằng `Decimal`.
   * Tự động phát hiện 3 nhóm lỗi trên toàn văn `output_text`/record: `has_cjk` (`[\u4e00-\u9fff]`), `has_rep_loop` (chuỗi n-gram độ dài ≥ 8 lặp liên tiếp ≥ 3 lần, chạy $O(N)$ theo chỉ mục 8-gram) và `is_truncated` (`finish_reason == "length"`).
   * CLI đọc `results/raw/{config_id}.jsonl.gz` (chỉ lọc `repeat_idx == 0`) + dataset đóng băng → xuất `results/eval/math_eval_per_sample.jsonl` và `results/eval/math_eval_summary.csv` (đúng 9 cột chuẩn, UTF-8, LF).
2. **Bộ đo Exact Match cấp token (`eval_nlp/exact_match/exact_match.py` — `SCHEMA_CONTRACT.md` §7.2):**
   * So sánh cấp token giữa cặp file `spec` và `ref` (`.jsonl.gz`), hỗ trợ cờ `--sweep64-only` (`in_sweep64 == true`, join chặt theo `sample_id`) cho bài đối chiếu Quantization 64 mẫu/tác vụ.
   * Hỗ trợ đầy đủ 2 nhánh theo `SCHEMA_CONTRACT.md` §7.2: dùng trực tiếp `output_token_ids` (`token_id_source = "vllm_api"`) khi cả 2 file có đủ token ID, và tự động fallback sang tokenizer `Qwen/Qwen3-8B` với `add_special_tokens=False` (`token_id_source = "retokenized"`), có hỗ trợ inject tokenizer cho test offline.
   * Xuất `results/eval/exact_match_summary.csv` (đúng 11 cột chuẩn, UTF-8, LF; để ô rỗng `""` ở `mean_first_div_pos` và `median_first_div_pos` khi khớp tuyệt đối 100%).
3. **Bộ Unit Test (`tests/test_math_eval.py`, `tests/test_exact_match.py`):**
   * 46 test cho `math_eval` và 7 test cho `exact_match` (bao gồm bài kiểm thử tích hợp trên tokenizer `Qwen/Qwen3-8B` thật trong cache cục bộ).

---

## 2. Bằng chứng kiểm chứng kỹ thuật

### 2.1. Kiểm chứng 5 tập dữ liệu đóng băng & 4 prompt (`validate_frozen.py`)
```text
$ .\.venv\Scripts\python.exe data/scripts/validate_frozen.py
{
  "counts": {
    "xlsum_vi_300": 300,
    "xlsum_vi_sweep64": 64,
    "global_mgsm_vi_250": 250,
    "global_mgsm_vi_sweep64": 64,
    "pilot_vigsm8k_50": 50
  },
  "overlap_stats": {
    "max_char_4gram_jaccard": 0.20863309352517986,
    "max_word_jaccard": 0.38461538461538464
  },
  "prompts_validated": [
    "summarization.yaml",
    "longctx_summarization.yaml",
    "math_cot.yaml",
    "math_thinking.yaml"
  ]
}
ALL VALIDATION CHECKS PASSED.
```

### 2.2. Kết quả chạy toàn bộ Unit & Integration Tests (`pytest -v`)
```text
$ .\.venv\Scripts\pytest.exe -v
tests/test_exact_match.py     —  7 passed (nhánh vllm_api, retokenized mock & Qwen3-8B thật,
                                           lệch 1 token giữa câu, lệch độ dài, sweep64-only, CSV 11 cột)
tests/test_math_eval.py       — 46 passed (số Việt/quốc tế, thập phân 3.5/0.125, số âm, <think>,
                                           CJK, lặp 8-gram >= 3x, truncation, repeat_idx=0, CSV 9 cột)
tests/test_pr1_data_prompts.py — 13 passed (bất biến 5 tập frozen, phân tầng sweep64, prompt YAML, NFC)
============================= 66 passed in 10.24s =============================
```

### 2.3. Kiểm tra Lint, Encoding (UTF-8 / LF / Unicode NFC) & Checklist TV4 (§8)
* `.\.venv\Scripts\ruff.exe check data/scripts eval_nlp tests`: **All checks passed!**
* Kiểm tra định dạng 19/19 file TV4 (`configs/prompts/*.yaml`, `data/frozen/*.jsonl`, `data/scripts/*.py`, `eval_nlp/**/*.py`, `tests/*.py`): **0 CRLF, 0 Non-NFC** (thuần UTF-8, LF `\n`, Unicode NFC).
* **Checklist TV4 (`docs/SCHEMA_CONTRACT.md` §8):**
  * [x] `set(sweep64.sample_id)` là tập con tuyệt đối của `set(full.sample_id)` và giữ nguyên `sample_id`.
  * [x] 0 mẫu trùng giữa `pilot_vigsm8k_50.jsonl` và `global_mgsm_vi_250.jsonl`.
  * [x] Toàn bộ văn bản tiếng Việt và file JSONL/CSV/YAML chuẩn hóa Unicode NFC, UTF-8, LF.
  * [x] `eval_nlp/exact_match/` chạy pass đầy đủ cả nhánh `vllm_api` lẫn nhánh fallback `retokenized`.

---

## 3. Vấn đề gặp phải & Cách xử lý

1. **Treo kết nối `hf_xet` trên Windows khi tải tài nguyên từ HuggingFace Hub:**
   * *Xử lý:* Đặt mặc định `os.environ.setdefault("HF_HUB_DISABLE_XET", "1")` trong `data/scripts/build_datasets.py` và `eval_nlp/exact_match/exact_match.py`, giúp tải và nạp tokenizer `Qwen/Qwen3-8B` ổn định trên Windows.
2. **`datasets 5.2.0` từ chối loading script cũ của `csebuetnlp/xlsum`:**
   * *Xử lý:* Đọc trực tiếp file Parquet chính thức từ nhánh chuyển đổi của HuggingFace (`hf://datasets/csebuetnlp/xlsum@refs/convert/parquet/vietnamese/test/0000.parquet`), giữ nguyên 100% tính tái lập với `seed=42`.
3. **Trùng lặp dạng diễn đạt lại (paraphrase) giữa `hllj/vi_gsm8k` và `CohereLabs/global-mgsm`:**
   * *Nguyên nhân:* Hai tập có nhiều bài toán cùng nguồn GSM8K nhưng được dịch tiếng Việt khác từ ngữ nên so khớp chuỗi tuyệt đối không lọc hết.
   * *Xử lý:* Áp dụng bộ lọc trùng đa tầng (chuẩn hóa văn bản + char 4-gram Jaccard + word Jaccard + chữ ký tập số trong đề), đưa độ tương đồng lớn nhất xuống `max_char_4gram_jaccard = 0.2086` và `max_word_jaccard = 0.3846`.
4. **Khác biệt đường dẫn thư mục prompt giữa `w1.md` (`data/prompts/`) và `SCHEMA_CONTRACT.md` §0.3 (`configs/prompts/`):**
   * *Xử lý:* Chốt dùng `configs/prompts/` theo văn bản hợp đồng duy nhất `docs/SCHEMA_CONTRACT.md` để đồng bộ trực tiếp với `benchmarks/run_bench.py` của TV2.
5. **Nhập nhằng dấu chấm (`.`) và dấu phẩy (`,`) giữa định dạng số tiếng Việt và quốc tế:**
   * *Xử lý:* Thiết kế bộ chuẩn hóa trong `normalize_number()` phân tách rõ các mẫu có cả hai dấu (`1.250,5` vs `1,250.5`), nhiều dấu phân cách hàng nghìn (`1.200.000` vs `1,200,000`), dấu phân cách đơn hàng nghìn (`70.000`, `1.200`) và số thập phân (`3.5`, `12,5`, `0.125`, `0,125`), tránh làm hỏng số thập phân khi quy về `Decimal`.
6. **Lỗi TLS `schannel` (`SEC_E_UNTRUSTED_ROOT`) khi `git fetch` trên Windows:**
   * *Xử lý:* Dùng `git -c http.sslBackend=openssl fetch origin` để xác thực chuẩn qua CA bundle của Git OpenSSL và đồng bộ sạch `main`/`ttins` trước khi hoàn thiện PR 2.

---

## 4. Tài liệu / Paper đã đọc

* **XL-Sum:** *Large-Scale Multilingual Abstractive Summarization for 44 Languages* — Hasan et al. (Findings of ACL-IJCNLP 2021, arXiv:2106.13822).
* **MGSM:** *Language Models are Multilingual Chain-of-Thought Reasoners* — Shi et al. (ICLR 2023, arXiv:2210.03057).
* **Chain-of-Thought:** *Chain-of-Thought Prompting Elicits Reasoning in Large Language Models* — Wei et al. (NeurIPS 2022, arXiv:2201.11903).
* **Tài liệu dự án:** `docs/SCHEMA_CONTRACT.md` và biên bản chốt Lượt 0 `docs/go_nogo_week1.md`.
* **5 điểm rút ra áp dụng trực tiếp:**
  1. Dữ liệu `XL-Sum` tiếng Việt từ BBC có độ dài bài báo phân tán rộng → bắt buộc chọn mẫu phân tầng theo 3 phân vị độ dài token (`short`/`medium`/`long`) để tập 300 mẫu và tập con `sweep64` đại diện đều cho cả bài ngắn lẫn bài dài.
  2. `MGSM` cho thấy prompt Chain-of-Thought viết bằng chính ngôn ngữ đích (tiếng Việt) cải thiện rõ rệt khả năng suy luận đa ngôn ngữ so với zero-shot trực tiếp, đồng thời cần câu lệnh rõ ràng ngăn hiện tượng trộn chữ Hán/Anh ở các mô hình họ Qwen.
  3. Chuẩn hóa dòng kết luận tường minh (`Đáp án cuối cùng: <số>`) kết hợp tách block `<think>...</think>` trước khi parse giúp giảm thiểu tối đa lỗi chấm nhầm các con số trung gian trong chuỗi suy luận dài.
  4. Theo kết quả Lượt 0 (`docs/go_nogo_week1.md`), `vllm 0.34.0` trả về `choices[0]["token_ids"]` ổn định với `return_token_ids=True` → nhánh chính `vllm_api` sẽ so sánh chính xác 100% token ID sinh ra trên GPU, trong khi nhánh `retokenized` đóng vai trò dự phòng an toàn nếu request thiếu token ID.
  5. Do sai số dấu phẩy động không giao hoán trên GPU khi batching/verify song song, việc ghi nhận thêm `first_div_pos` (mean/median vị trí lệch đầu tiên) bên cạnh `seq_exact_match_pct` là cần thiết để đánh giá mức độ bảo toàn thực tế của từng Drafter ở Phần 3A.

---

## 5. Kế hoạch Tuần 2

* Mở Pull Request 2 nhánh `ttins` → `main` hoàn tất toàn bộ đầu ra Tuần 1 của TV4.
* Tiếp nhận file `results/raw/*.jsonl.gz` từ **Lượt 1 (Pilot Thinking 50 câu `pilot_vigsm8k_50` và Bước 1 Full 550 mẫu)** do TV1 chạy trên GPU A100.
* Chạy `eval_nlp/math_eval` trên kết quả Pilot (`pilot_math_think` vs `pilot_math_nothink`) để đối chiếu Pass@1, tỷ lệ cắt cụt (`truncation_pct`), CJK leakage và lặp vòng, phối hợp TV1 chốt chế độ `enable_thinking` cho Bước 1.
* Chạy `eval_nlp/exact_match` (Phần 3A) cho 4 Drafter BF16 (`small06b`, `eagle3`, `dflash`, `dspark`) so với `bf16__base`, xuất `results/eval/exact_match_summary.csv` và phân tích sơ bộ các mẫu có sai khác token (nếu phát sinh).
* Soạn bản nháp phần *Datasets, Prompting & Evaluation Setup* cho mục `03_methodology.tex` trong khung LaTeX ACL.
