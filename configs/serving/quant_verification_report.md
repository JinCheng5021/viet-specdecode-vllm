# Báo cáo Kiểm chứng Checkpoint Quantization & Cấu hình vLLM (Tuần 1)

* **Người thực hiện:** Quang (TV3)
* **Người nhận bàn giao:** Thành (TV1 — phục vụ Lượt 0 Smoke-test trên `1x NVIDIA A100-PCIE-40GB`, SM80)
* **Script kiểm chứng:** `configs/serving/quant_check.py` (kiểm tra trực tiếp `config.json` trên HuggingFace)

---

## 1. Bảng kết quả kiểm chứng Metadata (9 Checkpoints)

| Role | Alias | Repo ID | Dtype | Quant Method | Scheme (Group) | vLLM Flag | `lm_head` Ignored | Status | Ghi chú |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :---: | :---: | :--- |
| target | `bf16` | `Qwen/Qwen3-8B` | `bfloat16` | `none` | `16-bit (native)` | `--dtype bfloat16` | N/A (native) | **PASS** | Bản gốc không nén |
| target | `w4a16` | `RedHatAI/Qwen3-8B-quantized.w4a16` | `bfloat16` | `compressed-tensors` | `W4A16 (g=128)` | `--quantization compressed-tensors` | Yes | **PASS** | `lm_head` nằm trong `ignore` (BF16) |
| target | `awq` | `Qwen/Qwen3-8B-AWQ` | `float16` | `awq` | `W4A16 (g=128)` | `--quantization awq_marlin` | **NO** | **FAIL** | Thiếu `lm_head` trong `ignore`/`modules_to_not_convert` & dùng `float16` |
| target | `w8a8` | `nytopop/Qwen3-8B.w8a8` | `bfloat16` | `compressed-tensors` | `W8A8` | `--quantization compressed-tensors` | Yes | **PASS** | `lm_head` nằm trong `ignore` (BF16) |
| target | `w8a8_alt` | `ramblingpolymath/Qwen3-8B-W8A8` | `bfloat16` | `compressed-tensors` | `W8A8` | `--quantization compressed-tensors` | Yes | **PASS** | `lm_head` nằm trong `ignore` (BF16) |
| drafter | `small06b` | `Qwen/Qwen3-0.6B` | `bfloat16` | `none` | `16-bit (native)` | `--dtype bfloat16` | N/A (native) | **PASS** | Giữ nguyên BF16 |
| drafter | `eagle3` | `deepseek-ai/eagle3_qwen3_8b_ttt7` | `bfloat16` | `none` | `16-bit (native)` | `--dtype bfloat16` | N/A (native) | **PASS** | Giữ nguyên BF16 |
| drafter | `dflash` | `deepseek-ai/dflash_qwen3_8b_block7` | `bfloat16` | `none` | `16-bit (native)` | `--dtype bfloat16` | N/A (native) | **PASS** | Giữ nguyên BF16 |
| drafter | `dspark` | `deepseek-ai/dspark_qwen3_8b_block7` | `bfloat16` | `none` | `16-bit (native)` | `--dtype bfloat16` | N/A (native) | **PASS** | Giữ nguyên BF16 |

---

## 2. Kết luận Go / No-Go cho từng ứng viên Quantization

1. **Nhóm W4A16:**
   * **Chọn chính (`GO`):** `RedHatAI/Qwen3-8B-quantized.w4a16` — Dùng chuẩn `compressed-tensors` (`W4A16`, `group_size=128`), `torch_dtype=bfloat16` đồng bộ với bản gốc & 4 Drafter, giữ nguyên `lm_head` ở BF16. Trên A100, vLLM sẽ chạy nhân **Marlin W4A16**.
   * **Loại (`NO-GO`):** `Qwen/Qwen3-8B-AWQ` — Không giữ `lm_head` trong danh sách bỏ qua (`ignore`/`modules_to_not_convert`) và dùng `float16` (lệch dtype với baseline `bfloat16` và 4 Drafter `bfloat16`).
2. **Nhóm W8A8:**
   * **Cả 2 bản đều đạt (`GO`):** `nytopop/Qwen3-8B.w8a8` (ưu tiên chính) và `ramblingpolymath/Qwen3-8B-W8A8` (dự phòng). Cả hai đều dùng `compressed-tensors` (`W8A8`), `bfloat16`, và giữ `lm_head` trong `ignore` (BF16). Trên A100 (SM80), vLLM sẽ khai thác nhân **INT8 Tensor Core (CUTLASS)**.

---

## 3. Bộ cờ `vllm serve` khuyến nghị cho Lượt 0 Smoke-test

* **Target BF16 (Baseline):**
  ```bash
  vllm serve Qwen/Qwen3-8B --dtype bfloat16
  ```
* **Target W4A16 (Marlin):**
  ```bash
  vllm serve RedHatAI/Qwen3-8B-quantized.w4a16 --dtype bfloat16 --quantization compressed-tensors
  ```
* **Target W8A8 (INT8 Tensor Core):**
  ```bash
  vllm serve nytopop/Qwen3-8B.w8a8 --dtype bfloat16 --quantization compressed-tensors
  ```

### Lưu ý bắt buộc khi ghép với Speculative Decoding ở Lượt 0
1. **Không bật `--reasoning-parser`:** Theo `docs/SCHEMA_CONTRACT.md` Mục 0, tuyệt đối không truyền `--reasoning-parser` để giữ nguyên văn thẻ `<think>...</think>` trong `output_text` phục vụ kiểm chứng Exact Match.
2. **Kiểm tra log kernel & Attention:** Xác nhận log vLLM dùng `FLASH_ATTN` (không rơi về Triton), `Marlin` cho W4A16 và `INT8` (CUTLASS) cho W8A8.
3. **Độ sâu khối Drafter:** Hai checkpoint `dflash_qwen3_8b_block7` và `dspark_qwen3_8b_block7` có kích thước khối tối đa là `7` (`num_speculative_tokens <= 7`).
