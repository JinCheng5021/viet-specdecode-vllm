# Báo cáo Tuần 1 — Quang (TV3)

* **Nhánh làm việc:** `quang`
* **Thời gian:** Tuần 1 (01/12/2026 – 06/12/2026)
* **Vai trò:** Quantization Prep, Demo Skeleton & Repo Packaging

---

## 1. Công việc đã hoàn thành

1. **Kiểm chứng các checkpoint Quantization & Drafter (`configs/serving/`):**
   * Xây dựng script `configs/serving/quant_check.py` tự động tải `config.json` từ HuggingFace để kiểm tra `torch_dtype`, `quant_method`, `group_size`, trạng thái `ignore=["lm_head"]` và ánh xạ cờ khởi chạy `vllm serve`.
   * Xuất báo cáo bàn giao `configs/serving/quant_verification_report.md` cho Thành trước Lượt 0 Smoke-test.
2. **Xây dựng bộ khung Web Demo chạy độc lập không cần GPU (`demo_app/`):**
   * `demo_app/mock_server.py`: Server giả lập chuẩn OpenAI API (SSE streaming + `/health` + `/metrics` Prometheus) chạy đồng thời 2 cổng `8001` (Baseline) và `8002` (Optimized Speculative Decoding).
   * `demo_app/app.py`: Giao diện Streamlit gồm **Tab 1** (stream song song 2 cột + đồng hồ chỉ số thời gian thực `tokens/s`, `TPOT`, `TTFT`, `Speedup (×)`, `Mean Acceptance Length τ`) và **Tab 2** (Dashboard tự động nạp biểu đồ `.png` từ `results/figures/` và bảng CSV từ `results/`).
   * `demo_app/README.md`: Hướng dẫn cài đặt và chạy demo độc lập bằng `uv`.
3. **Khởi tạo `README.md` dự án & Khung LaTeX ACL (`paper/acl_en/`, `paper/acl_vi/`):**
   * Hoàn thiện `README.md` ở thư mục gốc với mục tiêu 3 bước, bảng phân công 5 thành viên, cây thư mục repo và hướng dẫn `uv`.
   * Dựng khung LaTeX chuẩn ACL chia module 6 section cho cả bản tiếng Anh (`paper/acl_en/`) và bản tiếng Việt XeLaTeX (`paper/acl_vi/`), kèm `custom.bib` (10 trích dẫn) và bản nháp hoàn chỉnh `paper/acl_en/sections/02_related_work.tex`.

---

## 2. Bằng chứng kiểm chứng kỹ thuật

### 2.1. Kết quả chạy `python configs/serving/quant_check.py` (9 Checkpoints)
```text
| Role    | Alias    | Repo ID                             | Dtype    | Quant Method       | Scheme (Group) | vLLM Flag                         | lm_head Ignored | Status |
| target  | bf16     | Qwen/Qwen3-8B                       | bfloat16 | none               | 16-bit (native)| --dtype bfloat16                  | N/A (native)    | PASS   |
| target  | w4a16    | RedHatAI/Qwen3-8B-quantized.w4a16 | bfloat16 | compressed-tensors | W4A16 (g=128)  | --quantization compressed-tensors | Yes             | PASS   |
| target  | awq      | Qwen/Qwen3-8B-AWQ                   | float16  | awq                | W4A16 (g=128)  | --quantization awq_marlin         | NO              | FAIL   |
| target  | w8a8     | nytopop/Qwen3-8B.w8a8               | bfloat16 | compressed-tensors | W8A8           | --quantization compressed-tensors | Yes             | PASS   |
| target  | w8a8_alt | ramblingpolymath/Qwen3-8B-W8A8      | bfloat16 | compressed-tensors | W8A8           | --quantization compressed-tensors | Yes             | PASS   |
| drafter | small06b | Qwen/Qwen3-0.6B                     | bfloat16 | none               | 16-bit (native)| --dtype bfloat16                  | N/A (native)    | PASS   |
| drafter | eagle3   | deepseek-ai/eagle3_qwen3_8b_ttt7    | bfloat16 | none               | 16-bit (native)| --dtype bfloat16                  | N/A (native)    | PASS   |
| drafter | dflash   | deepseek-ai/dflash_qwen3_8b_block7  | bfloat16 | none               | 16-bit (native)| --dtype bfloat16                  | N/A (native)    | PASS   |
| drafter | dspark   | deepseek-ai/dspark_qwen3_8b_block7  | bfloat16 | none               | 16-bit (native)| --dtype bfloat16                  | N/A (native)    | PASS   |
```

### 2.2. Kết quả test End-to-End `demo_app/mock_server.py` (Streaming SSE + `/health` + `/metrics`)
```text
HEALTH 18001 {'status': 'ok', 'mode': 'baseline', 'model': 'Qwen/Qwen3-8B'}
HEALTH 18002 {'status': 'ok', 'mode': 'optimized', 'model': 'Qwen/Qwen3-8B (SpecDecode)'}
BASELINE: tokens=86, ttft=185.0ms, tps=29.2 tok/s
OPTIMIZED: tokens=86, ttft=124.7ms, tps=73.5 tok/s, speedup=2.52x, tau=4.30
```

### 2.3. Kiểm tra Lint, Encoding & Cấu trúc LaTeX
* `ruff check --no-cache configs/serving/quant_check.py demo_app/mock_server.py demo_app/app.py`: **All checks passed!**
* Kiểm tra định dạng: toàn bộ file mới đều thuần **UTF-8**, xuống dòng **LF (`\n`, 0 CRLF)** và chuẩn hóa **Unicode NFC** đúng theo `docs/SCHEMA_CONTRACT.md`.
* Kiểm tra cấu trúc LaTeX (`paper/acl_en/`, `paper/acl_vi/`): `BIB_KEYS: 10`, `MISSING_INPUT: []`, `MISSING_BIB: []`, `BAD_BRACES: []` (máy cá nhân chưa cài `pdflatex`/`xelatex`, sẽ biên dịch trực tiếp trên Overleaf cùng `acl.sty`).

---

## 3. Vấn đề gặp phải & Cách xử lý

1. **`Qwen/Qwen3-8B-AWQ` không đạt chuẩn kiểm tra `lm_head`:** Phát hiện qua `quant_check.py` rằng bản AWQ này không liệt kê `lm_head` trong danh sách bỏ qua quant và sử dụng `float16` (lệch `bfloat16` so với Target gốc và 4 Drafter). Đã ghi rõ khuyến nghị **NO-GO** trong `quant_verification_report.md` và chọn `RedHatAI/Qwen3-8B-quantized.w4a16` (`compressed-tensors`, `g=128`, `bfloat16`) làm bản W4A16 chính.
2. **Lỗi ngắt kết nối TLS (`[WinError 10054]`) khi `urllib` gọi HuggingFace trên Windows:** Đã bổ sung cơ chế retry và tự động fallback sang `curl` trong `quant_check.py`, giúp script chạy ổn định 9/9 checkpoint trong một lần chạy.
3. **Chưa có trình biên dịch TeX cục bộ (`pdflatex`/`xelatex`) trên máy cá nhân:** Đã viết script rà soát toàn bộ `\input`, key trích dẫn `\citep`/`\citet` và cân bằng ngoặc `{}` cho toàn bộ 14 file `.tex`/`.bib`; khi có `acl.sty` nhóm chỉ cần tải lên Overleaf là biên dịch sạch.

---

## 4. Tài liệu / Paper đã đọc

* **GPTQ** (Frantar et al., ICLR 2023) & **SmoothQuant** (Xiao et al., ICML 2023).
* **Fast Inference from Transformers via Speculative Decoding** (Leviathan et al., ICML 2023).
* **EAGLE-3** (Li et al., NeurIPS 2025), **DFlash** (Chen et al., ICML 2026), **DSpark** (Cheng et al., 2026) và tài liệu **vLLM Quantization / Speculative Decoding**.
* **Các điểm rút ra áp dụng trực tiếp:**
  1. W4A16 (GPTQ) giảm băng thông đọc VRAM mạnh ở vùng memory-bound (batch nhỏ), nhưng vì Target nhanh lên nên dư địa tăng tốc thêm từ Speculative Decoding sẽ thu hẹp lại.
  2. W8A8 (SmoothQuant) giải quyết outlier ở activation để tận dụng nhân INT8 Tensor Core trên A100 khi batch lớn (compute-bound).
  3. Cả 4 thế hệ Drafter giải quyết lần lượt 3 nút cổ chai: độc lập → dùng hidden states (EAGLE-3) → sinh song song cả khối (DFlash) → liên kết nội khối & tự điều chỉnh độ sâu Adaptive (DSpark).
  4. Checkpoint `dflash_qwen3_8b_block7` và `dspark_qwen3_8b_block7` giới hạn kích thước khối ở `7` (`num_speculative_tokens <= 7`).
  5. Việc giữ nguyên `lm_head` ở BF16 là điều kiện bắt buộc để bảo toàn phân phối xác suất đầu ra trước bước Rejection Sampling.

---

## 5. Kế hoạch Tuần 2

* Rà soát và tinh chỉnh phần `02_related_work.tex` theo góp ý của nhóm sau khi có kết quả Lượt 0.
* Cập nhật mẫu câu chuẩn từ tập dữ liệu đóng băng của Tín (`data/frozen/`) vào `demo_app/app.py`.
* Mở Pull Request nhánh `quang` → `main` đúng hạn cuối tuần.
