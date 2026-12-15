# Báo cáo Tuần 2 — Quang (TV3)

- **Nhánh:** `quang` (đã đồng bộ `origin/main` ở commit `6b1cc6a`)
- **Thời gian:** Tuần 2 (07/12/2026 – 13/12/2026)

---

## 1. Công việc đã hoàn thành

- **Sửa lỗi tương thích Qwen3-8B và hoàn thiện `demo_app/`:**
  - Tách phần load dữ liệu/prompt và tạo payload sang `demo_app/client.py` để code gọn và chạy `pytest` được ngay cả trên máy chưa cài Streamlit.
  - Truyền tường minh `chat_template_kwargs: {"enable_thinking": false}` trong payload gửi cả 2 cột streaming ở Tab 1, tránh việc Qwen3-8B tự sinh khối `<think>...</think>` khi nối vào vLLM thật.
  - Nạp trực tiếp mẫu câu từ tập đóng băng `data/frozen/xlsum_vi_sweep64.jsonl` & `global_mgsm_vi_sweep64.jsonl` cùng template chuẩn trong `configs/prompts/summarization.yaml` & `math_cot.yaml`, bổ sung đủ 6 chỉ số hiển thị thời gian thực (`TTFT`, `TPOT`, `tokens/s`, `Tổng thời gian`, `Speedup`, `τ`).
  - Cập nhật Tab 2 đọc tự động biểu đồ `.png` ở cả `analysis/system_plots/` lẫn `results/figures/` và bảng CSV từ `results/` (hiển thị luôn 2 bảng `vn_fertility_summary.csv`, `vn_token_length_stats.csv` của Hoàng), không bị crash khi biểu đồ Bước 2/3 chưa có.
  - Cập nhật `demo_app/mock_server.py` mô phỏng đúng hành vi mặc định bật thinking của Qwen3-8B nếu client quên tắt, và thêm `tests/test_tv3_demo.py`.
- **Đồng bộ `README.md`:** Cập nhật đúng cây thư mục thực tế toàn repo sau khi cả 5 thành viên gộp code Tuần 1 (`plugins/vllm_deepspec_eagle3/`, `profiling/`, `benchmarks/`, `eval_nlp/`, `analysis/system_plots/`, `tests/`, `docs/go_nogo_week1.md`).
- **Hoàn thiện bản nháp `Background & Related Work` (`paper/acl_en/sections/02_related_work.tex` + `paper/acl_en/custom.bib`):** Viết hoàn chỉnh ~1 trang chuẩn ACL (~630 từ + bảng phân loại 4 thế hệ Drafter), phủ đủ 3 trục: tiến hóa 4 Drafter (`Small Draft → EAGLE-3 → DFlash → DSpark & Adaptive Verification`), Quantization trên A100 (`W4A16 Marlin`, `W8A8 INT8` và lý do bắt buộc giữ `lm_head` ở BF16), và đặc thù tiếng Việt + hạ tầng `vLLM`.

---

## 2. Bằng chứng kiểm chứng kỹ thuật

### 2.1. Chạy unit & integration test `demo_app` (`pytest`)
```text
tests/test_tv3_demo.py::test_build_payload_disables_thinking_by_default PASSED [ 25%]
tests/test_tv3_demo.py::test_load_frozen_samples_and_prompts PASSED             [ 50%]
tests/test_tv3_demo.py::test_dashboard_collectors_safe_on_missing_plots PASSED  [ 75%]
tests/test_tv3_demo.py::test_mock_server_streaming_and_no_think_block PASSED    [100%]
4 passed in 3.30s
```
- Xác nhận cả 2 cột streaming nhận `chat_template_kwargs: {"enable_thinking": false}`, không xuất hiện `<think>`, cột Optimized nhanh hơn Baseline trên mock server và đọc được `τ` từ Prometheus `/metrics`.

### 2.2. Kiểm tra Lint, Encoding & Citation LaTeX
- `ruff check --no-cache demo_app/client.py demo_app/mock_server.py demo_app/app.py tests/test_tv3_demo.py configs/serving/quant_check.py`: **All checks passed!**
- Kiểm tra định dạng file: 100% **UTF-8**, xuống dòng **LF (`\n`, 0 CRLF)** và chuẩn **Unicode NFC**.
- Kiểm tra `paper/acl_en/` & `paper/acl_en/custom.bib`: `BIB_TOTAL: 13`, `DUPES: []`, `MISSING_BIB: []`, `UNUSED_BIB: []`, `MISSING_INP: []`, `BAD_BRACES: []`, độ dài `02_related_work.tex` là 630 từ + 1 bảng `booktabs` (~1 trang chuẩn ACL).

---

## 3. Vấn đề gặp phải & Cách xử lý

- **Lỗi `ModuleNotFoundError: streamlit` khi chạy `pytest` ở môi trường không cài `--extra demo`:** Ban đầu viết hàm load dữ liệu và tạo payload chung trong `demo_app/app.py` nên import test sẽ kéo theo `streamlit`. Đã tách phần logic thuần ra `demo_app/client.py` để test chạy pass ở mọi môi trường cài core dependencies.
- **Biên dịch PDF LaTeX cục bộ:** Máy cá nhân chưa cài TeX Live (`pdflatex`/`xelatex`), nên mình kiểm tra chặt cú pháp `\input`, key BibTeX, trùng lặp citation và cân bằng ngoặc bằng script; sẽ nạp `acl.sty` và biên dịch kiểm tra bản PDF trực tiếp trên Overleaf cùng cả nhóm.

---

## 4. Tài liệu / Paper đã đọc & Điểm rút ra áp dụng

- **MARLIN: Mixed-Precision Auto-Regressive Parallel Inference on LLMs** (Frantar et al., 2024) và biên bản **`docs/go_nogo_week1.md`** (Thành) về kết quả kiểm chứng `vllm 0.34.0` trên A100 SM80.
- **ROUGE** (Lin, 2004) và **Judging LLM-as-a-Judge** (Zheng et al., NeurIPS 2023) để bổ sung mạch đánh giá chất lượng tiếng Việt trong `Related Work`.
- **Điểm áp dụng trực tiếp:**
  1. Bổ sung vai trò của kernel **Marlin** cho W4A16 (`g=128`) so với **CUTLASS INT8** cho W8A8 trên A100 vào phần Background.
  2. Làm rõ cơ sở lý thuyết vì sao nén `lm_head` làm lệch phân phối xác suất trước bước rejection sampling (gắn trực tiếp với lý do loại `Qwen/Qwen3-8B-AWQ`).
  3. Căn chuẩn cách truyền `chat_template_kwargs: {"enable_thinking": false}` của `demo_app` khớp 100% với `benchmarks/run_bench.py`.

---

## 5. Kế hoạch Tuần 3

- Cập nhật Tab 2 của `demo_app` ngay khi Sơn merge biểu đồ Bước 1 vào `analysis/system_plots/` và kiểm thử hiển thị thực tế.
- Soạn khung kịch bản lời thoại 2–3 phút (`demo_app/video_script.md`) chốt trước với Thành cho buổi quay live A100 ở Tuần 4.
- Đồng bộ thêm phần dịch tiếng Việt cho `paper/acl_vi/sections/02_related_work.tex` và hỗ trợ căn chỉnh khung LaTeX khi Tín/Sơn/Thành bắt đầu ghép mục Methodology & Experiments.
