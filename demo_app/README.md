# Demo App — So sánh trực tiếp Speculative Decoding tiếng Việt

Ứng dụng web Streamlit gồm 2 tab:
1. **So sánh trực tiếp song song:** Nạp mẫu từ tập đóng băng (`data/frozen/`) cùng prompt chuẩn (`configs/prompts/`), truyền tường minh `chat_template_kwargs: {"enable_thinking": false}` để tắt khối `<think>` trên Qwen3-8B thật, và stream đồng thời 2 cột (Baseline vs. Speculative Decoding) với 6 chỉ số `tokens/s`, `TPOT`, `TTFT`, `Tổng thời gian`, `Speedup (×)` và `τ`.
2. **Bảng tổng hợp kết quả nghiên cứu:** Tự động nạp biểu đồ `.png` từ `analysis/system_plots/` & `results/figures/` và các file CSV từ `results/`.

## 1. Cài đặt môi trường
```bash
uv sync --extra demo
# hoặc trong .venv có sẵn:
pip install streamlit httpx pandas pyyaml
```

## 2. Chạy thử trên máy cá nhân (không cần GPU)
Mở 2 terminal tại thư mục gốc repo:
```bash
# Terminal 1: bật 2 mock server (port 8001 và 8002)
python demo_app/mock_server.py

# Terminal 2: mở giao diện Streamlit
streamlit run demo_app/app.py
```

## 3. Nối vào 2 server vLLM thật trên A100
Chạy 2 server `vllm serve` (ví dụ cổng `8001` cho Baseline BF16, cổng `8002` cho Speculative Decoding tối ưu), rồi đổi 2 URL ở sidebar bên trái mà không cần sửa code.
