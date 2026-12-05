# Demo App — So sánh trực tiếp Speculative Decoding tiếng Việt

Ứng dụng web Streamlit gồm 2 tab:
1. **So sánh trực tiếp song song:** Stream đồng thời cột trái (Qwen3-8B gốc) và cột phải (Speculative Decoding tối ưu) kèm các chỉ số `tokens/s`, `TPOT`, `TTFT`, `Speedup (×)` và `Mean Acceptance Length (τ)`.
2. **Bảng tổng hợp kết quả nghiên cứu:** Tự động nạp biểu đồ `.png` từ `results/figures/` và các bảng CSV từ `results/system_summary.csv`, `results/eval/*.csv`.

## 1. Cài đặt môi trường
```bash
uv sync --extra demo
```

## 2. Chạy thử độc lập trên máy cá nhân (không cần GPU)
Mở 2 terminal từ thư mục gốc của repo:

```bash
# Terminal 1: Bật 2 server giả lập (port 8001 và 8002)
uv run python demo_app/mock_server.py

# Terminal 2: Mở giao diện Streamlit
uv run streamlit run demo_app/app.py
```

## 3. Chạy trên server GPU thật (A100 của lab) để quay Video Demo
Khởi chạy 2 server `vllm serve` (ví dụ cổng `8001` cho Baseline BF16 và cổng `8002` cho cấu hình Speculative Decoding tối ưu), sau đó nhập 2 URL tương ứng ở thanh bên trái của giao diện Streamlit.
