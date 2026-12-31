# Kịch bản Video Demo sản phẩm (2–3 phút)

- **Phụ trách kịch bản & biên tập:** Quang (TV3)
- **Phụ trách quay màn hình live trên A100 (Tuần 4):** Thành (TV1)
- **Thời lượng mục tiêu:** `2 phút 45 giây` (nằm gọn trong khung `2–3 phút`)
- **Định dạng quay:** `1920×1080`, `30–60 fps`, mở trình duyệt toàn màn hình (ẩn thanh bookmark), zoom `100%` để số liệu đồng hồ nhìn rõ.

---

## 1. Cấu hình 2 server vLLM cần bật sẵn trên A100 trước khi quay

| Cột hiển thị | Vai trò | Port đề xuất | Cấu hình chạy vLLM |
| :--- | :--- | :---: | :--- |
| **Cột trái (Baseline)** | Mốc gốc không nén, không Drafter | `8001` | `Qwen/Qwen3-8B` (`BF16`, `FLASH_ATTN`, `--disable-prefix-caching`, `--enable-per-request-metrics`) |
| **Cột phải (Optimized)** | Cấu hình Speculative Decoding | `8002` | Mặc định: `Qwen/Qwen3-8B` (`BF16`) + **`DSpark`** (`deepseek-ai/dspark_qwen3_8b_block7`, `K=7`, `--enable-per-request-metrics`); tùy chọn `nytopop/Qwen3-8B.w8a8` khi minh họa lượng tử hóa |

*(Lưu ý: mỗi server vẫn chạy trên `1× A100` giống benchmark; dùng 2 GPU riêng biệt để hai tiến trình không tranh chấp tài nguyên khi quay song song.)*

**Kiểm tra nhanh trước khi bấm quay:**
1. Mở `streamlit run demo_app/app.py` (port-forward `8501` về máy quay; bản mới đã đọc số token thật từ `stream_options.include_usage` và `mean_itl_ms` của vLLM).
2. Điền 2 URL `http://127.0.0.1:8001` và `http://127.0.0.1:8002` ở sidebar, bấm **"Kiểm tra kết nối 2 server"** đảm bảo cả hai báo `OK`.
3. Chạy nháp 1 lần (warm-up) trước khi quay thật để loại bỏ độ trễ khởi động CUDA Graph lần đầu.

---

## 2. Danh sách 2 prompt tiếng Việt chạy live trên Tab 1

Chọn trực tiếp từ danh sách mẫu đóng băng `data/frozen/` đã tích hợp sẵn trong Tab 1 (tắt `enable_thinking: False` cho cả 2 cột chỉ nhằm trực quan hóa luồng sinh trực tiếp trên video; khác với cấu hình benchmark Toán có bật `<think>`):

1. **Prompt 1 — Tóm tắt văn bản tiếng Việt (`XL-Sum`, mẫu `xlsum_0004 | medium`):**
   - *Tiêu đề:* `"Mỹ giữ nguyên lãi suất"` (~528 input token).
   - *Lý do chọn:* Độ dài vừa đẹp (~150 output token), nội dung tin tức kinh tế rõ ràng, cho thấy tốc độ sinh thực tế trên tác vụ tóm tắt (`~1.48×` TPOT ở BF16 `DSpark`).
2. **Prompt 2 — Giải toán suy luận từng bước (`Global-MGSM`, mẫu `mgsm_0006 | medium`):**
   - *Đề bài:* Bài toán Kylar mua 16 tấm kính (giá $5, mỗi tấm thứ hai giảm còn 60%, đáp án cuối: `64`).
   - *Lý do chọn:* Lời giải nhiều bước, tính toán rõ ràng, thể hiện chênh lệch tốc độ rõ rệt của `DSpark` so với Baseline (Bước 1 đạt **`2.98×` theo TPOT** khi bật `enable_thinking=True`, `227 tok/s` vs. `75 tok/s`, `τ ≈ 3.80`), cột phải xong trước cột trái sớm nên hiển thị trực quan trên video.

---

## 3. Phân cảnh chi tiết & Lời thoại (`0:00 – 2:45`)

| Mốc thời gian | Hình ảnh / Thao tác trên màn hình | Điểm nhấn cần chỉ chuột / Zoom | Lời thoại thuyết minh (giọng đọc + phụ đề) |
| :--- | :--- | :--- | :--- |
| **`0:00 – 0:25`** | Slide tiêu đề đề tài (5 giây) → chuyển vào màn hình chính Web Demo Streamlit, lướt nhanh sidebar cho thấy 2 server A100 đang báo `OK`. | Chỉ vào tiêu đề & 2 trạng thái `Baseline: OK` / `Optimized: OK`. | *"Xin chào thầy/cô và các bạn. Hôm nay nhóm xin demo hệ thống đánh giá Speculative Decoding cho tiếng Việt trên mô hình Qwen3-8B chạy bằng vLLM trên GPU NVIDIA A100-40GB. Trên màn hình là ứng dụng so sánh song song hai server thực tế: cột trái là Qwen3-8B BF16 gốc, cột phải là cấu hình Speculative Decoding với bộ đoán DSpark."* |
| **`0:25 – 1:05`** | **Tab 1 — Chạy live Tóm tắt (`xlsum_0004`):** Chọn tác vụ *Tóm tắt văn bản*, chọn mẫu `xlsum_0004`, bấm **"Chạy so sánh song song"**. Để 2 cột chạy tự nhiên hết bài (không tua). | Rê chuột chỉ cột phải hoàn thành trước cột trái; khoanh vùng 5 ô chỉ số: **`tokens/s`**, **`TPOT`**, **`TTFT`**, **`Tổng thời gian`**, **`Hệ số tăng tốc (×)`** và **`τ`**. Mở nhanh expander *"Xem tóm tắt tham chiếu"*. | *"Đầu tiên là tác vụ tóm tắt báo chí tiếng Việt từ tập XL-Sum. Khi bấm chạy đồng thời, ta thấy cả hai cột cùng bắt đầu sinh chữ ngay, nhưng cột phải dùng DSpark hoàn thành trước cột gốc. Nhìn vào hàng đồng hồ bên dưới: độ trễ mỗi token TPOT giảm rõ rệt, tốc độ sinh vượt mốc 100 token/giây và tổng thời gian hoàn thành ngắn hơn đáng kể, trong khi nội dung tóm tắt bám sát các ý chính của bài báo gốc."* |
| **`1:05 – 1:55`** | **Tab 1 — Chạy live Giải toán (`mgsm_0006`):** Đổi sang tác vụ *Giải toán suy luận*, chọn mẫu `mgsm_0006`, bấm **"Chạy so sánh song song"**. Để chạy xong cả hai cột. | Khi cột phải xong sớm (lúc cột trái mới chạy được ~1/3–1/2), dừng chuột vào ô **`Hệ số tăng tốc (~2.5×–3.0×)`**, **`Độ dài chấp nhận (τ)`**, và mở expander đối chiếu **`Đáp án cuối cùng: 64`**. | *"Tiếp theo là tác vụ giải toán suy luận nhiều bước trên bộ Global-MGSM tiếng Việt. Ở tác vụ sinh dài này, lợi thế của Speculative Decoding thể hiện rõ nhất: cột phải hoàn tất trọn vẹn lời giải và ra đúng đáp án 64 trong khi mô hình gốc mới đi được chưa tới một nửa. Độ dài chấp nhận trung bình tau tăng cao nhờ cấu trúc suy luận theo từng bước, giúp rút ngắn đáng kể thời gian hoàn thành (tới 2,98× theo TPOT ở Bước 1) và cho ra đúng đáp án 64."* |
| **`1:55 – 2:35`** | **Tab 2 — Bảng tổng hợp kết quả nghiên cứu:** Bấm chuyển sang Tab 2. Lướt lần lượt: (1) Hàng 4 KPI tóm tắt Bước 1, (2) Biểu đồ so sánh 4 thế hệ Drafter (`Small06B`, `EAGLE-3`, `DFlash`, `DSpark`), (3) Biểu đồ nút cổ chai `nsys` & Đường biên Pareto `BF16 / W4A16 / W8A8`. | Dừng 5–7 giây ở từng biểu đồ chính; nhấn mạnh các con số: **DSpark đạt `2,98×` TPOT Toán (B=1)**, **Qwen3-0.6B (`K=3`) đạt `1,585×` Tóm tắt (B=1)**, **Pass@1 BF16 `88,8%`**, **Gemini Judge Tóm tắt `4,90–4,93/5,0` (`1.200` mẫu live)** và đánh đổi trên đường biên Pareto. | *"Chuyển sang Tab 2 là bảng tổng hợp toàn bộ kết quả thực nghiệm của nhóm. Ở Bước 1, so sánh 4 thế hệ Drafter cho thấy DSpark đạt tốc độ cao nhất trên suy luận toán học với gần 3 lần tăng tốc theo TPOT, còn ở tóm tắt BF16 đơn yêu cầu, Qwen3-0.6B (K=3) đạt tốc độ cao nhất trong các cấu hình đã đo (1,585×), theo sát là DSpark. Sang Bước 2 và Bước 3, phân tích Nsight Systems và đường biên Pareto giúp xác định điểm gãy theo Batch Size cùng sự đánh đổi giữa tốc độ và chất lượng giữa BF16, W8A8 và W4A16 theo từng mức tải."* |
| **`2:35 – 2:45`** | Giữ lại màn hình Dashboard / Slide kết có link GitHub repo `viet-specdecode-vllm`. | Hiện overlay chữ tên đề tài & link repo GitHub. | *"Toàn bộ mã nguồn, dữ liệu đóng băng và công cụ tái lập đã được công khai trong repository của nhóm. Cảm ơn thầy/cô và các bạn đã theo dõi!"* |

---

## 4. Ghi chú biên tập hậu kỳ (Tuần 4 — Quang thực hiện)

- **Nhận file thô từ Thành:** Quay 1 mạch (hoặc tách 3 đoạn: Tóm tắt, Giải toán, Tab 2) ở độ phân giải Full HD, không cần thu tiếng mic máy lab.
- **Lồng tiếng & Phụ đề:**
  - Xuất giọng đọc bằng **ElevenLabs (Multilingual v2)** hoặc **Edge-TTS (`vi-VN-NamMinhNeural`, tốc độ `+5%`)** khớp theo 5 mốc giây trên.
  - Bật phụ đề tiếng Việt chuẩn thuật ngữ (`Qwen3-8B`, `vLLM`, `Speculative Decoding`, `DSpark`, `TPOT`, `TTFT`, `Pareto`) và thêm khung viền highlight khi nhắc tới các ô chỉ số Speedup / `τ`.
