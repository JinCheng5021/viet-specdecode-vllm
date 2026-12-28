# Kịch bản Video Demo sản phẩm (2–3 phút + Đoạn trích 60 giây)

- **Phụ trách kịch bản & biên tập:** Quang (TV3)
- **Phụ trách quay màn hình live trên A100:** Thành (TV1)
- **Thời lượng bản đầy đủ:** `2 phút 45 giây` (nộp kèm repo cùng `demo_app/video_subtitles.srt`)
- **Đoạn trích trình chiếu trong buổi thuyết trình (Phụ lục 5 / Slide 18):** `~60 giây` (ghép phân cảnh Toán `mgsm_0006` + Tab 2)
- **Định dạng quay:** `1920×1080`, `30–60 fps`, mở trình duyệt toàn màn hình (ẩn thanh bookmark), zoom `100%` để 6 ô chỉ số hiển thị rõ.

---

## 1. Thiết lập 2 server vLLM song song trên A100 khi quay

Mỗi server được gán trên **1 GPU A100 riêng biệt** để tránh tranh chấp tài nguyên khi 2 cột stream cùng lúc:

| Cột hiển thị | Vai trò | Port | Cấu hình chạy vLLM |
| :--- | :--- | :---: | :--- |
| **Cột trái (Baseline)** | Mốc gốc không nén, không Drafter | `8001` | `Qwen/Qwen3-8B` (`BF16`, `FLASH_ATTN`, `--disable-prefix-caching`, `--enable-per-request-metrics`) |
| **Cột phải (Optimized)** | Cấu hình Speculative Decoding tối ưu | `8002` | `Qwen/Qwen3-8B` (`BF16` hoặc `nytopop/Qwen3-8B.w8a8`) + **`DSpark`** (`deepseek-ai/dspark_qwen3_8b_block7`, `K=7`, `--enable-per-request-metrics`) |

**Kiểm tra nhanh trước khi bấm quay:**
1. Mở `streamlit run demo_app/app.py` (port-forward `8501` về máy quay; app đọc token thật từ `stream_options.include_usage` và `mean_itl_ms` của vLLM).
2. Nhập 2 URL `http://127.0.0.1:8001` và `http://127.0.0.1:8002` ở sidebar, bấm **"Kiểm tra kết nối 2 server"** đảm bảo cả hai báo `OK`.
3. Chạy nháp 1 lần (warm-up) trước khi quay thật để loại bỏ độ trễ khởi tạo CUDA Graph lần đầu.

---

## 2. Hai mẫu prompt tiếng Việt chạy live trên Tab 1

1. **Prompt 1 — Tóm tắt văn bản tiếng Việt (`XL-Sum`, mẫu `xlsum_0004 | medium`, ~528 input token):**
   - *Tiêu đề:* `"Mỹ giữ nguyên lãi suất"`.
   - *Số liệu đo thực tế trên 2 GPU A100 (`BF16`, `T=0`, tắt suy luận, `145` output token):*
     - **Model gốc (Server 1):** `75,3 tok/s` · `TPOT 13,3 ms` · `TTFT 68 ms` · Hoàn tất trong **`2,09 s`**.
     - **DSpark `K=7` (Server 2):** `112,4 tok/s` · `TPOT 8,9 ms` · **`Tăng tốc 1,49×`** · **`τ = 1,90`** · Hoàn tất trong **`~1,41 s`**.
2. **Prompt 2 — Giải toán suy luận từng bước (`Global-MGSM`, mẫu `mgsm_0006 | medium`, đáp án `64`):**
   - *Lưu ý thiết lập demo:* Tắt chế độ thinking (`enable_thinking=False`) trên `mgsm_0006` chỉ nhằm trực quan hóa tốc độ luồng sinh song song gọn trong khung hình; trong thực nghiệm chất lượng chính thức vẫn giữ `enable_thinking=true`.
   - *Điểm nhấn:* Cột phải hoàn thành trọn lời giải ra đúng đáp án `64` trong khi cột trái mới đi được chưa tới một nửa (`~2,6–3,0×`).

---

## 3. Phân cảnh chi tiết & Lời thoại (`0:00 – 2:45`)

| Mốc thời gian | Hình ảnh / Thao tác trên màn hình | Điểm nhấn cần chỉ chuột / Zoom | Lời thoại thuyết minh (giọng đọc + phụ đề) |
| :--- | :--- | :--- | :--- |
| **`0:00 – 0:25`** | Slide tiêu đề đề tài (5 giây) → chuyển vào giao diện Web Demo Streamlit, lướt sidebar cho thấy 2 server A100 đang báo `OK`. | Chỉ vào tiêu đề & 2 trạng thái `Baseline: OK` / `Optimized: OK`. | *"Xin chào thầy/cô và các bạn. Hôm nay nhóm xin demo hệ thống đánh giá Speculative Decoding cho tiếng Việt trên mô hình Qwen3-8B chạy bằng vLLM trên GPU NVIDIA A100-40GB. Trên màn hình là ứng dụng so sánh song song hai server thực tế: cột trái là Qwen3-8B BF16 gốc, cột phải là cấu hình tối ưu với bộ đoán DSpark."* |
| **`0:25 – 1:05`** | **Tab 1 — Chạy live Tóm tắt (`xlsum_0004`):** Chọn *Tóm tắt văn bản*, chọn `xlsum_0004`, bấm **"Chạy so sánh song song"**. Để chạy hết tự nhiên. | Khoanh vùng 6 chỉ số: `112,4 vs 75,3 tok/s`, `TPOT 8,9 vs 13,3 ms`, `1,41 s vs 2,09 s`, **`1,49×`**, **`τ = 1,90`**. Mở nhanh expander đối chiếu tóm tắt tham chiếu. | *"Đầu tiên là tác vụ tóm tắt báo chí tiếng Việt từ tập XL-Sum. Khi bấm chạy đồng thời trên hai GPU riêng biệt, cả hai cột bắt đầu sinh chữ ngay, nhưng cột phải dùng DSpark hoàn tất chỉ trong khoảng 1,41 giây so với 2,09 giây của mô hình gốc, đạt tốc độ 112,4 token/giây và hệ số tăng tốc 1,49 lần, trong khi nội dung tóm tắt vẫn sát hoàn toàn với bài báo gốc."* |
| **`1:05 – 1:55`** *(Đoạn trích 60s — phần 1)* | **Tab 1 — Chạy live Giải toán (`mgsm_0006`):** Đổi sang *Giải toán suy luận*, chọn `mgsm_0006`, bấm **"Chạy so sánh song song"**. | Khi cột phải xong sớm (cột trái mới được ~1/3–1/2), dừng chuột vào ô **`Hệ số tăng tốc (~2,6×–3,0×)`**, **`Độ dài chấp nhận (τ)`**, và đối chiếu **`Đáp án cuối cùng: 64`**. | *"Tiếp theo là tác vụ giải toán suy luận nhiều bước trên bộ Global-MGSM tiếng Việt. Ở tác vụ sinh dài này, lợi thế của Speculative Decoding thể hiện rõ nhất: cột phải hoàn tất trọn vẹn lời giải và ra đúng đáp án 64 trong khi mô hình gốc mới đi được chưa tới một nửa, đạt hệ số tăng tốc gần 3 lần nhờ độ dài chấp nhận trung bình tau cao."* |
| **`1:55 – 2:35`** *(Đoạn trích 60s — phần 2)* | **Tab 2 — Bảng tổng hợp kết quả:** Bấm chuyển sang Tab 2. Lướt qua hàng 4 KPI Bước 1, rồi dừng ở 3 hình chính: Bước 1 4 Drafter, `nsys` Breakdown và Đường biên Pareto `BF16 / W4A16 / W8A8`. | Dừng 5–7 giây mỗi biểu đồ; chỉ vào **`DSpark 2,98×`** Toán, **`W8A8 + DSpark`** cân bằng tối ưu (`3.453,6 tok/s`, `88,0%` Pass@1, `4,921` Judge). | *"Chuyển sang Tab 2 là bảng tổng hợp toàn bộ 14 biểu đồ và số liệu thực nghiệm của nhóm. Ở Bước 1, DSpark dẫn đầu suy luận toán với gần 3 lần tăng tốc. Sang Bước 2 và Bước 3, phân tích Nsight Systems và đường biên Pareto giúp xác định đúng điểm gãy Batch Size cùng cấu hình W8A8 kết hợp DSpark cân bằng tối ưu giữa tốc độ và chất lượng tiếng Việt."* |
| **`2:35 – 2:45`** | Giữ màn hình Dashboard / Slide kết có link repo `viet-specdecode-vllm`. | Hiện overlay link repo GitHub. | *"Toàn bộ mã nguồn, dữ liệu đóng băng và công cụ tái lập đã được công khai trong repository của nhóm. Cảm ơn thầy/cô và các bạn đã theo dõi!"* |

---

## 4. Ghi chú hậu kỳ & Nộp bài
- Xuất bản đầy đủ **`2 phút 45 giây`** (ghép lời thoại + phụ đề `demo_app/video_subtitles.srt`) để nộp kèm repo.
- Cắt riêng đoạn **`1:05 – 2:05` (`~60 giây`, gồm `mgsm_0006` + lướt nhanh Tab 2)** để nhúng/phát trực tiếp ở Slide 18 khi thuyết trình.
