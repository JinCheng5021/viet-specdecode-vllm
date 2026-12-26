---
marp: true
theme: default
paginate: true
size: 16:9
style: |
  section {
    font-size: 22px;
    padding: 36px 48px;
  }
  h1, h2 {
    color: #1B365D;
  }
  table {
    font-size: 16.5px;
  }
  .cols {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 24px;
  }
---

# Slide 13 — Kiểm chứng Quantization & Ràng buộc `lm_head` BF16

Tự động xác minh metadata `config.json` trên HuggingFace qua `configs/serving/quant_check.py` trước Lượt 0:

| Nhóm | Checkpoint HuggingFace | Dtype | Chuẩn nén | `lm_head` BF16 | Kết luận |
| :--- | :--- | :---: | :--- | :---: | :---: |
| **BF16 gốc** | `Qwen/Qwen3-8B` | `bfloat16` | Không nén (native) | Native | **GO (Mốc chuẩn)** |
| **W4A16** | `RedHatAI/Qwen3-8B-quantized.w4a16` | `bfloat16` | `compressed-tensors` (GPTQ `g=128`) | **Có (`ignore`)** | **GO (Marlin)** |
| **AWQ** | `Qwen/Qwen3-8B-AWQ` | `float16` | `awq` (`g=128`) | **Không** | **NO-GO (Loại)** |
| **W8A8** | `nytopop/Qwen3-8B.w8a8` | `bfloat16` | `compressed-tensors` (SmoothQuant+GPTQ) | **Có (`ignore`)** | **GO (INT8 TC)** |
| **4 Drafter** | `Small06B`, `EAGLE-3`, `DFlash`, `DSpark` | `bfloat16` | Không nén (giữ nguyên độ chuẩn đoán) | Native | **GO (4/4)** |

- **Vì sao bắt buộc giữ `lm_head` ở BF16?** Lớp chiếu cuối cùng quyết định phân phối xác suất trên toàn bộ từ vựng; nén lớp này làm méo phân phối đầu ra và phá vỡ sự khớp phân phối với bộ Drafter BF16 ở bước *Rejection Sampling*.
- Loại sớm `Qwen/Qwen3-8B-AWQ` giúp đồng bộ hoàn toàn 2 bản nén trên chuẩn `compressed-tensors` + `bfloat16`.

<!-- Speaker Notes (Slide 13, ~40s):
Chào thầy/cô và các bạn, mình là Quang, trình bày phần kiểm chứng lượng tử hóa, tương tác Quant với Speculative Decoding và hệ thống Web Demo của nhóm. Trước khi đưa mô hình lên GPU A100 chạy thí nghiệm, mình xây dựng script quant_check.py kiểm tra tự động config.json của toàn bộ ứng viên trên HuggingFace. Một tiêu chuẩn kỹ thuật sống còn là phải giữ nguyên lớp chiếu đầu ra lm_head ở BF16 để không làm méo phân phối xác suất trước bước Rejection Sampling. Nhờ kiểm tra này, nhóm loại sớm bản Qwen3-8B-AWQ vì vừa không loại trừ lm_head vừa dùng FP16 lệch với BF16 của Baseline và 4 Drafter, từ đó chốt thống nhất RedHatAI W4A16 chạy nhân Marlin và nytopop W8A8 chạy INT8 Tensor Core.
-->

---

# Slide 14 — Tương tác Quantization × Speculative Decoding trên A100

<div class="cols">
<div>

| Cấu hình (`DSpark K=7`, Toán) | `B=1` | `B=8` | `B=32` | Pass@1 (250) |
| :--- | :---: | :---: | :---: | :---: |
| **BF16 Base** | 75,1 tok/s | 566,6 | 1.815,7 | **88,8%** |
| **BF16 + DSpark** | 229,6 (**2,94×**) | 1.444,3 (2,58×) | 2.773,9 (1,54×) | 87,2% |
| **W8A8 + DSpark** | 291,5 (**2,62×**) | 1.720,8 (2,29×) | **3.453,6 (1,48×)** | **88,0%** |
| **W4A16 + DSpark** | **371,5 (2,26×)** | 1.625,6 (1,53×) | 2.509,2 (**0,94×**) | 85,6% |

- **Thu hẹp Speedup Headroom (W4A16):** Vì Target 4-bit đã nhanh sẵn `2,1×`, dư địa tăng tốc thêm từ `DSpark` giảm từ `2,94×` xuống `2,26×` ở `B=1` và **tụt dưới 1× (`0,94×`) ở `B=32`**.
- **W8A8 + DSpark là lựa chọn cân bằng nhất:** Vượt trội ở batch lớn (**3.453,6 tok/s** ở `B=32`) nhờ INT8 Tensor Core và giữ `Pass@1 = 88,0%` (0 hồi quy).

</div>
<div>

![width:100%](../../results/figures/step2_quant_headroom.png)

*Hình: Thu hẹp dư địa tăng tốc khi ghép Speculative Decoding với W4A16 & W8A8 trên A100-40GB.*

</div>
</div>

<!-- Speaker Notes (Slide 14, ~45s):
Slide 14 cho thấy tương tác rất rõ giữa lượng tử hóa và Speculative Decoding trên GPU A100. Ở mức batch nhỏ B=1, W4A16 Marlin kết hợp DSpark đạt tốc độ đơn luồng cao nhất tới 371,5 token/giây. Tuy nhiên, vì bản thân Target 4-bit đã cắt giảm mạnh băng thông bộ nhớ, dư địa tăng tốc thêm của DSpark bị thu hẹp từ 2,94 lần xuống còn 2,26 lần, và khi lên B=32 thì Speculative Decoding thậm chí chậm hơn Baseline với hệ số 0,94 lần. Ngược lại, W8A8 INT8 kết hợp DSpark vừa tận dụng tốt INT8 Tensor Core để đạt thông lượng đỉnh 3.453,6 token/giây ở B=32, vừa bảo toàn chất lượng giải toán tiếng Việt ở mức 88,0%.
-->

---

# Slide 15 — Hệ thống Web Demo song song (`demo_app/`)

<div class="cols">
<div>

### Tab 1 — So sánh trực tiếp song song
- Gọi bất đồng bộ `asyncio` + `httpx` tới 2 server vLLM độc lập (**Baseline BF16** vs. **Optimized SpecDecode**).
- Nạp trực tiếp mẫu đóng băng (`data/frozen/`) và prompt YAML chuẩn (`configs/prompts/`), khóa tường minh **`enable_thinking: False`**.
- **Đo chính xác trên vLLM thật:** Dùng `stream_options.include_usage` + `mean_itl_ms` kết hợp hiệu số Prometheus `/metrics` để hiển thị trực tiếp **6 chỉ số**: `TTFT`, `TPOT`, `tokens/s`, `Tổng thời gian`, `Speedup (×)` và `τ`.

</div>
<div>

### Tab 2 — Dashboard & Chế độ Mock
- **Phát triển độc lập không cần GPU:** Kèm `demo_app/mock_server.py` mở 2 cổng `8001`/`8002` giả lập SSE streaming & `/metrics` (kiểm chứng tự động 5/5 test `pytest`).
- **Tab 2 tự động cập nhật:** Đọc thẳng dải KPI Bước 1, toàn bộ biểu đồ `.png` trong `results/figures/` theo 3 bước (Bước 1, Bước 2/`nsys`, Pareto) và 11 bảng CSV thật trên repo.
- **Chuyển sang A100 không cần sửa code:** Chỉ cần đổi 2 URL server ở thanh sidebar để quay live Demo.

</div>
</div>

<!-- Speaker Notes (Slide 15, ~40s):
Để trực quan hóa kết quả nghiên cứu, mình xây dựng ứng dụng Web Demo bằng Streamlit gồm hai tab. Tab 1 cho phép chọn trực tiếp các mẫu báo chí XL-Sum hoặc bài toán Global-MGSM từ bộ dữ liệu đóng băng và chạy streaming song song hai cột để người xem nhìn rõ sự chênh lệch tốc độ giữa mô hình gốc và cấu hình Speculative Decoding. Ứng dụng truyền tường minh cờ tắt thinking cho Qwen3-8B, lấy số lượng token thật từ usage của vLLM và chụp hiệu số Prometheus metrics để tính độ dài chấp nhận tau. Bên cạnh đó, mock_server.py giúp toàn bộ giao diện kiểm thử độc lập trên laptop không cần GPU, và Tab 2 tự động hiển thị toàn bộ biểu đồ cùng bảng số liệu của nhóm.
-->

---

# Slide 16 — Đóng gói Repo, Tái lập & Video Demo Live A100

<div class="cols">
<div>

### Đóng gói & Tái lập thí nghiệm (`viet-specdecode-vllm`)
- **Quản lý chuẩn `uv` + `pyproject.toml`:** Phân tách nhóm thư viện (`bench`, `data`, `eval`, `plots`, `demo`, `dev`) và tích hợp sẵn plugin `plugins/vllm_deepspec_eagle3`.
- **Hợp đồng dữ liệu chặt (`SCHEMA_CONTRACT.md`):** Khóa `config_id` 8 đoạn, chuẩn UTF-8 / LF / Unicode NFC, bộ test `pytest` phủ đủ cả 5 thành viên.
- **Báo cáo ACL song ngữ:** Khung LaTeX `paper/acl_en/` & `paper/acl_vi/` chia 6 section độc lập + `custom.bib` chuẩn hóa, giữ gọn trong **≤ 10 trang**.

</div>
<div>

### Kịch bản Video Demo Live A100 (`2 phút 45 giây`)
| Mốc | Nội dung quay trực tiếp trên A100 |
| :---: | :--- |
| `0:00–0:25` | Giới thiệu hệ thống & kiểm tra `/health` 2 server A100 |
| `0:25–1:05` | Chạy live Tóm tắt (`xlsum_0004`) — so sánh TPOT & tok/s |
| `1:05–1:55` | Chạy live Giải toán (`mgsm_0006`) — cột phải vượt **~2,6–3,0×** |
| `1:55–2:45` | Lướt Tab 2: Biểu đồ 4 Drafter, `nsys` & Đường biên Pareto |

*(Chi tiết kịch bản lời thoại & thiết lập quay tại `demo_app/video_script.md`.)*

</div>
</div>

<!-- Speaker Notes (Slide 16, ~35s):
Cuối cùng về mặt đóng gói, toàn bộ dự án được tổ chức thành repository tái lập đầy đủ bằng uv với hợp đồng dữ liệu SCHEMA_CONTRACT thống nhất giữa 5 thành viên và hệ thống test tự động pytest. Phần báo cáo khoa học chuẩn ACL được dựng song ngữ Anh - Việt chia module rõ ràng để cả nhóm ghép bài gọn trong 10 trang. Toàn bộ phần quay live trên A100 được chuẩn hóa trong video_script.md dài 2 phút 45 giây, trình diễn trực tiếp hai mẫu tóm tắt và giải toán tiếng Việt song song trước khi chuyển qua Dashboard kết quả. Tiếp theo xin mời bạn Hoàng trình bày phần đánh giá chất lượng tóm tắt, phân tích tiếng Việt và kết luận.
-->
