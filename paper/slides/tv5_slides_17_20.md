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
    font-size: 16px;
  }
  .cols {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 24px;
  }
---

# Slide 17 — Phân tích Tokenizer `Qwen3-8B` & Đối chiếu Việt–Anh

**Phần trình bày TV5 (Slides 17–20): Phân tích Ngôn ngữ, Chất lượng Tóm tắt & Kết luận**
*Nhóm:* Thành, Sơn, Quang, Tín, **Hoàng (TV5)** · *Hạ tầng:* `1x NVIDIA A100-PCIE-40GB` · `vLLM`

<div class="cols">
<div>

### 1. Fertility trên toàn tập Việt (`XL-Sum` & `G-MGSM`)

| Tập dữ liệu | Nhóm đơn vị | Fertility | Đa subword |
| :--- | :--- | :---: | :---: |
| `XL-Sum` (300) | Âm tiết lời văn | **1,15** | 13,34% |
| `XL-Sum` (290) | Số / Biểu thức | **3,17** | **82,30%** |
| `G-MGSM` (250) | Âm tiết lời văn | **1,18** | 16,01% |
| `G-MGSM` (245) | Số / Biểu thức | **2,02** | **60,47%** |

</div>
<div>

### 2. Đối chiếu cặp `MGSM-VI-64` vs. `MGSM-EN-64`

| Chỉ số (64 câu giống nhau) | `VI-64` | `EN-64` | Chênh lệch |
| :--- | :---: | :---: | :---: |
| Tổng token đầu vào | **4.419** | 3.295 | **+34,1%** |
| Fertility lời văn | 1,19 | 1,05 | **4,4×** đa subword |
| Phân mảnh lời giải CoT | 18,06% | 5,26% | **3,4×** phân mảnh |
| $\tau$ (`EAGLE-3` / `DSpark`) | 3,14 / 3,77 | **3,53 / 4,19** | **+0,39 / +0,41** |

- `Qwen3-0.6B` gần bất biến (`4,08 → 4,13`), còn 2 drafter ẩn mất ~`0,4` $\tau$ do phân mảnh tiếng Việt.

</div>
</div>

<!-- Speaker Notes (Slide 17, ~40s):
Tiếp nối phần phân tích hệ thống, em trình bày góc độ ngôn ngữ học tiếng Việt và đánh giá chất lượng Tóm tắt. Đầu tiên, khi đo tokenizer Qwen3-8B trên cả hai tập dữ liệu, phần lời văn tiếng Việt đạt fertility 1,15 đến 1,18, nhưng các cụm số và biểu thức bị phân mảnh mạnh từ 2,02 đến 3,17 token/đơn vị. Đặc biệt khi đối chiếu trực tiếp trên đúng 64 bài toán MGSM tiếng Việt và tiếng Anh, đề tiếng Việt tốn nhiều hơn 34,1% tổng token đầu vào và tỷ lệ phân mảnh từ trong lời giải CoT cao gấp 3,4 lần tiếng Anh, lý giải trực tiếp vì sao hai drafter dùng hidden states là EAGLE-3 và DSpark giảm khoảng 0,4 token chấp nhận trên tiếng Việt.
-->

---

# Slide 18 — Đặc trưng Ngôn ngữ tiếng Việt quyết định Độ dài Chấp nhận $\tau$

**Tương quan hạng Spearman ($\rho$) giữa đặc trưng cấp mẫu và $\tau$ ($B=1, T=0$)**

| Tác vụ (N) | Đặc trưng ngôn ngữ | `Qwen3-0.6B` | `EAGLE-3` | `DFlash` | `DSpark` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Tóm tắt** (300) | Mật độ trích xuất (`extractive_density`) | +0,611 | **+0,749** | +0,688 | +0,672 |
| **Tóm tắt** (300) | Trùng lặp bigram (`ngram_overlap_2`) | +0,615 | **+0,732** | +0,668 | +0,681 |
| **Tóm tắt** (300) | Tỷ lệ tách đa subword (`vn_subword_frag`) | +0,189 | +0,196 | +0,208 | **+0,238** |
| **Tóm tắt** (300) | Độ dài bài nguồn (`source_token_len`) | -0,178 | -0,230 | -0,201 | -0,189 |
| **Giải toán** (250) | Độ dài lời giải (`output_token_len`) | +0,072 | **+0,467** | **+0,512** | **+0,479** |

- **3 phát hiện cốt lõi:**
  1. **Tóm tắt phụ thuộc mạnh vào kế thừa văn bản gốc:** Từ Q1 lên Q4 mật độ trích xuất, $\tau$ tăng từ `1,67 → 2,16` (`EAGLE-3`) và `1,73 → 2,17` (`DSpark`).
  2. **Âm tiết đa subword tăng nhẹ $\tau$ ($\rho \approx +0,19\text{–}0,24$):** Khi token đầu của âm tiết mang dấu đã chốt, phần đuôi tất định giúp drafter đoán rất trúng.
  3. **Giải toán phân hóa kiến trúc:** Ba drafter hidden-state/block tăng mạnh $\tau$ theo độ dài lời giải ($\rho \approx 0,47\text{–}0,51$), còn `0.6B` độc lập đi ngang (`+0,072`).

<!-- Speaker Notes (Slide 18, ~45s):
Slide 18 chỉ ra những yếu tố ngôn ngữ chi phối độ dài chấp nhận tau ở Bước 1. Ở tác vụ Tóm tắt, mức độ trích xuất cụm từ từ bài báo gốc quyết định mạnh nhất với Spearman rho lên tới 0,749 trên EAGLE-3. Đáng chú ý, tỷ lệ tách đa subword trong lời văn đầu ra lại tương quan thuận nhẹ với tau do phần đuôi âm tiết mang dấu khá tất định khi phần đầu đã chốt. Ngược lại ở Giải toán, các bài suy luận dài theo mẫu dẫn giải giúp ba drafter tận dụng biểu diễn ẩn tăng tau rõ rệt, trong khi mô hình nhỏ 0.6B độc lập gần như không đổi theo độ dài lời giải.
-->

---

# Slide 19 — Chất lượng Tóm tắt tiếng Việt (`ROUGE-vi` & `Gemini Judge`)

<div class="cols">
<div>

### Khung đánh giá kép (`eval_nlp/sum_eval/`)
- **ROUGE-1/2/L âm tiết:** Chuẩn hóa Unicode NFC $\to$ chữ thường $\to$ bỏ dấu câu $\to$ tách khoảng trắng (không dùng thư viện ngoài, tái lập 100%).
- **Gemini Judge (`gemini-3.5-flash-lite`):** `temperature=0`, JSON Schema 3 tiêu chí (`1–5`) chống length bias ($\le 12$ RPM).
- **Lý do dùng cả hai:** Tham chiếu `XL-Sum` chỉ dài **31,3 âm tiết** (1 câu BBC) vs. bản sinh 3–5 câu dài **127,4 âm tiết** ($4,1\times$) → ROUGE F1 thấp (~21) dù chất lượng thực đạt **4,92/5**.

</div>
<div>

### Bảng kết quả `xlsum_vi_300` ($n=300, B=1, T=0$)

| Cấu hình | tok/s | R-1 / R-2 / R-L | Judge (F/C/N) |
| :--- | :---: | :---: | :---: |
| `BF16 Base` | 74,9 | 21,29 / 8,86 / 13,85 | **4,921** `(4,83/4,95/4,99)` |
| `BF16+DSpark` | 110,7 | 21,25 / 8,80 / 13,86 | *(kế thừa)* |
| `W8A8+DSpark` | 141,6 | **21,55 / 9,07 / 14,10** | **4,921** `(4,83/4,94/4,99)` |
| `W4A16+DSpark` | **177,0** | 21,04 / 8,64 / 13,76 | **4,903** `(4,80/4,93/4,98)` |

- **0,00%** cắt cụt trên cả 4 cấu hình.
- **`W8A8+DSpark`** nhanh **1,89×** nhưng giữ nguyên điểm Judge **4,921/5** (ROUGE-1 đạt **21,55**); **`W4A16+DSpark`** nhanh gấp **2,36×**, ROUGE-L chỉ giảm `−0,09` và Judge giảm `−0,018` (`5/300` lỗi thực thể nhẹ trên `BF16`, ví dụ `xlsum_0073`).

</div>
</div>

<!-- Speaker Notes (Slide 19, ~45s):
Ở tác vụ Tóm tắt tiếng Việt, nhóm kết hợp ROUGE tách âm tiết chuẩn hóa NFC với giám khảo tự động gemini-3.5-flash-lite. Trên 300 bài XL-Sum, bản tham chiếu chỉ dài 1 câu khoảng 31 âm tiết trong khi prompt yêu cầu tóm tắt 3 đến 5 câu dài gấp 4 lần, nên ROUGE F1 ở mức 21,3 dù Gemini Judge đánh giá rất cao với 4,92 trên 5. Kết quả bảo toàn cũng rất thuyết phục: bản BF16 DSpark khớp gần như tuyệt đối với Baseline, còn W4A16 DSpark tăng tốc gấp 2,36 lần lên 177 token/giây mà ROUGE-L chỉ giảm 0,09 điểm và điểm Judge giữ vững 4,903 trên 5.
-->

---

# Slide 20 — Đường biên Pareto & Kết luận chung (A100-40GB)

<div class="cols">
<div>

### Đường biên Pareto Tốc độ – Chất lượng
`[Chèn hình step3_pareto_frontier.png từ Sơn]`

- **Tóm tắt (`XL-Sum`, $B=1$):** `W4A16 + DSpark` tối ưu Pareto (**177,0 tok/s**, `2,36×`, Judge **4,903/5**).
- **Giải toán (`Global-MGSM`, $B=1$):** `W8A8 + DSpark` cân bằng nhất (**281,6 tok/s**, `3,75×`, Pass@1 **88,0%**, `0` hồi quy mới); `W4A16 + DSpark` đạt tốc độ đỉnh (**372,6 tok/s**, `4,96×`, Pass@1 **85,6%**).

</div>
<div>

### Kết luận & Khuyến nghị triển khai
1. **Kiến trúc Drafter:** `DSpark` vượt trội về tốc độ/$\tau$ trên cả Tóm tắt & Toán; `Adaptive Verification` (`TRITON_ATTN`) đảo ngược điểm gãy compute-bound ở batch lớn (`B=32`).
2. **Nén + SpecDecode:** Giữ `lm_head` BF16 và `drafter` BF16 là điều kiện tiên quyết bảo toàn phân phối tiếng Việt; headroom thu hẹp rõ khi nén xuống `W4A16`.
3. **Khuyến nghị thực tế:**
   - **Ưu tiên độ trễ đơn lẻ / Tóm tắt:** `W4A16 + DSpark`.
   - **Ưu tiên đa tác vụ / Batch lớn & Suy luận chính xác:** `W8A8 + DSpark` (`3.454 tok/s` Toán ở $B=32$).

</div>
</div>

<!-- Speaker Notes (Slide 20, ~40s):
Tổng kết toàn bài nghiên cứu trên biểu đồ đường biên Pareto: với tác vụ Tóm tắt tiếng Việt và phục vụ người dùng đơn lẻ ưu tiên độ trễ thấp, cấu hình W4A16 kết hợp DSpark là lựa chọn tối ưu nhất với tốc độ gấp 2,36 lần mà chất lượng gần như nguyên vẹn. Với tác vụ Giải toán suy luận nhiều bước hoặc môi trường phục vụ đồng thời nhiều người dùng ở batch lớn, W8A8 kết hợp DSpark đạt cân bằng vượt trội nhất khi giữ nguyên độ chính xác suy luận với 0 hồi quy mới và thông lượng dẫn đầu ở B=32. Cuối cùng, giữ lm_head và drafter ở BF16 là nguyên tắc bắt buộc để kết hợp hiệu quả lượng tử hóa với Speculative Decoding cho tiếng Việt. Em xin cảm ơn thầy cô và các bạn đã lắng nghe!
-->
