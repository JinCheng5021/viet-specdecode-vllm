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
    font-size: 17px;
  }
  .cols {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 24px;
  }
---

# Slide 1 — Bối cảnh & Động lực nghiên cứu

**Đánh giá Drafter và Tối ưu Speculative Decoding cho Tóm tắt & Suy luận tiếng Việt trên Qwen3-8B**
*Nhóm:* Thành, Sơn, Quang, **Tín (TV4)**, Hoàng · *Hạ tầng:* `1x NVIDIA A100-PCIE-40GB` · `vLLM`

<div class="cols">
<div>

### Vấn đề cốt lõi
- Sinh token tuần tự buộc GPU đọc lại trọng số `Qwen3-8B` từ HBM ở mỗi bước → **memory-bound**.
- **Đặc thù tiếng Việt:** Tokenizer tách **1,15–1,18** token/âm tiết lời văn và **2,02–3,17** token/cụm số–toán (**82,3%** đa subword trên `XL-Sum`).
- **Speculative Decoding:** Đoán nhanh $K$ token, kiểm chứng song song $K+1$ vị trí.

</div>
<div>

### Lộ trình 3 bước
1. **Bước 1:** So sánh 4 thế hệ Drafter (`Small06B`, `EAGLE-3`, `DFlash`, `DSpark`) trên tiếng Việt.
2. **Bước 2:** Tối ưu 5 trục hệ thống (`B`, `K`/Adaptive, Quant, CUDA Graph, Ctx 1K–16K) & profiling `nsys`.
3. **Bước 3:** Kiểm chứng Lossless & đường biên Pareto Tốc độ – Chất lượng (`BF16 / W8A8 / W4A16`).

</div>
</div>

<!-- Speaker Notes (Slide 1, ~35–40s):
Xin chào thầy/cô và các bạn. Hôm nay nhóm em trình bày đề tài đánh giá 4 thế hệ Drafter và tối ưu cấu hình Speculative Decoding trên Qwen3-8B bằng vLLM cho hai tác vụ tiếng Việt đối lập là tóm tắt và giải toán suy luận. Động lực xuất phát từ việc giải mã tuần tự trên GPU thường bị nghẽn băng thông bộ nhớ, và tiếng Việt có dấu thanh cùng các cụm số/biểu thức dễ bị phân mảnh thành nhiều token con hơn tiếng Anh, khiến độ trễ kéo dài rõ rệt. Toàn bộ thí nghiệm chính thức chạy đồng nhất trên một GPU A100 40GB qua 3 bước: so sánh 4 Drafter, tối ưu 5 trục hệ thống kèm Nsight Systems, và kiểm chứng bảo toàn kết hợp đường biên Pareto chất lượng.
-->

---

# Slide 2 — Bộ dữ liệu đóng băng & Quy trình Prompting tiếng Việt

| Bộ dữ liệu | Tác vụ / Mục đích | N | Tầng (S/M/L) | Trung vị tok. |
| :--- | :--- | :---: | :---: | :---: |
| `xlsum_vi_300` | Tóm tắt báo BBC (Full) | 300 | 101 / 100 / 99 | 642,0 |
| `xlsum_vi_sweep64` | Tóm tắt (Sweep ⊂ Full) | 64 | 22 / 21 / 21 | 637,0 |
| `global_mgsm_vi_250` | Giải toán CoT (Full) | 250 | 85 / 82 / 83 | 74,5 |
| `global_mgsm_vi_sweep64` | Giải toán (Sweep ⊂ Full) | 64 | 22 / 21 / 21 | 73,5 |
| `pilot_vigsm8k_50` | Pilot chọn Thinking (0% rò rỉ) | 50 | 17 / 17 / 16 | 72,5 |
| `longctx_xlsum_{1k..16k}` | Quét ngữ cảnh dài | 24/24/24/16 | — | 1K–16K |
| `global_mgsm_en_sweep64` | Đối chứng Anh–Việt | 64 | 22 / 21 / 21 | Khớp `sample_id` |

- **Làm sạch & chống rò rỉ:** Chuẩn hóa Unicode NFC, LF; lọc trùng nhiều tầng `vi_gsm8k` vs `Global-MGSM` (max Jaccard 4-gram ký tự **0,2086**, từ **0,3846**).
- **Prompt YAML tách rời:** Tắt `--reasoning-parser` để giữ nguyên `<think>...</think>` trong `output_text` và `output_token_ids`.
- **Chuẩn hóa chấm tự động:** Tóm tắt khóa `enable_thinking=false` (`max_tokens=384`); Toán dùng bộ trích xuất 5 tầng + `Decimal` (`Đáp án cuối cùng:` / `Final Answer:`).

<!-- Speaker Notes (Slide 2, ~40s):
Ở phần dữ liệu, nhóm đóng băng trọn bộ benchmark theo chuẩn phân tầng seed 42 để đảm bảo tái lập 100%. Hai tác vụ chính có tính chất entropy trái ngược nhau: tóm tắt tin tức XL-Sum 300 bài dễ đoán nhờ lặp lại cụm từ nguồn, còn giải toán Global-MGSM 250 câu khó đoán ở các bước tính trung gian. Ngoài tập con sweep64 là tập con tuyệt đối của full, nhóm còn lọc trùng nhiều tầng cho 50 câu pilot vi_gsm8k để đạt 0% rò rỉ với Global-MGSM, và bổ sung 64 câu đối chứng tiếng Anh khớp đúng sample_id. Prompt được tách hoàn toàn ra YAML, tắt reasoning-parser của vLLM để bảo toàn trọn vẹn thẻ think phục vụ kiểm chứng exact match.
-->

---

# Slide 3 — Pilot Thinking & Đối chứng Anh–Việt (`MGSM-EN-64`)

<div class="cols">
<div>

### 1. Pilot Thinking (`pilot_vigsm8k_50`, B=1, T=0)

| Cấu hình | Pass@1 (No→Think) | Trunc | Mean τ |
| :--- | :---: | :---: | :---: |
| `base` | 86% → **96%** | 0% / 4% | — |
| `small06b` | 86% → **92%** | 0% / 4% | 4,49 → 4,21 |
| `eagle3` | 86% → **92%** | 0% / 4% | 3,09 → **3,18** |
| `dflash` | 86% → **92%** | 0% / 4% | 3,24 → **3,42** |
| `dspark` | 86% → **92%** | 0% / 4% | 3,51 → **3,88** |

- **+6 đến +10 pp** Pass@1, **0** câu suy giảm, **0%** chữ Hán.
- τ tăng ở cả 3 drafter hiện đại → **Khóa `enable_thinking=true`** (`max_tokens=2048`).

</div>
<div>

### 2. Đối chứng `VI-64` vs. `EN-64` (`BF16`)

| Drafter | Pass@1 VI/EN | Mean τ VI/EN | Speedup |
| :--- | :---: | :---: | :---: |
| `base` | 90,6 / **95,3%** | — | 1,00× / 1,00× |
| `small06b` | 85,9 / **95,3%** | 4,08 / 4,13 | 2,16× / 2,15× |
| `eagle3` | 85,9 / **95,3%** | 3,14 / **3,53** | 2,08× / **2,35×** |
| `dspark` | 85,9 / **95,3%** | 3,77 / **4,19** | 2,98× / **3,32×** |

- `EN-64`: 61/64 đúng, **0** lỗi không cắt cụt, 4,69% cắt cụt (VI: 12,50% trên drafter).
- `EAGLE-3` & `DSpark` tăng **+0,39 / +0,41** τ trên EN; `Small06B` gần bất biến.
- Exact Match `EN-64`: **100%** liên drafter, **0/60** đảo đáp án.

</div>
</div>

<!-- Speaker Notes (Slide 3, ~45s):
Trước khi chạy Bước 1, nhóm thực hiện Pilot 50 câu để quyết định bật hay tắt Thinking mode. Kết quả cho thấy bật thinking tăng Pass@1 từ 6 đến 10 điểm phần trăm mà không làm suy giảm câu nào, tỷ lệ chữ Hán bằng 0, cắt cụt chỉ 4%, và bất ngờ là độ dài chấp nhận τ còn tăng lên ở cả 3 Drafter hiện đại gồm EAGLE-3, DFlash và DSpark. Vì vậy nhóm chốt bật thinking cho tác vụ toán. Bên phải là phép đối chứng chéo ngôn ngữ trên đúng cùng 64 bài Global-MGSM tiếng Anh: độ chính xác tiếng Anh đạt đồng đều 95,3% với 0 lỗi lập luận không cắt cụt, đồng thời hai Drafter dùng biểu diễn ẩn là EAGLE-3 và DSpark tăng rõ rệt cả τ lẫn speedup so với tiếng Việt, trong khi Qwen3-0.6B tiền huấn luyện đa ngữ gần như giữ nguyên tốc độ.
-->

---

# Slide 4 — Kiểm chứng Lossless (3A) & Chất lượng Giải toán (3B)

<div class="cols">
<div>

### Phần 3A — Exact Match (`vllm_api`, B=1, T=0)

| Mức nén | Tác vụ (N) | Seq EM | Med Div | Flip |
| :--- | :--- | :---: | :---: | :---: |
| `BF16` | Sum (300) | 48,67% | 86,0 | — |
| `BF16` | Math (250) | 14,00% | 148,0 | **0/221** |
| `W4A16` | Sum (64) | 48,44% | 77,0 | — |
| `W4A16` | Math (64) | 12,50% | 162,0 | 2/56 |
| `W8A8` | Sum (64) | 0,00% | 22,0 | — |
| `W8A8` | Math (64) | 0,00% | 43,0 | **0/53** |

- **0** lệch vị trí 0; **100,00%** trùng khớp liên drafter ở cả 3 mức nén → sai khác do kernel GEMM vs. GEMV.
- `W4A16` Marlin bám sát `BF16`; `W8A8` INT8 lệch sớm nhưng giữ **0/53** đảo đáp án không cắt cụt.

</div>
<div>

### Phần 3B — `Global-MGSM` Full 250 (B=1, T=0)

| Cấu hình | tok/s | Pass@1 | Trunc | Hồi quy |
| :--- | :---: | :---: | :---: | :---: |
| `BF16 Base` | 75,2 | **88,8%** | 8,0% | — |
| `BF16+DSpark` | 223,6 | 87,2% | 9,6% | **0** |
| `W8A8+DSpark` | 281,6 | **88,0%** | 8,0% | **0** |
| `W4A16+DSpark` | **372,6** | 85,6% | 7,6% | 6 |

- **0,00%** chữ Hán, lặp vòng ≤ 0,40%, **0** lỗi parser trên mẫu không cắt cụt.
- **`W8A8+DSpark`** cân bằng tốt nhất: nhanh **3,75×**, chỉ −0,80 pp, **0** hồi quy mới.
- **`W4A16+DSpark`** nhanh nhất (**4,96×**) nhưng xuất hiện 6 lỗi suy luận nhiều bước/biên mới.

</div>
</div>

<!-- Speaker Notes (Slide 4, ~45s):
Trên Slide 4 là hai kết quả chính của Phần 3A và 3B cho tác vụ Giải toán. Về kiểm chứng lossless, cả 4 Drafter BF16 và cả DSpark so với Small06B ở W4A16 lẫn W8A8 đều trùng nhau 100% từng token và không có bất kỳ mẫu nào lệch tại vị trí 0 — chứng tỏ sai khác với Target-only thuần túy đến từ phép cộng kernel GEMM khi verify K+1 token so với GEMV khi decode 1 token. W4A16 Marlin tích lũy FP16/BF16 nên bám rất sát BF16, còn W8A8 INT8 lệch sớm hơn nhưng vẫn giữ 0 trên 53 mẫu toán không cắt cụt bị đổi đáp án. Sang Phần 3B trên trọn bộ 250 câu Global-MGSM, W8A8 kết hợp DSpark là điểm cân bằng nổi bật nhất khi tăng tốc 3,75 lần so với BF16 Base, đạt 88% Pass@1 với 0 hồi quy lập luận không cắt cụt mới; còn W4A16 kết hợp DSpark đạt tốc độ cao nhất 372,6 tok/s nhưng đánh đổi 3,2 điểm phần trăm do 6 lỗi suy luận nhiều bước và bất đẳng thức biên. Em xin nhường phần tiếp theo cho bạn trình bày kết quả hệ thống và profiling GPU.
-->
