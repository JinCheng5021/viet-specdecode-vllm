# Kiểm chứng Bảo toàn Lossless — Phần 3A Toàn Dự án (BF16 Full + W4A16/W8A8 Sweep64)

## 1. Tổng hợp 16 cặp so khớp vs. Target-only cùng độ chính xác

| Quant | Scope | Task | Drafter | N | Source | Seq EM (%) | Token Match (%) | Min / Mean / Median 1st Div Pos | Pos-0 Divs | Divergent | Answer-Changing (Non-Trunc / Trunc) |
| :--- | :--- | :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `BF16` | `full` | `sum` | `small06b` | 300 | `vllm_api` | 48.67 | 77.22 | 2 / 84.99 / 86.0 | 0 | 154 | N/A |
| `BF16` | `full` | `sum` | `eagle3` | 300 | `vllm_api` | 48.67 | 77.22 | 2 / 84.99 / 86.0 | 0 | 154 | N/A |
| `BF16` | `full` | `sum` | `dflash` | 300 | `vllm_api` | 48.67 | 77.22 | 2 / 84.99 / 86.0 | 0 | 154 | N/A |
| `BF16` | `full` | `sum` | `dspark` | 300 | `vllm_api` | 48.67 | 77.22 | 2 / 84.99 / 86.0 | 0 | 154 | N/A |
| `BF16` | `full` | `math` | `small06b` | 250 | `vllm_api` | 14.00 | 31.12 | 6 / 189.04 / 148.0 | 0 | 215 | 13 (0 / 13) |
| `BF16` | `full` | `math` | `eagle3` | 250 | `vllm_api` | 14.00 | 31.12 | 6 / 189.04 / 148.0 | 0 | 215 | 13 (0 / 13) |
| `BF16` | `full` | `math` | `dflash` | 250 | `vllm_api` | 14.00 | 31.12 | 6 / 189.04 / 148.0 | 0 | 215 | 13 (0 / 13) |
| `BF16` | `full` | `math` | `dspark` | 250 | `vllm_api` | 14.00 | 31.12 | 6 / 189.04 / 148.0 | 0 | 215 | 13 (0 / 13) |
| `W4A16` | `sweep64` | `sum` | `dspark` | 64 | `vllm_api` | 48.44 | 76.18 | 18 / 82.67 / 77.0 | 0 | 33 | N/A |
| `W4A16` | `sweep64` | `sum` | `small06b` | 64 | `vllm_api` | 48.44 | 76.18 | 18 / 82.67 / 77.0 | 0 | 33 | N/A |
| `W4A16` | `sweep64` | `math` | `dspark` | 64 | `vllm_api` | 12.50 | 28.91 | 10 / 184.32 / 162.0 | 0 | 56 | 7 (2 / 5) |
| `W4A16` | `sweep64` | `math` | `small06b` | 64 | `vllm_api` | 12.50 | 28.91 | 10 / 184.32 / 162.0 | 0 | 56 | 7 (2 / 5) |
| `W8A8` | `sweep64` | `sum` | `dspark` | 64 | `vllm_api` | 0.00 | 26.04 | 2 / 34.88 / 22.0 | 0 | 64 | N/A |
| `W8A8` | `sweep64` | `sum` | `small06b` | 64 | `vllm_api` | 0.00 | 26.04 | 2 / 34.88 / 22.0 | 0 | 64 | N/A |
| `W8A8` | `sweep64` | `math` | `dspark` | 64 | `vllm_api` | 0.00 | 10.58 | 6 / 67.16 / 43.0 | 0 | 64 | 5 (0 / 5) |
| `W8A8` | `sweep64` | `math` | `small06b` | 64 | `vllm_api` | 0.00 | 10.58 | 6 / 67.16 / 43.0 | 0 | 64 | 5 (0 / 5) |

## 2. Đối chiếu liên Drafter (`small06b` làm tham chiếu cùng độ chính xác)

| Quant | Scope | Task | Drafter vs. `small06b` | N | Source | Seq Exact Match (%) | Token Match (%) |
| :--- | :--- | :--- | :--- | :---: | :--- | :---: | :---: |
| `BF16` | `full` | `sum` | `eagle3` | 300 | `vllm_api` | 100.00 | 100.00 |
| `BF16` | `full` | `sum` | `dflash` | 300 | `vllm_api` | 100.00 | 100.00 |
| `BF16` | `full` | `sum` | `dspark` | 300 | `vllm_api` | 100.00 | 100.00 |
| `BF16` | `full` | `math` | `eagle3` | 250 | `vllm_api` | 100.00 | 100.00 |
| `BF16` | `full` | `math` | `dflash` | 250 | `vllm_api` | 100.00 | 100.00 |
| `BF16` | `full` | `math` | `dspark` | 250 | `vllm_api` | 100.00 | 100.00 |
| `W4A16` | `sweep64` | `sum` | `dspark` | 64 | `vllm_api` | 100.00 | 100.00 |
| `W4A16` | `sweep64` | `math` | `dspark` | 64 | `vllm_api` | 100.00 | 100.00 |
| `W8A8` | `sweep64` | `sum` | `dspark` | 64 | `vllm_api` | 100.00 | 100.00 |
| `W8A8` | `sweep64` | `math` | `dspark` | 64 | `vllm_api` | 100.00 | 100.00 |

## 3. Phân tích sai khác kernel theo độ chính xác (`BF16` vs. `W4A16` vs. `W8A8`)

- **Bằng chứng độc lập kiến trúc Drafter:** Toàn bộ 4 Drafter ở `BF16` và cả `dspark` vs. `small06b` ở `W4A16`/`W8A8` đạt **100.00% Seq EM** khi so chéo lẫn nhau (0 mẫu lệch giữa các Drafter), đồng thời **0 mẫu nào lệch tại vị trí `0`** trên tất cả 16 cặp (prefill đồng nhất 100%).
- **`W4A16` (Marlin FP16/BF16 accumulation) tái lập sát `BF16`:** Tỷ lệ khớp chuỗi trên `sweep64` đạt `48.44%` (Tóm tắt, `76.18%` token match) và `12.50%` (Toán, `28.91%` token match), do bước giải mã vẫn tích lũy dấu phẩy động 16-bit khi chuyển từ GEMV (`M=1`) sang GEMM (`M=K+1`).
- **`W8A8` (CUTLASS INT8) lệch sớm hơn nhưng giữ nguyên đáp án không cắt cụt:** Do lượng tử hóa kích hoạt/tích lũy INT8 nhạy hơn với kích thước batch xác minh `M=K+1`, `Seq EM` giảm về `0.00%` (vị trí lệch trung vị `22.0` ở Tóm tắt và `43.0` ở Toán), song trên toàn bộ các mẫu Toán hoàn tất không bị cắt cụt, **0/53 mẫu bị đảo đáp án cuối**.

## 4. Kiểm tra định tính các mẫu lệch tiêu biểu theo từng cặp `(Quant, Task)`

### `BF16` (full) — `bf16__dspark__k7__b1__ctxstd__cg__t0__sum` vs. `bf16__base__k0__b1__ctxstd__cg__t0__sum` (154/300 mẫu lệch)

- **`xlsum_0007`** (`first_div_pos=2`, spec_tok=128688, ref_tok=64061):
  - Spec: `Google được sáng lập bởi Sergey Brin và Larry Page khi họ còn học đại học, xuất hiện vào thời điểm thị trường công nghệ đang suy thoái sau cơn sốt dot-com. Với ưu điểm đơn giản, nhanh chóng và hiệu qu...`
  - Ref:  `Google được thành lập và phát triển bởi Sergey Brin và Larry Page vào thời điểm thị trường công nghệ đang trong giai đoạn suy thoái sau cơn sốt dot-com. Dù xuất hiện trong một thị trường cạnh tranh kh...`
- **`xlsum_0081`** (`first_div_pos=3`, spec_tok=130179, ref_tok=47742):
  - Spec: `Ông Bush mô tả cuộc hội đàm với Chủ tịch Hồ Cẩm Đào là thân thiện, dù hai bên đã trao đổi về các vấn đề nhạy cảm như tự do tôn giáo, biến đổi khí hậu và an toàn sản phẩm. Cuộc gặp diễn ra bên lề hội n...`
  - Ref:  `Ông Bush và Chủ tịch Hồ Cẩm Đào đã có cuộc hội đàm thân thiện bên lề hội nghị Apec tại Sydney, trong đó hai bên đề cập đến các vấn đề nhạy cảm như tự do tôn giáo, thay đổi khí hậu và an toàn sản phẩm....`
- **`xlsum_0179`** (`first_div_pos=3`, spec_tok=595, ref_tok=79126):
  - Spec: `Ông Obama kêu gọi Iran ký thỏa thuận hạt nhân trong thông điệp nhân dịp Năm mới của Iran, nhấn mạnh đây là cơ hội hiếm có để cải thiện quan hệ hai nước. Sáu cường quốc gồm Mỹ, Trung Quốc, Nga, Anh, Đứ...`
  - Ref:  `Ông Obama đã gửi thông điệp video nhân dịp Năm mới của Iran, kêu gọi hai nước tận dụng cơ hội hiếm có để đạt được thỏa thuận hạt nhân, nhằm hướng tới một tương lai hòa bình. Hiện sáu cường quốc đang đ...`
- **`xlsum_0012`** (`first_div_pos=4`, spec_tok=128377, ref_tok=128804):
  - Spec: `Bảy người đã tự tử trong một vụ việc được phát hiện tại vùng ngoại ô phía tây Tokyo, trong đó bảy người được tìm thấy trong xe tải và hai người khác trong xe hơi, tất cả đều trong độ tuổi đôi mươi. Cả...`
  - Ref:  `Bảy người đã tử vong trong một vụ tự tử tập thể tại vùng ngoại ô phía tây Tokyo, trong khi hai thi thể khác được tìm thấy ở một chiếc xe hơi. Các nạn nhân, gồm bốn nam và ba nữ trong độ tuổi đôi mươi,...`
- **`xlsum_0224`** (`first_div_pos=5`, spec_tok=7777, ref_tok=128253):
  - Spec: `Bài báo phân tích nguy cơ bóng đá Việt Nam sẽ mất HLV Park Hang-seo nếu không gia hạn hợp đồng và nâng mức lương. Dư luận trong nước và báo chí Hàn Quốc bày tỏ lo ngại vì mức lương 22.000 USD/tháng củ...`
  - Ref:  `Bài báo phân tích những rủi ro mà bóng đá Việt Nam có thể gặp phải nếu mất đi HLV Park Hang-seo, người đã đóng vai trò then chốt trong thành công của đội tuyển. Dư luận đang lo ngại về việc VFF chưa k...`
- **`xlsum_0214`** (`first_div_pos=6`, spec_tok=128289, ref_tok=128277):
  - Spec: `Bài báo đề cập đến việc quốc tế gặp khó khăn trong việc sử dụng tên "Biển Đông" do sự tranh chấp về tên gọi vùng biển giữa nhiều quốc gia như Hàn Quốc, Nhật Bản, Bắc Triều Tiên và Trung Quốc. Vùng biể...`
  - Ref:  `Bài báo đề cập đến sự tranh chấp về tên gọi của một vùng biển ở Đông Bắc Á, nơi có sự cạnh tranh giữa Hàn Quốc, Nhật Bản và Bắc Triều Tiên, với các tên gọi khác nhau như 'East Sea', 'Sea of Japan', 'E...`
- **`xlsum_0040`** (`first_div_pos=8`, spec_tok=128467, ref_tok=132242):
  - Spec: `Độc giả Phan bày tỏ sự cảm động trước những lời lên tiếng của Nguyễn Tiến Trung, đồng thời bày tỏ sự hoài nghi và băn khoăn về niềm tin vào đất nước và Đảng, cho rằng giáo dục hiện nay thiếu tính khác...`
  - Ref:  `Độc giả Phan bày tỏ sự xúc động trước những lời lên tiếng của Nguyễn Tiến Trung, đồng thời bày tỏ sự hoài nghi và băn khoăn về niềm tin vào đất nước và Đảng, cho rằng giáo dục hiện nay thiếu tính khác...`
- **`xlsum_0241`** (`first_div_pos=11`, spec_tok=86139, ref_tok=128300):
  - Spec: `Người dân Đồng Tâm đã tổ chức cuộc họp lớn vào ngày 27/8 để khẳng định quyền sở hữu đất nông nghiệp của họ và bày tỏ quyết tâm bảo vệ đất đai bất chấp mọi hậu quả. Nhiều người dân đã nhận được giấy tr...`
  - Ref:  `Người dân Đồng Tâm đã tổ chức cuộc họp lớn ngày 27/8 để khẳng định quyền sở hữu đất nông nghiệp của họ và bày tỏ quyết tâm bảo vệ đất đai bất chấp mọi hậu quả. Nhiều người dân đã nhận được giấy triệu ...`
- **`xlsum_0187`** (`first_div_pos=12`, spec_tok=128272, ref_tok=128269):
  - Spec: `Máy bay của hãng Kogalymavia rơi tại Sinai vào ngày 31/10, chở 224 người, đa số là người Nga. Các chuyên gia Nga và Ai Cập cho rằng chưa thể kết luận chính xác nguyên nhân, trong khi Anh quốc tạm dừng...`
  - Ref:  `Máy bay của hãng Kogalymavia rơi ở Sinai vào ngày 31/10, chở 224 người, đa số là người Nga. Các chuyên gia Nga và Ai Cập cho rằng chưa thể kết luận chính xác nguyên nhân, trong khi Anh quốc tạm dừng c...`
- **`xlsum_0111`** (`first_div_pos=14`, spec_tok=53037, ref_tok=128290):
  - Spec: `Chính phủ Nhật Bản lần đầu tiên sau bảy năm dự báo không tăng trưởng GDP trong năm 2009, điều chỉnh dự báo tăng trưởng năm tài khoá hiện tại xuống còn 0,8% thay vì 1,3%. Ngân hàng Nhật Bản cắt giảm lã...`
  - Ref:  `Chính phủ Nhật Bản lần đầu tiên sau bảy năm dự báo năm 2009 sẽ không có tăng trưởng GDP, sau khi điều chỉnh dự báo tăng trưởng năm tài khoá hiện tại xuống còn 0,8% thay vì 1,3%. Ngân hàng Nhật Bản cắt...`

### `BF16` (full) — `bf16__dspark__k7__b1__ctxstd__cg__t0__math` vs. `bf16__base__k0__b1__ctxstd__cg__t0__math` (215/250 mẫu lệch)

- **`mgsm_0088`** (`first_div_pos=10`, spec_tok=419, ref_tok=46037 | `spec_pred=None`, `ref_pred=9360`, `answer_changed=True`, `trunc=(True,False)`):
  - Spec: `<think>
Okay, let's try to figure out this problem step by step. So, Sylvie has been working at the company for 5 years, and she just got a raise. The company gives a 10% raise every year for those wh...`
  - Ref:  `<think>
Okay, let's try to figure out Sylvie's salary after three more years. So, the problem says that the company pays each employee $600 a month. Then, there's a policy where after five years of wo...`
- **`mgsm_0148`** (`first_div_pos=15`, spec_tok=2055, ref_tok=5512 | `spec_pred=75`, `ref_pred=None`, `answer_changed=True`, `trunc=(False,True)`):
  - Spec: `<think>
Okay, let's try to solve this problem step by step. So, Debra is observing a hive and counting how many bees come and go in a day. The question is asking how many bees returned to the hive in ...`
  - Ref:  `<think>
Okay, let's try to solve this problem step by step. First, I need to understand what's happening with the bees over the 6-hour periods mentioned. Let me break down the information given.

So, ...`
- **`mgsm_0175`** (`first_div_pos=49`, spec_tok=369, ref_tok=311 | `spec_pred=95`, `ref_pred=None`, `answer_changed=True`, `trunc=(False,True)`):
  - Spec: `...ato takes the same amount of time to peel and cut. So first, I need to figure out how long it takes for each potato.

He takes 1.5 minutes to peel one potato. Wait, 1.5 minutes is 90 seconds. Then, cu...`
  - Ref:  `...ato takes the same amount of time to peel and cut. So first, I need to figure out how long it takes to peel one potato and how long to cut it.

The problem states that peeling one potato takes 1.5 min...`
- **`mgsm_0134`** (`first_div_pos=65`, spec_tok=3783, ref_tok=902 | `spec_pred=None`, `ref_pred=13`, `answer_changed=True`, `trunc=(True,False)`):
  - Spec: `...lked 4 miles. That's given. Then on Tuesday, he walked 6 times the distance he did on Monday. Wait, wait, no, wait. Wait, the problem says "Vào thứ Ba, anh ấy đã đi bộ gấp 6 lần so với số dặm anh ấy đ...`
  - Ref:  `...lked 4 miles. That's given. Then on Tuesday, he walked 6 times the distance he did on Monday. Wait, no, wait. Wait, the problem says "Vào thứ Ba, anh ấy đã đi bộ gấp 6 lần so với số dặm anh ấy đã đi v...`
- **`mgsm_0090`** (`first_div_pos=103`, spec_tok=700, ref_tok=220 | `spec_pred=18`, `ref_pred=None`, `answer_changed=True`, `trunc=(False,True)`):
  - Spec: `...me to the party. Since 1/4 of the invited guests don't show up, that means 3/4 of them do come. So, out of 16 invited, 1/4 don't come. Let me calculate that. 16 divided by 4 is 4. So 4 people don't co...`
  - Ref:  `...me to the party. Since 1/4 of the invited guests don't show up, that means 3/4 of them do come. So, 16 guests invited, 1/4 don't come. Let me calculate that. 1/4 of 16 is 4, right? So 16 minus 4 is 12...`
- **`mgsm_0115`** (`first_div_pos=112`, spec_tok=88154, ref_tok=429 | `spec_pred=None`, `ref_pred=6`, `answer_changed=True`, `trunc=(True,False)`):
  - Spec: `...Brittany." Translating that, it means Jamal's phone can hold more than 6 times the number of photos Brittany's phone can hold. Wait, but the exact wording is "nhiều hơn 6 lần", which might mean "more ...`
  - Ref:  `...Brittany." Translating that, it means Jamal's phone can hold more than 6 times the number of photos that Brittany's phone can hold. Wait, but the exact wording is "nhiều hơn 6 lần", which might mean "...`
- **`mgsm_0013`** (`first_div_pos=119`, spec_tok=653, ref_tok=12564 | `spec_pred=13`, `ref_pred=7`, `answer_changed=True`, `trunc=(False,True)`):
  - Spec: `...om selling the lemons. Each year, he gets 7 lemons, each sold for $1.5. So 7 times 1.5 is... let me do that. 7 * 1.5 equals 10.5 dollars per year. So each year, he makes $10.5 from selling lemons.

Bu...`
  - Ref:  `...om selling the lemons. Each year, he gets 7 lemons, each sold for $1.5. So 7 times 1.5 is... let me compute that. 7 * 1.5 equals 10.5 dollars per year. So each year, he makes $10.5 from selling lemons...`
- **`mgsm_0038`** (`first_div_pos=143`, spec_tok=566, ref_tok=421 | `spec_pred=20`, `ref_pred=2`, `answer_changed=True`, `trunc=(True,False)`):
  - Spec: `... games at $20 each and has $5 remaining. The question is asking how many Lego sets he has left. But he sold all his Lego sets, right? So if he sold all 13, he should have zero left. But that seems too...`
  - Ref:  `... games at $20 each and has $5 remaining. The question is asking how many Lego sets he has left. But if he sold all his Lego sets, then he should have none left. But that seems conflicting. Maybe I mis...`
- **`mgsm_0222`** (`first_div_pos=184`, spec_tok=476, ref_tok=892 | `spec_pred=None`, `ref_pred=90`, `answer_changed=True`, `trunc=(True,False)`):
  - Spec: `...t of the remaining water as rainwater. Wait, does that mean she collects twice the remaining water, or that the collected rainwater is twice the remaining? Let me read that part again: "có thể thu thậ...`
  - Ref:  `...t of the remaining water as rainwater. Wait, does that mean she collects twice the remaining water, which would be 2 times 30 liters? So, 2 * 30 = 60 liters. But where does this collected rainwater go...`
- **`mgsm_0206`** (`first_div_pos=231`, spec_tok=12205, ref_tok=5221 | `spec_pred=93`, `ref_pred=98`, `answer_changed=True`, `trunc=(True,False)`):
  - Spec: `... required sixth test score, I need to consider that she will drop the lowest of the six. So, if she scores a certain value on the sixth test, the lowest score could be 71 or the sixth test's score. Bu...`
  - Ref:  `... required sixth test score, I need to consider that she will drop the lowest of the six. So, if she gets a score higher than 71 on the sixth test, then the lowest score would still be 71. If she gets ...`

### `W4A16` (sweep64) — `w4a16__dspark__k7__b1__ctxstd__cg__t0__sum` vs. `w4a16__base__k0__b1__ctxstd__cg__t0__sum` (33/64 mẫu lệch)

- **`xlsum_0280`** (`first_div_pos=18`, spec_tok=128564, ref_tok=128265):
  - Spec: `Chánh văn phòng Nội các Nhật Bản Yoshihide Suga xác nhận biết về tin tức cuộc gặp bí mật giữa quan chức tình báo Nhật và Bắc Hàn nhưng từ chối bình luận thay mặt chính phủ. Cuộc gặp được cho là bàn về...`
  - Ref:  `Chánh văn phòng Nội các Nhật Bản Yoshihide Suga xác nhận biết về tin tức về cuộc gặp bí mật giữa quan chức tình báo Nhật và Bắc Hàn nhưng từ chối bình luận thay mặt chính phủ. Cuộc gặp được cho là bàn...`
- **`xlsum_0004`** (`first_div_pos=20`, spec_tok=128603, ref_tok=128526):
  - Spec: `Cục Dự trữ liên bang Mỹ đã quyết định giữ nguyên lãi suất ở mức 1% trong báo cáo tháng 12, dựa trên dữ liệu sản xuất không tăng như kỳ vọng. Quyết định này được đưa ra với sự nhất trí của Ủy ban Thị t...`
  - Ref:  `Cục Dự trữ liên bang Mỹ đã quyết định giữ nguyên lãi suất ở mức 1% trong tháng 12, dựa trên báo cáo sản xuất không tăng như kỳ vọng. Quyết định này được đưa ra với sự nhất trí của Ủy ban Thị trường mở...`
- **`xlsum_0248`** (`first_div_pos=22`, spec_tok=134143, ref_tok=135153):
  - Spec: `Việt Nam đứng thứ 48 trong Chỉ số Vốn Con người của Ngân hàng Thế giới, chỉ xếp sau nhiều nước trong khu vực Đông Nam Á, với điểm số 0.67, thấp hơn nhiều so với Singapore (0.88) và mức trung bình toàn...`
  - Ref:  `Việt Nam đứng thứ 48 trong Chỉ số Vốn Con người của Ngân hàng Thế giới, chỉ kém Singapore trong khu vực ASEAN, với điểm số 0.67, thấp hơn mức trung bình toàn cầu 0.57. Chỉ số này đánh giá tiềm năng ph...`
- **`xlsum_0224`** (`first_div_pos=26`, spec_tok=128475, ref_tok=11):
  - Spec: `Dư luận đang lo ngại về nguy cơ mất đi HLV Park Hang-seo nếu VFF không gia hạn hợp đồng hoặc nâng mức lương, khi ông chỉ nhận 22.000 USD/tháng, thấp hơn nhiều so với các HLV của Indonesia, Thái Lan ha...`
  - Ref:  `Dư luận đang lo ngại về nguy cơ mất đi HLV Park Hang-seo nếu VFF không gia hạn hợp đồng, bởi mức lương 22.000 USD/tháng của ông thấp hơn nhiều so với các HLV cùng khu vực. Nhiều người cho rằng ông xứn...`
- **`xlsum_0094`** (`first_div_pos=31`, spec_tok=13, ref_tok=11):
  - Spec: `Việt Nam dự kiến giảm 22% lượng xuất khẩu gạo trong năm nay, theo kịp các nước như Ấn Độ và Ai Cập. Chính phủ muốn ổn định giá cả trong nước trước bối cảnh giá gạo thế giới tăng mạnh do nhu cầu cao và...`
  - Ref:  `Việt Nam dự kiến giảm 22% lượng xuất khẩu gạo trong năm nay, theo kịp các nước như Ấn Độ và Ai Cập, nhằm ổn định giá cả trong nước trước tình hình giá gạo thế giới tăng mạnh. Tuy nhiên, việc cắt giảm ...`
- **`xlsum_0187`** (`first_div_pos=34`, spec_tok=128251, ref_tok=62029):
  - Spec: `Máy bay của hãng Kogalymavia rơi ở Sinai vào ngày 31/10, chở 224 người, đa số là người Nga. Anh quốc tạm dừng các chuyến bay đến và đi từ Sharm el-Sheikh và nghi ngờ có thiết bị nổ trên máy bay, nhưng...`
  - Ref:  `Máy bay của hãng Kogalymavia rơi ở Sinai vào ngày 31/10, chở 224 người, đa số là công dân Nga. Anh quốc tạm dừng các chuyến bay đến và đi từ Sharm el-Sheikh và nghi ngờ có thiết bị nổ trên máy bay, tu...`
- **`xlsum_0083`** (`first_div_pos=39`, spec_tok=128300, ref_tok=128367):
  - Spec: `...o là Osama Bin Laden, đây là video đầu tiên của ông trong ba năm qua, được phát trước kỷ niệm 6 năm ngày 11/9. Trong video, Bin Laden chỉ trích chiến dịch Iraq và kêu gọi người Mỹ chuyển sang đạo Hồi,...`
  - Ref:  `...o là Osama Bin Laden, đây là video đầu tiên của ông trong ba năm qua, được phát trước kỷ niệm 6 năm vụ tấn công 11/9. Trong video, Bin Laden chỉ trích chiến dịch Iraq và kêu gọi người Mỹ chuyển sang đ...`
- **`xlsum_0188`** (`first_div_pos=39`, spec_tok=23686, ref_tok=128289):
  - Spec: `...hận định bài phát biểu của ông Tập Cận Bình trước Quốc hội Việt Nam không đề cập đến cam kết nào về tranh chấp chủ quyền biển đảo, thay vào đó tập trung nhấn mạnh tình cảm hữu nghị và hợp tác giữa hai...`
  - Ref:  `...hận định bài phát biểu của ông Tập Cận Bình trước Quốc hội Việt Nam không đề cập đến cam kết nào về việc tôn trọng chủ quyền biển đảo của Việt Nam, thay vào đó tập trung nhấn mạnh tình cảm hữu nghị và...`
- **`xlsum_0050`** (`first_div_pos=40`, spec_tok=128329, ref_tok=69086):
  - Spec: `...p Quốc lên án Hội Đồng Bảo An đã hành xử theo kiểu "gangster" và coi áp lực từ Mỹ là "tuyên chiến", đồng thời bày tỏ sự phản đối trước khi gây huyên náo cuộc họp. Nghị quyết 1718 được thông qua, áp đặ...`
  - Ref:  `...p Quốc lên án Hội Đồng Bảo An đã hành xử theo kiểu "gangster" và coi áp lực từ Mỹ là "tuyên chiến", trong khi nghị quyết 1718 về trừng phạt được thông qua nhưng Trung Quốc và Nga bày tỏ quan ngại. Mỹ ...`
- **`xlsum_0079`** (`first_div_pos=46`, spec_tok=128447, ref_tok=128263):
  - Spec: `...t hại nghiêm trọng với ít nhất 111 người chết tại khu vực Caribbe. Bão mạnh cấp năm với sức gió lên tới 255 km/giờ, sau khi suy yếu xuống cấp ba trước khi vào đất liền. Nhiều khu du lịch ở Mexico thoá...`
  - Ref:  `...t hại nghiêm trọng với ít nhất 111 người chết tại khu vực Caribbe. Bão mạnh cấp năm với sức gió lên đến 255 km/giờ, sau khi suy yếu xuống cấp ba trước khi vào đất liền. Nhiều khu du lịch gần Cancun th...`

### `W4A16` (sweep64) — `w4a16__dspark__k7__b1__ctxstd__cg__t0__math` vs. `w4a16__base__k0__b1__ctxstd__cg__t0__math` (56/64 mẫu lệch)

- **`mgsm_0160`** (`first_div_pos=22`, spec_tok=566, ref_tok=11 | `spec_pred=6`, `ref_pred=9`, `answer_changed=True`, `trunc=(False,False)`):
  - Spec: `<think>
Okay, let's see. Finn is observing 11 tadpoles in the pond. Then he notices 6 of them coming out from hiding under a lily pad. After that, he sees 2 of them hiding under a rock. The question i...`
  - Ref:  `<think>
Okay, let's see. Finn is observing 11 tadpoles in the pond. Then, 6 of them come out from hiding under a lily pad. After that, 2 of them hide under a rock. The question is, how many tadpoles c...`
- **`mgsm_0065`** (`first_div_pos=158`, spec_tok=429, ref_tok=1340 | `spec_pred=150`, `ref_pred=300`, `answer_changed=True`, `trunc=(False,False)`):
  - Spec: `...up the tank and then drove 100 miles, and now she needs 4 gallons to fill it again, that might mean that the tank was empty when she started driving, and she used 4 gallons to get to the current point...`
  - Ref:  `...up the tank and then drove 100 miles, and now she needs 4 gallons to fill it again, that might mean she used 4 gallons. Wait, but the tank can hold 12 gallons. So if she filled it up, drove 100 miles,...`
- **`mgsm_0237`** (`first_div_pos=86`, spec_tok=911, ref_tok=13 | `spec_pred=None`, `ref_pred=31`, `answer_changed=True`, `trunc=(True,False)`):
  - Spec: `...they run out of ink, how many total pens will he have?

Hmm, so first, he buys 25 pens. Let me think about how the process works. Each time he uses a pen until it's empty, then he can exchange 5 empty...`
  - Ref:  `...they run out of ink, how many total pens will he have?

Hmm, so first, he buys 25 pens. Let me think. Each time he uses a pen until it's empty, then he can exchange 5 empty pens for 1 new one. So the ...`
- **`mgsm_0134`** (`first_div_pos=132`, spec_tok=124185, ref_tok=60257 | `spec_pred=13`, `ref_pred=None`, `answer_changed=True`, `trunc=(False,True)`):
  - Spec: `...d.

Now, the total distance from Monday to Wednesday (thứ Tư) is 41 miles. Wait, the problem says "từ thứ Hai đến thứ Tư" which is Monday to Wednesday? Wait, no, in Vietnamese, "thứ Hai" is Monday, "t...`
  - Ref:  `...d.

Now, the total distance from Monday to Wednesday (thứ Tư) is 41 miles. Wait, the problem says "tổng số dặm từ thứ Hai đến thứ Tư là 41 dặm." So that's Monday, Tuesday, and Wednesday? Wait, no. Wai...`
- **`mgsm_0003`** (`first_div_pos=221`, spec_tok=3363, ref_tok=19257 | `spec_pred=70000`, `ref_pred=None`, `answer_changed=True`, `trunc=(False,True)`):
  - Spec: `...ngôi nhà lên 150%", which translates to "increases the value of the house by 150%". So I think that means the original value of the house after repairs? Or maybe the original value before repairs?

Wa...`
  - Ref:  `...ngôi nhà lên 150%", which translates to "increases the value of the house by 150%". So I think that refers to the original value before any repairs. Wait, but the original value might be the purchase ...`
- **`mgsm_0140`** (`first_div_pos=245`, spec_tok=51033, ref_tok=1075 | `spec_pred=12`, `ref_pred=None`, `answer_changed=True`, `trunc=(True,True)`):
  - Spec: `...our times more than blue. But then the question is, if there are 12 blue, how many pink? That seems conflicting. Maybe the original problem is structured differently. Let me parse the first sentence a...`
  - Ref:  `...our times more than blue. But then the question is, if there are 12 blue, how many pink? That seems like maybe the first part is a premise, but maybe the problem is structured differently. Let me pars...`
- **`mgsm_0242`** (`first_div_pos=562`, spec_tok=92014, ref_tok=3983 | `spec_pred=1`, `ref_pred=None`, `answer_changed=True`, `trunc=(True,True)`):
  - Spec: `...s read by both, considering that each person reads all the books they have, including the other's?

Alternatively, maybe the question is about the total number of unique books they have read. But sinc...`
  - Ref:  `...s read by both, considering that each person reads all the books they have, including the other's?

But maybe the question is simpler. If they read each other's books and their own, then the total num...`
- **`mgsm_0192`** (`first_div_pos=10`, spec_tok=2727, ref_tok=374 | `spec_pred=5`, `ref_pred=5`, `answer_changed=False`, `trunc=(False,False)`):
  - Spec: `<think>
Okay, let's see. The problem says that each duck needs 3.5 pounds of insects per week to survive. There are ten ducks in the flock. We need to find out how many pounds of insects they need eac...`
  - Ref:  `<think>
Okay, let's see. The problem is about how much food a group of ducks needs. So, the question is, if each duck needs 3.5 pounds of insects per week to survive, and there are ten ducks, how many...`
- **`mgsm_0061`** (`first_div_pos=14`, spec_tok=448, ref_tok=315 | `spec_pred=17`, `ref_pred=17`, `answer_changed=False`, `trunc=(False,False)`):
  - Spec: `<think>
Okay, let's see. The problem is about a basket with 25 oranges. We need to find out how many are good. The information given is that there's 1 bad orange, 20% are unripe, 2 are sour, and the r...`
  - Ref:  `<think>
Okay, let's see. The problem is about a basket of oranges. There are 25 oranges in total. The question is asking how many are good. Let me break down the information given.

First, there's 1 b...`
- **`mgsm_0045`** (`first_div_pos=17`, spec_tok=8886, ref_tok=1752 | `spec_pred=20`, `ref_pred=20`, `answer_changed=False`, `trunc=(False,False)`):
  - Spec: `<think>
Okay, let's see. Charlie wants to sell beeswax candles. Each pound of beeswax can make 10 skinny candles. The cost for one pound of beeswax and wick is $10.00. If he sells each candle for $2.0...`
  - Ref:  `<think>
Okay, let's see. Charlie wants to sell beeswax candles. For each pound of beeswax, he can make 10 tapers. The cost of one pound of beeswax and wick is $10.00. If he sells each taper for $2.00,...`

### `W8A8` (sweep64) — `w8a8__dspark__k7__b1__ctxstd__cg__t0__sum` vs. `w8a8__base__k0__b1__ctxstd__cg__t0__sum` (64/64 mẫu lệch)

- **`xlsum_0061`** (`first_div_pos=2`, spec_tok=62029, ref_tok=128251):
  - Spec: `Hai công dân Đức Karl Heinz Henning và Sigwart Eugen bị kết án tù 28 và 12 năm vì tội buôn người và thực hiện hành vi tình dục bạo lực với các bé gái Việt Nam tại Campuchia. Họ bị bắt hồi tháng Tám nă...`
  - Ref:  `Hai người Đức Karl Heinz Henning và Sigwart Eugen bị kết án tù 28 và 12 năm vì tội buôn người và thực hiện hành vi tình dục bạo lực với các bé gái Việt Nam. Họ bị bắt hồi tháng Tám năm ngoái trong một...`
- **`xlsum_0081`** (`first_div_pos=3`, spec_tok=130179, ref_tok=47742):
  - Spec: `Ông Bush mô tả cuộc hội đàm với Chủ tịch Hồ Cẩm Đào là thân thiện và thoải mái, dù hai bên đã thảo luận các vấn đề nhạy cảm như tự do tôn giáo, biến đổi khí hậu và an toàn sản phẩm. Cuộc gặp diễn ra b...`
  - Ref:  `Ông Bush và Chủ tịch Hồ Cẩm Đào đã có cuộc hội đàm thân thiện tại Apec, đề cập đến các vấn đề như tự do tôn giáo, thay đổi khí hậu và an toàn sản phẩm, dù vẫn chưa công bố chi tiết. Ông Bush nhận xét ...`
- **`xlsum_0179`** (`first_div_pos=3`, spec_tok=595, ref_tok=79126):
  - Spec: `Ông Obama kêu gọi Iran ký thỏa thuận hạt nhân trong thông điệp nhân dịp Năm mới của Iran, nhấn mạnh đây là cơ hội hiếm có để cải thiện quan hệ hai nước. Hiện sáu cường quốc đang đàm phán với Iran nhằm...`
  - Ref:  `Ông Obama đã gửi thông điệp video nhân dịp Năm mới của Iran, kêu gọi hai nước tận dụng cơ hội hiện tại để đạt được thỏa thuận hạt nhân, đồng thời nhấn mạnh tầm quan trọng của một giải pháp hòa bình. H...`
- **`xlsum_0224`** (`first_div_pos=3`, spec_tok=128348, ref_tok=69086):
  - Spec: `Dư luận đang lo ngại về khả năng thầy Park Hang-seo rời đi sau khi hợp đồng hiện tại còn hiệu lực đến năm 2020, do mức lương 22.000 USD/tháng của ông thấp hơn nhiều so với các HLV cùng khu vực. Nhiều ...`
  - Ref:  `Dư luận trong nước đang lo ngại về khả năng thầy Park Hang-seo rời đi do mức lương thấp so với các HLV cùng khu vực, khiến nhiều người hâm mộ mong muốn VFF nhanh chóng gia hạn hợp đồng với ông. Mức lư...`
- **`xlsum_0079`** (`first_div_pos=4`, spec_tok=133270, ref_tok=136008):
  - Spec: `Bão Dean đã tấn công vào khu vực duyên hải Mexico, suy yếu xuống cấp ba trước khi đổ bộ, nhưng vẫn gây thiệt hại nghiêm trọng tại Jamaica và khu vực biên giới Mexico-Belize. Nhiều khu du lịch tránh đư...`
  - Ref:  `Bão Dean đã đổ bộ vào khu vực biên giới Mexico - Belize, gây thiệt hại nghiêm trọng với sức gió lên tới 255 km/giờ, làm lật nóc nhà, bật rễ cây và xô đổ cột điện. Nhiều khu du lịch gần Cancun đã tránh...`
- **`xlsum_0016`** (`first_div_pos=5`, spec_tok=134311, ref_tok=128564):
  - Spec: `Ukraine đang tiến hành bầu cử giữa kỳ với hai ứng cử viên chính là Viktor Yushchenko, đại diện cho xu hướng dân chủ thân phương Tây, và Viktor Yanukovych, đương kim thủ tướng được Nga và các phe ủng h...`
  - Ref:  `Ukraine đang tiến hành cuộc bầu cử giữa kỳ với hai ứng cử viên chính là Viktor Yushchenko, đại diện cho xu hướng dân chủ thân phương Tây, và Viktor Yanukovych, đương kim thủ tướng được Nga và các phe ...`
- **`xlsum_0104`** (`first_div_pos=5`, spec_tok=128350, ref_tok=85852):
  - Spec: `Bão Ike đã mạnh lên với sức gió lên đến 215 km/giờ khi tiến gần Bahamas và quần đảo Turks và Caicos, khiến chính quyền địa phương ra cảnh báo và yêu cầu người dân di chuyển khỏi vùng đất thấp. Cơn bão...`
  - Ref:  `Bão Ike đã mạnh lại với sức gió lên tới 215 km/giờ khi tiến gần quần đảo Turks và Caicos, đồng thời đe dọa Cuba và Haiti. NHC cảnh báo Ike sẽ đổ bộ vào Bahamas và miền đông Cuba vào ngày 7/9, có thể g...`
- **`xlsum_0084`** (`first_div_pos=6`, spec_tok=63478, ref_tok=128272):
  - Spec: `Hội đồng Nhân quyền mới được thành lập năm 2006 thay thế cho Ủy ban cũ, vốn bị chỉ trích vì thành viên có nhiều nước vi phạm nhân quyền và hoạt động kém hiệu quả. Hội đồng mới gồm 47 thành viên được b...`
  - Ref:  `Hội đồng Nhân quyền mới tại Liên Hợp Quốc được thành lập năm 2006 thay thế cho Ủy ban cũ, vốn bị chỉ trích vì thành viên có nhiều quốc gia vi phạm nhân quyền và hoạt động kém hiệu quả. Hội đồng mới gồ...`
- **`xlsum_0185`** (`first_div_pos=6`, spec_tok=128367, ref_tok=63478):
  - Spec: `Thi thể các nạn nhân vụ tai nạn máy bay Nga được chuyển về St Petersburg, trong đó một quan chức của hãng hàng không Metrojet cho biết cách giải thích duy nhất hợp lý là do tác động bên ngoài. Cuộc đi...`
  - Ref:  `Thi thể các nạn nhân được chuyển về St Petersburg, một quan chức của hãng hàng không Metrojet cho biết cách giải thích duy nhất hợp lý là do bị tác động bên ngoài. Cuộc điều tra dựa trên dữ liệu hộp đ...`
- **`xlsum_0208`** (`first_div_pos=7`, spec_tok=92654, ref_tok=128277):
  - Spec: `Chứng khoán châu Á có xu hướng tăng mạnh trước thông tin Tổng thống Trump chấp nhận đối thoại trực tiếp với lãnh đạo Bắc Hàn Kim Jong-un. Các chỉ số như Nikkei 225, Kospi và Hang Seng đều ghi nhận mức...`
  - Ref:  `Chứng khoán châu Á có sự phục hồi tích cực trước cuộc gặp giữa Tổng thống Trump và lãnh đạo Bắc Hàn Kim Jong-un, với chỉ số Nikkei và Kospi tăng mạnh. Các nhà đầu tư lạc quan khi Mỹ có thể miễn thuế t...`

### `W8A8` (sweep64) — `w8a8__dspark__k7__b1__ctxstd__cg__t0__math` vs. `w8a8__base__k0__b1__ctxstd__cg__t0__math` (64/64 mẫu lệch)

- **`mgsm_0185`** (`first_div_pos=42`, spec_tok=13824, ref_tok=88190 | `spec_pred=None`, `ref_pred=38.89`, `answer_changed=True`, `trunc=(True,True)`):
  - Spec: `...olling a number greater than 3 compared to the probability of rolling two consecutive even numbers. Wait, but when you roll a die once, how can you get two consecutive even numbers? Maybe there's a mi...`
  - Ref:  `...olling a number greater than 3 compared to the probability of rolling two consecutive even numbers. Hmm, wait, the problem says "hai số chẵn liên tiếp" which translates to two consecutive even numbers...`
- **`mgsm_0116`** (`first_div_pos=53`, spec_tok=389, ref_tok=13214 | `spec_pred=90`, `ref_pred=None`, `answer_changed=True`, `trunc=(False,True)`):
  - Spec: `...otal profit she'll make if she sells all of them. 

First, I need to figure out how much she spent on each type of lumber and then how much she can sell them for. Then subtract the cost from the selli...`
  - Ref:  `...otal profit she'll make if she sells all of them. 

First, I need to figure out how much she spent originally and how much she can sell them for now. The profit would be the selling price minus the co...`
- **`mgsm_0168`** (`first_div_pos=79`, spec_tok=382, ref_tok=1635 | `spec_pred=None`, `ref_pred=16`, `answer_changed=True`, `trunc=(True,False)`):
  - Spec: `...es. Let me let Brooke's current age be B. Then Seth's current age would be twice that, so Seth is 2B.

Now, the problem mentions "sau 2 năm," which means in two years. So in two years, Brooke will be ...`
  - Ref:  `...es. Let me let Brooke's current age be B. Then Seth's current age would be twice that, so Seth is 2B years old.

Now, the problem mentions "sau 2 năm," which means in two years. So in two years, Brook...`
- **`mgsm_0242`** (`first_div_pos=95`, spec_tok=4416, ref_tok=10061 | `spec_pred=None`, `ref_pred=3`, `answer_changed=True`, `trunc=(True,False)`):
  - Spec: `... mean each person reads all the books they have, including each other's? Or is there some overlap?

So, Dolly has two books. Pandora has one. If they read each other's books, that means Dolly reads Pa...`
  - Ref:  `... mean each person reads all the books they have, including each other's? Or is there some overlap?

Let me break it down. Dolly has two books. Pandora has one. If they read each other's books, that me...`
- **`mgsm_0160`** (`first_div_pos=139`, spec_tok=1035, ref_tok=525 | `spec_pred=None`, `ref_pred=9`, `answer_changed=True`, `trunc=(True,False)`):
  - Spec: `... when they come out, they become visible. Then, after that, 2 of them hide under a rock. So those 2 would be hidden again, right?

So the total number of newts is still 11. But the visibility changes....`
  - Ref:  `... when they come out, they become visible. Then, after that, 2 of them hide under a rock. So those 2 are now hidden again. So the total number of visible newts would be the initial 11 minus the ones th...`
- **`mgsm_0176`** (`first_div_pos=6`, spec_tok=1430, ref_tok=1490 | `spec_pred=15`, `ref_pred=15`, `answer_changed=False`, `trunc=(False,False)`):
  - Spec: `<think>
Okay, let's try to solve this problem step by step. So, Juan and his brother Carlos are selling lemonade. The problem is asking how much they spent on lemons if they made a $25 profit. Let me ...`
  - Ref:  `<think>
Okay, let's see. Juan và Carlos đang bán nước chanh. Mỗi gallon họ làm ra tốn 3 đô la cho chanh và 2 đô la cho đường. Vậy tổng chi phí nguyên liệu cho mỗi gallon là 3 + 2 = 5 đô la. Họ bán mỗi...`
- **`mgsm_0088`** (`first_div_pos=8`, spec_tok=11625, ref_tok=7071 | `spec_pred=None`, `ref_pred=None`, `answer_changed=False`, `trunc=(True,True)`):
  - Spec: `<think>
Okay, let's try to solve this problem step by step. So, the question is about Sylvie's salary after three more years of working at the company. Let me break it down.

First, the company pays e...`
  - Ref:  `<think>
Okay, let's try to figure out Sylvie's salary after three more years. So, the problem says that the company pays each employee $600 a month. Then, there's a policy where after five years of wo...`
- **`mgsm_0012`** (`first_div_pos=10`, spec_tok=3937, ref_tok=10788 | `spec_pred=694`, `ref_pred=694`, `answer_changed=False`, `trunc=(False,False)`):
  - Spec: `<think>
Okay, let's see. Toula went to the bakery and bought different types of pastries. She bought 3 tá of fried pastries at $68 per tá, 2 tá of small cake pastries at $80 per tá, and 6 tá of small ...`
  - Ref:  `<think>
Okay, let's see. Toula bought different types of pastries. I need to calculate the total cost. First, she bought 3 tá of fried pastries at $68 per tá. Then 2 tá of small cake at $80 each, and ...`
- **`mgsm_0096`** (`first_div_pos=10`, spec_tok=374, ref_tok=2727 | `spec_pred=40`, `ref_pred=40`, `answer_changed=False`, `trunc=(False,False)`):
  - Spec: `<think>
Okay, let's see. The problem is about 200 students in grade 5. Two-fifths are boys, and two-thirds of the girls participate in the female scout group. We need to find out how many girls are no...`
  - Ref:  `<think>
Okay, let's see. The problem says there are 200 students in grade 5. Two-fifths of them are boys, and two-thirds of the girls participate in the female scout group. We need to find out how man...`
- **`mgsm_0227`** (`first_div_pos=10`, spec_tok=1045, ref_tok=2155 | `spec_pred=33`, `ref_pred=33`, `answer_changed=False`, `trunc=(False,False)`):
  - Spec: `<think>
Okay, let's see. James has some Pokémon cards. He has 30 fire cards, 20 grass cards, and 40 water cards. Then he loses 8 water cards and buys 14 grass cards. I need to find the percentage of w...`
  - Ref:  `<think>
Okay, let's see. James has different types of Pokémon cards: fire, grass, and water. The problem is asking for the percentage of water cards after some changes. First, I need to figure out how...`
