# Đánh giá Giải toán Tiếng Việt & Kiểm tra Lỗi Thủ công (Step 1, BF16, B=1, T=0)

## 1. Bảng đối chiếu 5 cấu hình BF16 trên `global_mgsm_vi_250`

| Drafter | `config_id` | N | Pass@1 (%) | CJK (%) | Rep Loop (%) | Truncation (%) | Mean Tokens |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `base` | `bf16__base__k0__b1__ctxstd__cg__t0__math` | 250 | 88.80 | 0.00 | 0.40 | 8.00 | 789.5 |
| `small06b` | `bf16__small06b__k5__b1__ctxstd__cg__t0__math` | 250 | 87.20 | 0.00 | 0.40 | 9.60 | 790.9 |
| `eagle3` | `bf16__eagle3__k5__b1__ctxstd__cg__t0__math` | 250 | 87.20 | 0.00 | 0.40 | 9.60 | 790.9 |
| `dflash` | `bf16__dflash__k7__b1__ctxstd__cg__t0__math` | 250 | 87.20 | 0.00 | 0.40 | 9.60 | 790.9 |
| `dspark` | `bf16__dspark__k7__b1__ctxstd__cg__t0__math` | 250 | 87.20 | 0.00 | 0.40 | 9.60 | 790.9 |

## 2. Rà soát thủ công mẫu bị chấm sai (`bf16__base`, tổng 28 mẫu sai, hiển thị tối đa 12) — `non-trunc=8`, `trunc=20`

### `mgsm_0004` — GT=`540`, Pred=`180` (`method=primary_prefix`)
- Flags: `has_cjk=False`, `has_rep_loop=False`, `is_truncated=False`
- Đề bài: James quyết định chạy 3 lượt chạy nước rút mỗi tuần, mỗi lần chạy 60 mét. Tổng cộng anh ấy chạy bao nhiêu mét trong một tuần?
- Cuối `output_text`: `... is 180 meters. That seems straightforward. I don't think there's any trick here. Just simple multiplication. So the answer should be 180. </think>  James chạy 3 lượt mỗi tuần, mỗi lượt 60 mét. Tổng quãng đường anh ấy chạy trong một tuần là:   3 lượt × 60 mét/lượt = 180 mét.    Đáp án cuối cùng: 180`

### `mgsm_0006` — GT=`64`, Pred=`50` (`method=primary_prefix`)
- Flags: `has_cjk=False`, `has_rep_loop=False`, `is_truncated=False`
- Đề bài: Kylar đến cửa hàng để mua kính cho căn hộ mới của mình. Một tấm kính có giá $5, nhưng mỗi tấm kính thứ hai chỉ có giá bằng 60% giá đó. Kylar muốn mua 16 tấm kính. Anh ấy cần phải t...
- Cuối `output_text`: `...từ tấm thứ hai đến tấm thứ 16) có giá bằng 60% giá của tấm kính đầu tiên.   - Giá mỗi tấm kính thứ hai trở đi: 60% × 5 = 0.6 × 5 = 3 đô la.   - Tổng số tấm kính có giá 3 đô la: 16 - 1 = 15 tấm.   - Tổng chi phí: 5 (tấm đầu tiên) + 15 × 3 (các tấm còn lại) = 5 + 45 = 50 đô la.    Đáp án cuối cùng: 50`

### `mgsm_0032` — GT=`80`, Pred=`93.33` (`method=primary_prefix`)
- Flags: `has_cjk=False`, `has_rep_loop=False`, `is_truncated=False`
- Đề bài: Gunter đang cố đếm số hạt thạch trong lọ. Anh ấy hỏi bạn bè mình rằng họ nghĩ có bao nhiêu viên trong lọ. Một người nói là 80. Một người khác nói là nhiều hơn 20 viên so với người ...
- Cuối `output_text`: `...ct fraction. But the user's instruction says to put the final answer as a number, so I think 93.33 is acceptable. Alternatively, maybe the problem expects the average of the three numbers, which is 280/3. But since the user wants a single number, I'll go with 93.33. </think>  Đáp án cuối cùng: 93.33`

### `mgsm_0101` — GT=`175`, Pred=`155` (`method=primary_prefix`)
- Flags: `has_cjk=False`, `has_rep_loop=False`, `is_truncated=False`
- Đề bài: Jerome có 4 người bạn đến thăm anh vào một ngày nào đó. Người bạn đầu tiên nhấn chuông cửa 20 lần trước khi Jerome mở cửa, người bạn thứ hai nhấn chuông cửa gấp 1/4 lần so với ngườ...
- Cuối `output_text`: `... total doorbell rings would be 155 times. Let me check again to make sure I didn't make a mistake.  First friend: 20. Second: 20 * 1/4 = 5. Third: 60 + 10 = 70. Fourth: 60. Total: 20 + 5 + 70 + 60. Yes, that's 20+5=25, 25+70=95, 95+60=155. So the answer should be 155. </think>  Đáp án cuối cùng: 155`

### `mgsm_0155` — GT=`272`, Pred=`176` (`method=primary_prefix`)
- Flags: `has_cjk=False`, `has_rep_loop=False`, `is_truncated=False`
- Đề bài: Vào các ngày thứ Hai, thứ Tư và thứ Sáu, Kimo có ba lớp học kéo dài 1 giờ mỗi ngày. Vào các ngày thứ Ba và thứ Năm, anh ấy có hai lớp học kéo dài 2 giờ mỗi ngày. Trong một học kỳ, ...
- Cuối `output_text`: `...et me calculate that. 10*16=160, 1*16=16, so total 176 hours.  Wait, but let me make sure I didn't miss any days. The problem doesn't mention Friday or Sunday, so they are 0. So yes, per week 11 hours. Multiply by 16 weeks gives 176 hours. So the answer should be 176. </think>  Đáp án cuối cùng: 176`

### `mgsm_0233` — GT=`75`, Pred=`25` (`method=primary_prefix`)
- Flags: `has_cjk=False`, `has_rep_loop=False`, `is_truncated=False`
- Đề bài: Dax đến trang trại của họ để hái táo và thấy số lượng côn trùng bằng một nửa số lượng kiến ​​trong vườn. Nếu có 50 con kiến, hãy tính tổng số côn trùng trong vườn.
- Cuối `output_text`: `...ts is half the number of ants. So ants are 50, insects are half of that. So 50 divided by 2 is 25. Yes, that seems right.   I think that's all. The answer should be 25. </think>  Số lượng côn trùng bằng một nửa số lượng kiến. Vì có 50 con kiến, nên số côn trùng là 50 : 2 = 25.   Đáp án cuối cùng: 25`

### `mgsm_0235` — GT=`21`, Pred=`14` (`method=primary_prefix`)
- Flags: `has_cjk=False`, `has_rep_loop=False`, `is_truncated=False`
- Đề bài: Steve quyết định bắt đầu ăn nhiều cà chua hơn và quyết định tự trồng cà chua bi. Anh ấy ăn gấp đôi bạn gái mình. Anh ấy ăn 6 quả mỗi ngày. Nếu một cây cà chua có thể cho ra 3 quả c...
- Cuối `output_text`: `...k again. 6 per day *7 days =42 per week. Each plant gives 3 per week. 42/3=14. Yeah, that's right. So the answer is 14. </think>  Steve ăn 6 quả cà chua mỗi ngày, nên trong một tuần anh ấy ăn 6 × 7 = 42 quả. Mỗi cây cà chua cho 3 quả mỗi tuần. Số cây cần trồng là 42 ÷ 3 = 14.    Đáp án cuối cùng: 14`

### `mgsm_0236` — GT=`10`, Pred=`11` (`method=primary_prefix`)
- Flags: `has_cjk=False`, `has_rep_loop=False`, `is_truncated=False`
- Đề bài: John đặt một vài chiếc pizza để chia sẻ với bạn bè. Tổng cộng có 20 người bạn và John muốn đảm bảo mỗi người có thể ăn được 4 lát. Pizza chỉ được bán theo dạng cắt thành 8 phần. Jo...
- Cuối `output_text`: `...thực hiện các bước sau:   1. Tổng số người: 20 bạn + John = 21 người.   2. Mỗi người cần 4 lát → Tổng số lát cần có: 21 × 4 = 84 lát.   3. Mỗi pizza cắt thành 8 lát → Số pizza cần đặt: 84 ÷ 8 = 10.5.      Vì không thể đặt nửa pizza, John cần mua 11 pizza để đảm bảo đủ số lát.    Đáp án cuối cùng: 11`

### `mgsm_0008` — GT=`160`, Pred=`None` (`method=none`)
- Flags: `has_cjk=False`, `has_rep_loop=True`, `is_truncated=True`
- Đề bài: Carla đang tải xuống một tệp 200 GB. Thông thường cô ấy có thể tải xuống 2 GB/phút, nhưng khi tải xuống được 40%, Windows buộc phải khởi động lại để cài đặt bản cập nhật, mất 20 ph...
- Cuối `output_text`: `...e has to download the entire 200 GB again, but the first 80 GB was already downloaded before the restart. So, the total time would be the time to download the first 80 GB (40 minutes) + 20 minutes for the restart + time to download the entire 200 GB again (100 minutes). So total is 40 + 20 + 100 = 1`

### `mgsm_0013` — GT=`13`, Pred=`7` (`method=last_number`)
- Flags: `has_cjk=False`, `has_rep_loop=False`, `is_truncated=True`
- Đề bài: Carlos đang trồng một cây chanh. Chi phí trồng cây là 90 đô la. Mỗi năm, cây sẽ cho ra 7 quả chanh, anh có thể bán với giá 1,5 đô la mỗi quả. Chi phí tưới nước và bón phân cho cây ...
- Cuối `output_text`: `.... So n must be 13. Therefore, the answer is 13. So the answer is 13 years. </think>  Để xác định số năm cần thiết để Carlos bắt đầu kiếm được tiền từ cây chanh, ta thực hiện các bước sau:  1. **Tính doanh thu hàng năm**:      Cây cho 7 quả/năm, mỗi quả bán được 1,5 đô la.      Doanh thu hàng năm = 7`

### `mgsm_0042` — GT=`200`, Pred=`None` (`method=none`)
- Flags: `has_cjk=False`, `has_rep_loop=False`, `is_truncated=True`
- Đề bài: Con rồng lớn, Perg, ngự trên đỉnh núi Farbo, phun lửa vào bất cứ thứ gì trong phạm vi 1000 feet. Polly có thể ném lao vàng, vũ khí duy nhất được biết đến có thể tiêu diệt con rồng ...
- Cuối `output_text`: `...can. So maybe my interpretation is wrong. Let me re-examine the problem.  The problem says: "Polly có thể ném lao vàng, vũ khí duy nhất được biết đến có thể tiêu diệt con rồng đi xa 400 feet, trong phạm vi ngọn lửa của con rồng." So the spear can reach 400 feet within the dragon's fire range. So the`

### `mgsm_0063` — GT=`25000`, Pred=`None` (`method=none`)
- Flags: `has_cjk=False`, `has_rep_loop=False`, `is_truncated=True`
- Đề bài: Nếu Marcy làm việc cho cùng một công ty trong 40 năm, cô ấy sẽ nhận được lương hưu hàng năm là 50.000 đô la/năm. Bắt đầu sau 20 năm, cô ấy sẽ được hưởng 5% giá trị lương hưu mỗi nă...
- Cuối `output_text`: `... if she works for 30 years, then the first 20 years she gets $50k, and the next 10 years, her pension is $50k * 1.05 each year. But that would mean her pension is $50k for the first 20 years, and then $52,500 for the next 10 years. But the question is asking for her annual pension if she quits after`
