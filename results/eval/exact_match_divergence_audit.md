# Kiểm chứng Bảo toàn Lossless — Phần 3A (Step 1, BF16, B=1, T=0)

## 1. Tổng hợp 8 cặp so khớp vs. `bf16__base`

| Task | Drafter | N | Source | Seq Exact Match (%) | Token Match (%) | Mean 1st Div Pos | Median 1st Div Pos | Divergent Samples | Answer-Changing Divs (Non-Trunc / Trunc) |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `sum` | `small06b` | 300 | `vllm_api` | 48.67 | 77.22 | 84.99 | 86.00 | 154 | N/A |
| `sum` | `eagle3` | 300 | `vllm_api` | 48.67 | 77.22 | 84.99 | 86.00 | 154 | N/A |
| `sum` | `dflash` | 300 | `vllm_api` | 48.67 | 77.22 | 84.99 | 86.00 | 154 | N/A |
| `sum` | `dspark` | 300 | `vllm_api` | 48.67 | 77.22 | 84.99 | 86.00 | 154 | N/A |
| `math` | `small06b` | 250 | `vllm_api` | 14.00 | 31.12 | 189.04 | 148.00 | 215 | 13 (0 / 13) |
| `math` | `eagle3` | 250 | `vllm_api` | 14.00 | 31.12 | 189.04 | 148.00 | 215 | 13 (0 / 13) |
| `math` | `dflash` | 250 | `vllm_api` | 14.00 | 31.12 | 189.04 | 148.00 | 215 | 13 (0 / 13) |
| `math` | `dspark` | 250 | `vllm_api` | 14.00 | 31.12 | 189.04 | 148.00 | 215 | 13 (0 / 13) |

## 2. Đối chiếu liên Drafter (`eagle3` / `dflash` / `dspark` vs. `small06b`)

| Task | Drafter vs. `small06b` | N | Source | Seq Exact Match (%) | Token Match (%) |
| :--- | :--- | :---: | :--- | :---: | :---: |
| `sum` | `eagle3` | 300 | `vllm_api` | 100.00 | 100.00 |
| `sum` | `dflash` | 300 | `vllm_api` | 100.00 | 100.00 |
| `sum` | `dspark` | 300 | `vllm_api` | 100.00 | 100.00 |
| `math` | `eagle3` | 250 | `vllm_api` | 100.00 | 100.00 |
| `math` | `dflash` | 250 | `vllm_api` | 100.00 | 100.00 |
| `math` | `dspark` | 250 | `vllm_api` | 100.00 | 100.00 |

## 3. Kiểm tra định tính các mẫu lệch tiêu biểu

### `bf16__small06b__k5__b1__ctxstd__cg__t0__sum` vs. `bf16__base__k0__b1__ctxstd__cg__t0__sum` (154 mẫu lệch)

- **`xlsum_0001`** (`first_div_pos=29`, spec_tok=11, ref_tok=13):
  - Spec: `Nguyễn Anh Phương chia sẻ sự thất vọng khi chị gái của anh bị từ chối visa Mỹ dù có điều kiện tốt, phản ánh tình trạng thủ tục nhập cảnh Mỹ trở nên phức tạp và nghiêm ngặt hơn sau sự kiện 9-11. Nhiều ...`
  - Ref:  `Nguyễn Anh Phương chia sẻ sự thất vọng khi chị gái của anh bị từ chối visa Mỹ dù có điều kiện tốt. Nhiều độc giả bày tỏ quan điểm rằng thủ tục xin visa Mỹ hiện nay rất phức tạp và có sự kỳ thị chủng t...`
- **`xlsum_0002`** (`first_div_pos=136`, spec_tok=128282, ref_tok=129477):
  - Spec: `...000 người nghi vấn buôn bán ma túy bị giết, và ông Thaksin cho rằng tổn thất về con người là cái giá cần phải trả. Dù vẫn còn tồn tại một số vấn đề nhỏ, chính phủ cho biết đã kiểm soát được tình hình.`
  - Ref:  `...ch, hơn 2000 người nghi vấn buôn bán ma túy bị giết, và ông Thaksin cho rằng tổn thất về con người là cái giá cần trả. Dù vẫn còn tồn tại vấn đề ma túy, chính phủ cho biết đã kiểm soát được tình hình.`
- **`xlsum_0004`** (`first_div_pos=63`, spec_tok=47742, ref_tok=11):
  - Spec: `...o sản xuất yếu kém và tình hình lạm phát thấp. Quyết định này được đưa ra với sự nhất trí của uỷ ban và thể hiện sự kiên nhẫn trong việc điều chỉnh chính sách lãi suất. Một số phân tích gia cho rằng v...`
  - Ref:  `...o sản xuất yếu kém và tình hình lạm phát thấp. Quyết định này được đưa ra với sự nhất trí của uỷ ban, đồng thời thể hiện sự kiên nhẫn trong việc điều chỉnh chính sách lãi suất trong tương lai. Một số ...`
- **`xlsum_0005`** (`first_div_pos=121`, spec_tok=133884, ref_tok=479):
  - Spec: `...aeda đang hoạt động tại Trung Á, muốn thiết lập một quốc gia Hồi giáo ở khu vực từng thuộc Liên Xô. Trước đó, ba thành viên nhóm này đã bị kết án tử hình vì tham gia vụ đánh bom tại Kyrgyzstan. Chính ...`
  - Ref:  `...aeda đang hoạt động tại Trung Á, muốn thiết lập một quốc gia Hồi giáo ở khu vực từng thuộc Liên Xô. Gần đây, nhiều người bị bắt vì phát truyền đơn chống chính quyền, và các quan chức lo ngại về ảnh hư...`
- **`xlsum_0007`** (`first_div_pos=2`, spec_tok=128688, ref_tok=64061):
  - Spec: `Google được sáng lập bởi Sergey Brin và Larry Page khi họ còn học đại học, xuất hiện vào thời điểm thị trường công nghệ đang suy thoái sau cơn sốt dot-com. Với ưu điểm đơn giản, nhanh chóng và hiệu qu...`
  - Ref:  `Google được thành lập và phát triển bởi Sergey Brin và Larry Page vào thời điểm thị trường công nghệ đang trong giai đoạn suy thoái sau cơn sốt dot-com. Dù xuất hiện trong một thị trường cạnh tranh kh...`
- **`xlsum_0012`** (`first_div_pos=4`, spec_tok=128377, ref_tok=128804):
  - Spec: `Bảy người đã tự tử trong một vụ việc được phát hiện tại vùng ngoại ô phía tây Tokyo, trong đó bảy người được tìm thấy trong xe tải và hai người khác trong xe hơi, tất cả đều trong độ tuổi đôi mươi. Cả...`
  - Ref:  `Bảy người đã tử vong trong một vụ tự tử tập thể tại vùng ngoại ô phía tây Tokyo, trong khi hai thi thể khác được tìm thấy ở một chiếc xe hơi. Các nạn nhân, gồm bốn nam và ba nữ trong độ tuổi đôi mươi,...`
- **`xlsum_0014`** (`first_div_pos=152`, spec_tok=12010, ref_tok=11):
  - Spec: `...i Iraq vẫn là vấn đề chính. Tuy nhiên, ông sẽ phải đối mặt với nhiều thách thức như tình hình Israel-Gaza, lãnh đạo Palestine yếu kém và chương trình hạt nhân của Bắc Hàn và Iran. Dù vậy, hoạt động ng...`
  - Ref:  `...i Iraq vẫn là vấn đề chính. Tuy nhiên, ông sẽ phải đối mặt với nhiều thách thức như tình hình Israel, lãnh đạo Palestine yếu kém và chương trình hạt nhân của Bắc Hàn và Iran. Dù vậy, hoạt động ngoại g...`
- **`xlsum_0015`** (`first_div_pos=45`, spec_tok=15588, ref_tok=21018):
  - Spec: `...ép quân đội tham gia các chiến dịch an ninh đa quốc gia, lần đầu tiên kể từ sau năm 1945. Hiện nay, hiến pháp cấm Nhật Bản tham chiến, tuy nhiên Nhật Bản đã triển khai hơn 500 binh sĩ làm nhiệm vụ nhâ...`
  - Ref:  `...ép quân đội tham gia các chiến dịch an ninh đa quốc gia, lần đầu tiên kể từ sau năm 1945. Hiện nay, Hiến pháp Nhật không cho phép nước này tham chiến, tuy nhiên Nhật đã triển khai hơn 500 binh sĩ làm ...`
- **`xlsum_0016`** (`first_div_pos=46`, spec_tok=128249, ref_tok=272):
  - Spec: `...ại diện cho xu hướng dân chủ thân phương Tây, và Viktor Yanukovych, đương kim thủ tướng được Nga và một số phe đối lập ủng hộ. Giới quan sát nhận định có dấu hiệu gian lận và đe dọa trong quá trình bỏ...`
  - Ref:  `...ại diện cho xu hướng dân chủ thân phương Tây, và Viktor Yanukovych, đương kim thủ tướng được Nga và cựu tổng thống ủng hộ. Giới quan sát nhận định có dấu hiệu gian lận và đe dọa trong quá trình bỏ phi...`
- **`xlsum_0020`** (`first_div_pos=20`, spec_tok=15017, ref_tok=127980):
  - Spec: `Liên đoàn Phi châu đã điều một đội quân gồm 1.900 lính tới Darfur để can thiệp vào tình hình bạo lực tại khu vực Labado, nơi khoảng mười ngàn người dân đang tìm nơi trú ẩn. Sự hiện diện của lực lượng ...`
  - Ref:  `Liên đoàn Phi châu đã điều một đội quân gồm 1.900 lính tới khu vực Labado, miền Nam Darfur, để thay thế lực lượng chính phủ Sudan và bảo vệ người dân khỏi các cuộc tấn công của dân quân Janjaweed. Tro...`
- **`xlsum_0025`** (`first_div_pos=130`, spec_tok=129018, ref_tok=128780):
  - Spec: `...hân của một số người. Bạn Minh nhấn mạnh rằng mình không có ý định chửi bới ai, mà chỉ muốn góp phần thay đổi xã hội, và kêu gọi các bạn hãy tỉnh thức, học hỏi từ các nước khác để phát triển đất nước.`
  - Ref:  `...rằng mình không có ý định chửi bới ai, mà chỉ muốn góp phần thay đổi xã hội, và kêu gọi các bạn hãy nhìn lại bản thân thay vì chỉ trích cá nhân. Ông cũng nhắc nhở rằng Việt Nam cần học hỏi từ các nước...`
- **`xlsum_0028`** (`first_div_pos=72`, spec_tok=128311, ref_tok=128310):
  - Spec: `...t triển trong quan hệ song phương, Hoa Kỳ vẫn duy trì quan tâm đến các vấn đề như tự do tôn giáo và chính trị. Bà Maureen Steinbruner cho rằng Mỹ không bỏ qua các vấn đề nhân quyền nhưng sẽ tiếp cận m...`
  - Ref:  `...t triển trong quan hệ song phương, Hoa Kỳ vẫn duy trì quan tâm đến các vấn đề như tự do tôn giáo và nhân quyền. Bà Maureen Steinbruner cho rằng Mỹ không bỏ qua các vấn đề này mà sẽ tiếp tục thảo luận,...`

### `bf16__eagle3__k5__b1__ctxstd__cg__t0__sum` vs. `bf16__base__k0__b1__ctxstd__cg__t0__sum` (154 mẫu lệch)

- **`xlsum_0001`** (`first_div_pos=29`, spec_tok=11, ref_tok=13):
  - Spec: `Nguyễn Anh Phương chia sẻ sự thất vọng khi chị gái của anh bị từ chối visa Mỹ dù có điều kiện tốt, phản ánh tình trạng thủ tục nhập cảnh Mỹ trở nên phức tạp và nghiêm ngặt hơn sau sự kiện 9-11. Nhiều ...`
  - Ref:  `Nguyễn Anh Phương chia sẻ sự thất vọng khi chị gái của anh bị từ chối visa Mỹ dù có điều kiện tốt. Nhiều độc giả bày tỏ quan điểm rằng thủ tục xin visa Mỹ hiện nay rất phức tạp và có sự kỳ thị chủng t...`
- **`xlsum_0002`** (`first_div_pos=136`, spec_tok=128282, ref_tok=129477):
  - Spec: `...000 người nghi vấn buôn bán ma túy bị giết, và ông Thaksin cho rằng tổn thất về con người là cái giá cần phải trả. Dù vẫn còn tồn tại một số vấn đề nhỏ, chính phủ cho biết đã kiểm soát được tình hình.`
  - Ref:  `...ch, hơn 2000 người nghi vấn buôn bán ma túy bị giết, và ông Thaksin cho rằng tổn thất về con người là cái giá cần trả. Dù vẫn còn tồn tại vấn đề ma túy, chính phủ cho biết đã kiểm soát được tình hình.`
- **`xlsum_0004`** (`first_div_pos=63`, spec_tok=47742, ref_tok=11):
  - Spec: `...o sản xuất yếu kém và tình hình lạm phát thấp. Quyết định này được đưa ra với sự nhất trí của uỷ ban và thể hiện sự kiên nhẫn trong việc điều chỉnh chính sách lãi suất. Một số phân tích gia cho rằng v...`
  - Ref:  `...o sản xuất yếu kém và tình hình lạm phát thấp. Quyết định này được đưa ra với sự nhất trí của uỷ ban, đồng thời thể hiện sự kiên nhẫn trong việc điều chỉnh chính sách lãi suất trong tương lai. Một số ...`
- **`xlsum_0005`** (`first_div_pos=121`, spec_tok=133884, ref_tok=479):
  - Spec: `...aeda đang hoạt động tại Trung Á, muốn thiết lập một quốc gia Hồi giáo ở khu vực từng thuộc Liên Xô. Trước đó, ba thành viên nhóm này đã bị kết án tử hình vì tham gia vụ đánh bom tại Kyrgyzstan. Chính ...`
  - Ref:  `...aeda đang hoạt động tại Trung Á, muốn thiết lập một quốc gia Hồi giáo ở khu vực từng thuộc Liên Xô. Gần đây, nhiều người bị bắt vì phát truyền đơn chống chính quyền, và các quan chức lo ngại về ảnh hư...`
- **`xlsum_0007`** (`first_div_pos=2`, spec_tok=128688, ref_tok=64061):
  - Spec: `Google được sáng lập bởi Sergey Brin và Larry Page khi họ còn học đại học, xuất hiện vào thời điểm thị trường công nghệ đang suy thoái sau cơn sốt dot-com. Với ưu điểm đơn giản, nhanh chóng và hiệu qu...`
  - Ref:  `Google được thành lập và phát triển bởi Sergey Brin và Larry Page vào thời điểm thị trường công nghệ đang trong giai đoạn suy thoái sau cơn sốt dot-com. Dù xuất hiện trong một thị trường cạnh tranh kh...`
- **`xlsum_0012`** (`first_div_pos=4`, spec_tok=128377, ref_tok=128804):
  - Spec: `Bảy người đã tự tử trong một vụ việc được phát hiện tại vùng ngoại ô phía tây Tokyo, trong đó bảy người được tìm thấy trong xe tải và hai người khác trong xe hơi, tất cả đều trong độ tuổi đôi mươi. Cả...`
  - Ref:  `Bảy người đã tử vong trong một vụ tự tử tập thể tại vùng ngoại ô phía tây Tokyo, trong khi hai thi thể khác được tìm thấy ở một chiếc xe hơi. Các nạn nhân, gồm bốn nam và ba nữ trong độ tuổi đôi mươi,...`
- **`xlsum_0014`** (`first_div_pos=152`, spec_tok=12010, ref_tok=11):
  - Spec: `...i Iraq vẫn là vấn đề chính. Tuy nhiên, ông sẽ phải đối mặt với nhiều thách thức như tình hình Israel-Gaza, lãnh đạo Palestine yếu kém và chương trình hạt nhân của Bắc Hàn và Iran. Dù vậy, hoạt động ng...`
  - Ref:  `...i Iraq vẫn là vấn đề chính. Tuy nhiên, ông sẽ phải đối mặt với nhiều thách thức như tình hình Israel, lãnh đạo Palestine yếu kém và chương trình hạt nhân của Bắc Hàn và Iran. Dù vậy, hoạt động ngoại g...`
- **`xlsum_0015`** (`first_div_pos=45`, spec_tok=15588, ref_tok=21018):
  - Spec: `...ép quân đội tham gia các chiến dịch an ninh đa quốc gia, lần đầu tiên kể từ sau năm 1945. Hiện nay, hiến pháp cấm Nhật Bản tham chiến, tuy nhiên Nhật Bản đã triển khai hơn 500 binh sĩ làm nhiệm vụ nhâ...`
  - Ref:  `...ép quân đội tham gia các chiến dịch an ninh đa quốc gia, lần đầu tiên kể từ sau năm 1945. Hiện nay, Hiến pháp Nhật không cho phép nước này tham chiến, tuy nhiên Nhật đã triển khai hơn 500 binh sĩ làm ...`
- **`xlsum_0016`** (`first_div_pos=46`, spec_tok=128249, ref_tok=272):
  - Spec: `...ại diện cho xu hướng dân chủ thân phương Tây, và Viktor Yanukovych, đương kim thủ tướng được Nga và một số phe đối lập ủng hộ. Giới quan sát nhận định có dấu hiệu gian lận và đe dọa trong quá trình bỏ...`
  - Ref:  `...ại diện cho xu hướng dân chủ thân phương Tây, và Viktor Yanukovych, đương kim thủ tướng được Nga và cựu tổng thống ủng hộ. Giới quan sát nhận định có dấu hiệu gian lận và đe dọa trong quá trình bỏ phi...`
- **`xlsum_0020`** (`first_div_pos=20`, spec_tok=15017, ref_tok=127980):
  - Spec: `Liên đoàn Phi châu đã điều một đội quân gồm 1.900 lính tới Darfur để can thiệp vào tình hình bạo lực tại khu vực Labado, nơi khoảng mười ngàn người dân đang tìm nơi trú ẩn. Sự hiện diện của lực lượng ...`
  - Ref:  `Liên đoàn Phi châu đã điều một đội quân gồm 1.900 lính tới khu vực Labado, miền Nam Darfur, để thay thế lực lượng chính phủ Sudan và bảo vệ người dân khỏi các cuộc tấn công của dân quân Janjaweed. Tro...`
- **`xlsum_0025`** (`first_div_pos=130`, spec_tok=129018, ref_tok=128780):
  - Spec: `...hân của một số người. Bạn Minh nhấn mạnh rằng mình không có ý định chửi bới ai, mà chỉ muốn góp phần thay đổi xã hội, và kêu gọi các bạn hãy tỉnh thức, học hỏi từ các nước khác để phát triển đất nước.`
  - Ref:  `...rằng mình không có ý định chửi bới ai, mà chỉ muốn góp phần thay đổi xã hội, và kêu gọi các bạn hãy nhìn lại bản thân thay vì chỉ trích cá nhân. Ông cũng nhắc nhở rằng Việt Nam cần học hỏi từ các nước...`
- **`xlsum_0028`** (`first_div_pos=72`, spec_tok=128311, ref_tok=128310):
  - Spec: `...t triển trong quan hệ song phương, Hoa Kỳ vẫn duy trì quan tâm đến các vấn đề như tự do tôn giáo và chính trị. Bà Maureen Steinbruner cho rằng Mỹ không bỏ qua các vấn đề nhân quyền nhưng sẽ tiếp cận m...`
  - Ref:  `...t triển trong quan hệ song phương, Hoa Kỳ vẫn duy trì quan tâm đến các vấn đề như tự do tôn giáo và nhân quyền. Bà Maureen Steinbruner cho rằng Mỹ không bỏ qua các vấn đề này mà sẽ tiếp tục thảo luận,...`

### `bf16__dflash__k7__b1__ctxstd__cg__t0__sum` vs. `bf16__base__k0__b1__ctxstd__cg__t0__sum` (154 mẫu lệch)

- **`xlsum_0001`** (`first_div_pos=29`, spec_tok=11, ref_tok=13):
  - Spec: `Nguyễn Anh Phương chia sẻ sự thất vọng khi chị gái của anh bị từ chối visa Mỹ dù có điều kiện tốt, phản ánh tình trạng thủ tục nhập cảnh Mỹ trở nên phức tạp và nghiêm ngặt hơn sau sự kiện 9-11. Nhiều ...`
  - Ref:  `Nguyễn Anh Phương chia sẻ sự thất vọng khi chị gái của anh bị từ chối visa Mỹ dù có điều kiện tốt. Nhiều độc giả bày tỏ quan điểm rằng thủ tục xin visa Mỹ hiện nay rất phức tạp và có sự kỳ thị chủng t...`
- **`xlsum_0002`** (`first_div_pos=136`, spec_tok=128282, ref_tok=129477):
  - Spec: `...000 người nghi vấn buôn bán ma túy bị giết, và ông Thaksin cho rằng tổn thất về con người là cái giá cần phải trả. Dù vẫn còn tồn tại một số vấn đề nhỏ, chính phủ cho biết đã kiểm soát được tình hình.`
  - Ref:  `...ch, hơn 2000 người nghi vấn buôn bán ma túy bị giết, và ông Thaksin cho rằng tổn thất về con người là cái giá cần trả. Dù vẫn còn tồn tại vấn đề ma túy, chính phủ cho biết đã kiểm soát được tình hình.`
- **`xlsum_0004`** (`first_div_pos=63`, spec_tok=47742, ref_tok=11):
  - Spec: `...o sản xuất yếu kém và tình hình lạm phát thấp. Quyết định này được đưa ra với sự nhất trí của uỷ ban và thể hiện sự kiên nhẫn trong việc điều chỉnh chính sách lãi suất. Một số phân tích gia cho rằng v...`
  - Ref:  `...o sản xuất yếu kém và tình hình lạm phát thấp. Quyết định này được đưa ra với sự nhất trí của uỷ ban, đồng thời thể hiện sự kiên nhẫn trong việc điều chỉnh chính sách lãi suất trong tương lai. Một số ...`
- **`xlsum_0005`** (`first_div_pos=121`, spec_tok=133884, ref_tok=479):
  - Spec: `...aeda đang hoạt động tại Trung Á, muốn thiết lập một quốc gia Hồi giáo ở khu vực từng thuộc Liên Xô. Trước đó, ba thành viên nhóm này đã bị kết án tử hình vì tham gia vụ đánh bom tại Kyrgyzstan. Chính ...`
  - Ref:  `...aeda đang hoạt động tại Trung Á, muốn thiết lập một quốc gia Hồi giáo ở khu vực từng thuộc Liên Xô. Gần đây, nhiều người bị bắt vì phát truyền đơn chống chính quyền, và các quan chức lo ngại về ảnh hư...`
- **`xlsum_0007`** (`first_div_pos=2`, spec_tok=128688, ref_tok=64061):
  - Spec: `Google được sáng lập bởi Sergey Brin và Larry Page khi họ còn học đại học, xuất hiện vào thời điểm thị trường công nghệ đang suy thoái sau cơn sốt dot-com. Với ưu điểm đơn giản, nhanh chóng và hiệu qu...`
  - Ref:  `Google được thành lập và phát triển bởi Sergey Brin và Larry Page vào thời điểm thị trường công nghệ đang trong giai đoạn suy thoái sau cơn sốt dot-com. Dù xuất hiện trong một thị trường cạnh tranh kh...`
- **`xlsum_0012`** (`first_div_pos=4`, spec_tok=128377, ref_tok=128804):
  - Spec: `Bảy người đã tự tử trong một vụ việc được phát hiện tại vùng ngoại ô phía tây Tokyo, trong đó bảy người được tìm thấy trong xe tải và hai người khác trong xe hơi, tất cả đều trong độ tuổi đôi mươi. Cả...`
  - Ref:  `Bảy người đã tử vong trong một vụ tự tử tập thể tại vùng ngoại ô phía tây Tokyo, trong khi hai thi thể khác được tìm thấy ở một chiếc xe hơi. Các nạn nhân, gồm bốn nam và ba nữ trong độ tuổi đôi mươi,...`
- **`xlsum_0014`** (`first_div_pos=152`, spec_tok=12010, ref_tok=11):
  - Spec: `...i Iraq vẫn là vấn đề chính. Tuy nhiên, ông sẽ phải đối mặt với nhiều thách thức như tình hình Israel-Gaza, lãnh đạo Palestine yếu kém và chương trình hạt nhân của Bắc Hàn và Iran. Dù vậy, hoạt động ng...`
  - Ref:  `...i Iraq vẫn là vấn đề chính. Tuy nhiên, ông sẽ phải đối mặt với nhiều thách thức như tình hình Israel, lãnh đạo Palestine yếu kém và chương trình hạt nhân của Bắc Hàn và Iran. Dù vậy, hoạt động ngoại g...`
- **`xlsum_0015`** (`first_div_pos=45`, spec_tok=15588, ref_tok=21018):
  - Spec: `...ép quân đội tham gia các chiến dịch an ninh đa quốc gia, lần đầu tiên kể từ sau năm 1945. Hiện nay, hiến pháp cấm Nhật Bản tham chiến, tuy nhiên Nhật Bản đã triển khai hơn 500 binh sĩ làm nhiệm vụ nhâ...`
  - Ref:  `...ép quân đội tham gia các chiến dịch an ninh đa quốc gia, lần đầu tiên kể từ sau năm 1945. Hiện nay, Hiến pháp Nhật không cho phép nước này tham chiến, tuy nhiên Nhật đã triển khai hơn 500 binh sĩ làm ...`
- **`xlsum_0016`** (`first_div_pos=46`, spec_tok=128249, ref_tok=272):
  - Spec: `...ại diện cho xu hướng dân chủ thân phương Tây, và Viktor Yanukovych, đương kim thủ tướng được Nga và một số phe đối lập ủng hộ. Giới quan sát nhận định có dấu hiệu gian lận và đe dọa trong quá trình bỏ...`
  - Ref:  `...ại diện cho xu hướng dân chủ thân phương Tây, và Viktor Yanukovych, đương kim thủ tướng được Nga và cựu tổng thống ủng hộ. Giới quan sát nhận định có dấu hiệu gian lận và đe dọa trong quá trình bỏ phi...`
- **`xlsum_0020`** (`first_div_pos=20`, spec_tok=15017, ref_tok=127980):
  - Spec: `Liên đoàn Phi châu đã điều một đội quân gồm 1.900 lính tới Darfur để can thiệp vào tình hình bạo lực tại khu vực Labado, nơi khoảng mười ngàn người dân đang tìm nơi trú ẩn. Sự hiện diện của lực lượng ...`
  - Ref:  `Liên đoàn Phi châu đã điều một đội quân gồm 1.900 lính tới khu vực Labado, miền Nam Darfur, để thay thế lực lượng chính phủ Sudan và bảo vệ người dân khỏi các cuộc tấn công của dân quân Janjaweed. Tro...`
- **`xlsum_0025`** (`first_div_pos=130`, spec_tok=129018, ref_tok=128780):
  - Spec: `...hân của một số người. Bạn Minh nhấn mạnh rằng mình không có ý định chửi bới ai, mà chỉ muốn góp phần thay đổi xã hội, và kêu gọi các bạn hãy tỉnh thức, học hỏi từ các nước khác để phát triển đất nước.`
  - Ref:  `...rằng mình không có ý định chửi bới ai, mà chỉ muốn góp phần thay đổi xã hội, và kêu gọi các bạn hãy nhìn lại bản thân thay vì chỉ trích cá nhân. Ông cũng nhắc nhở rằng Việt Nam cần học hỏi từ các nước...`
- **`xlsum_0028`** (`first_div_pos=72`, spec_tok=128311, ref_tok=128310):
  - Spec: `...t triển trong quan hệ song phương, Hoa Kỳ vẫn duy trì quan tâm đến các vấn đề như tự do tôn giáo và chính trị. Bà Maureen Steinbruner cho rằng Mỹ không bỏ qua các vấn đề nhân quyền nhưng sẽ tiếp cận m...`
  - Ref:  `...t triển trong quan hệ song phương, Hoa Kỳ vẫn duy trì quan tâm đến các vấn đề như tự do tôn giáo và nhân quyền. Bà Maureen Steinbruner cho rằng Mỹ không bỏ qua các vấn đề này mà sẽ tiếp tục thảo luận,...`

### `bf16__dspark__k7__b1__ctxstd__cg__t0__sum` vs. `bf16__base__k0__b1__ctxstd__cg__t0__sum` (154 mẫu lệch)

- **`xlsum_0001`** (`first_div_pos=29`, spec_tok=11, ref_tok=13):
  - Spec: `Nguyễn Anh Phương chia sẻ sự thất vọng khi chị gái của anh bị từ chối visa Mỹ dù có điều kiện tốt, phản ánh tình trạng thủ tục nhập cảnh Mỹ trở nên phức tạp và nghiêm ngặt hơn sau sự kiện 9-11. Nhiều ...`
  - Ref:  `Nguyễn Anh Phương chia sẻ sự thất vọng khi chị gái của anh bị từ chối visa Mỹ dù có điều kiện tốt. Nhiều độc giả bày tỏ quan điểm rằng thủ tục xin visa Mỹ hiện nay rất phức tạp và có sự kỳ thị chủng t...`
- **`xlsum_0002`** (`first_div_pos=136`, spec_tok=128282, ref_tok=129477):
  - Spec: `...000 người nghi vấn buôn bán ma túy bị giết, và ông Thaksin cho rằng tổn thất về con người là cái giá cần phải trả. Dù vẫn còn tồn tại một số vấn đề nhỏ, chính phủ cho biết đã kiểm soát được tình hình.`
  - Ref:  `...ch, hơn 2000 người nghi vấn buôn bán ma túy bị giết, và ông Thaksin cho rằng tổn thất về con người là cái giá cần trả. Dù vẫn còn tồn tại vấn đề ma túy, chính phủ cho biết đã kiểm soát được tình hình.`
- **`xlsum_0004`** (`first_div_pos=63`, spec_tok=47742, ref_tok=11):
  - Spec: `...o sản xuất yếu kém và tình hình lạm phát thấp. Quyết định này được đưa ra với sự nhất trí của uỷ ban và thể hiện sự kiên nhẫn trong việc điều chỉnh chính sách lãi suất. Một số phân tích gia cho rằng v...`
  - Ref:  `...o sản xuất yếu kém và tình hình lạm phát thấp. Quyết định này được đưa ra với sự nhất trí của uỷ ban, đồng thời thể hiện sự kiên nhẫn trong việc điều chỉnh chính sách lãi suất trong tương lai. Một số ...`
- **`xlsum_0005`** (`first_div_pos=121`, spec_tok=133884, ref_tok=479):
  - Spec: `...aeda đang hoạt động tại Trung Á, muốn thiết lập một quốc gia Hồi giáo ở khu vực từng thuộc Liên Xô. Trước đó, ba thành viên nhóm này đã bị kết án tử hình vì tham gia vụ đánh bom tại Kyrgyzstan. Chính ...`
  - Ref:  `...aeda đang hoạt động tại Trung Á, muốn thiết lập một quốc gia Hồi giáo ở khu vực từng thuộc Liên Xô. Gần đây, nhiều người bị bắt vì phát truyền đơn chống chính quyền, và các quan chức lo ngại về ảnh hư...`
- **`xlsum_0007`** (`first_div_pos=2`, spec_tok=128688, ref_tok=64061):
  - Spec: `Google được sáng lập bởi Sergey Brin và Larry Page khi họ còn học đại học, xuất hiện vào thời điểm thị trường công nghệ đang suy thoái sau cơn sốt dot-com. Với ưu điểm đơn giản, nhanh chóng và hiệu qu...`
  - Ref:  `Google được thành lập và phát triển bởi Sergey Brin và Larry Page vào thời điểm thị trường công nghệ đang trong giai đoạn suy thoái sau cơn sốt dot-com. Dù xuất hiện trong một thị trường cạnh tranh kh...`
- **`xlsum_0012`** (`first_div_pos=4`, spec_tok=128377, ref_tok=128804):
  - Spec: `Bảy người đã tự tử trong một vụ việc được phát hiện tại vùng ngoại ô phía tây Tokyo, trong đó bảy người được tìm thấy trong xe tải và hai người khác trong xe hơi, tất cả đều trong độ tuổi đôi mươi. Cả...`
  - Ref:  `Bảy người đã tử vong trong một vụ tự tử tập thể tại vùng ngoại ô phía tây Tokyo, trong khi hai thi thể khác được tìm thấy ở một chiếc xe hơi. Các nạn nhân, gồm bốn nam và ba nữ trong độ tuổi đôi mươi,...`
- **`xlsum_0014`** (`first_div_pos=152`, spec_tok=12010, ref_tok=11):
  - Spec: `...i Iraq vẫn là vấn đề chính. Tuy nhiên, ông sẽ phải đối mặt với nhiều thách thức như tình hình Israel-Gaza, lãnh đạo Palestine yếu kém và chương trình hạt nhân của Bắc Hàn và Iran. Dù vậy, hoạt động ng...`
  - Ref:  `...i Iraq vẫn là vấn đề chính. Tuy nhiên, ông sẽ phải đối mặt với nhiều thách thức như tình hình Israel, lãnh đạo Palestine yếu kém và chương trình hạt nhân của Bắc Hàn và Iran. Dù vậy, hoạt động ngoại g...`
- **`xlsum_0015`** (`first_div_pos=45`, spec_tok=15588, ref_tok=21018):
  - Spec: `...ép quân đội tham gia các chiến dịch an ninh đa quốc gia, lần đầu tiên kể từ sau năm 1945. Hiện nay, hiến pháp cấm Nhật Bản tham chiến, tuy nhiên Nhật Bản đã triển khai hơn 500 binh sĩ làm nhiệm vụ nhâ...`
  - Ref:  `...ép quân đội tham gia các chiến dịch an ninh đa quốc gia, lần đầu tiên kể từ sau năm 1945. Hiện nay, Hiến pháp Nhật không cho phép nước này tham chiến, tuy nhiên Nhật đã triển khai hơn 500 binh sĩ làm ...`
- **`xlsum_0016`** (`first_div_pos=46`, spec_tok=128249, ref_tok=272):
  - Spec: `...ại diện cho xu hướng dân chủ thân phương Tây, và Viktor Yanukovych, đương kim thủ tướng được Nga và một số phe đối lập ủng hộ. Giới quan sát nhận định có dấu hiệu gian lận và đe dọa trong quá trình bỏ...`
  - Ref:  `...ại diện cho xu hướng dân chủ thân phương Tây, và Viktor Yanukovych, đương kim thủ tướng được Nga và cựu tổng thống ủng hộ. Giới quan sát nhận định có dấu hiệu gian lận và đe dọa trong quá trình bỏ phi...`
- **`xlsum_0020`** (`first_div_pos=20`, spec_tok=15017, ref_tok=127980):
  - Spec: `Liên đoàn Phi châu đã điều một đội quân gồm 1.900 lính tới Darfur để can thiệp vào tình hình bạo lực tại khu vực Labado, nơi khoảng mười ngàn người dân đang tìm nơi trú ẩn. Sự hiện diện của lực lượng ...`
  - Ref:  `Liên đoàn Phi châu đã điều một đội quân gồm 1.900 lính tới khu vực Labado, miền Nam Darfur, để thay thế lực lượng chính phủ Sudan và bảo vệ người dân khỏi các cuộc tấn công của dân quân Janjaweed. Tro...`
- **`xlsum_0025`** (`first_div_pos=130`, spec_tok=129018, ref_tok=128780):
  - Spec: `...hân của một số người. Bạn Minh nhấn mạnh rằng mình không có ý định chửi bới ai, mà chỉ muốn góp phần thay đổi xã hội, và kêu gọi các bạn hãy tỉnh thức, học hỏi từ các nước khác để phát triển đất nước.`
  - Ref:  `...rằng mình không có ý định chửi bới ai, mà chỉ muốn góp phần thay đổi xã hội, và kêu gọi các bạn hãy nhìn lại bản thân thay vì chỉ trích cá nhân. Ông cũng nhắc nhở rằng Việt Nam cần học hỏi từ các nước...`
- **`xlsum_0028`** (`first_div_pos=72`, spec_tok=128311, ref_tok=128310):
  - Spec: `...t triển trong quan hệ song phương, Hoa Kỳ vẫn duy trì quan tâm đến các vấn đề như tự do tôn giáo và chính trị. Bà Maureen Steinbruner cho rằng Mỹ không bỏ qua các vấn đề nhân quyền nhưng sẽ tiếp cận m...`
  - Ref:  `...t triển trong quan hệ song phương, Hoa Kỳ vẫn duy trì quan tâm đến các vấn đề như tự do tôn giáo và nhân quyền. Bà Maureen Steinbruner cho rằng Mỹ không bỏ qua các vấn đề này mà sẽ tiếp tục thảo luận,...`

### `bf16__small06b__k5__b1__ctxstd__cg__t0__math` vs. `bf16__base__k0__b1__ctxstd__cg__t0__math` (215 mẫu lệch)

- **`mgsm_0001`** (`first_div_pos=60`, spec_tok=8947, ref_tok=2500 | `spec_pred=18`, `ref_pred=18`, `answer_changed=False`):
  - Spec: `...break it down step by step.

First, the duck lays 16 eggs each day. That's the total number of eggs produced daily. Now, Janet uses some of these eggs for her own consumption and for making muffins. T...`
  - Ref:  `...break it down step by step.

First, the duck lays 16 eggs each day. That's the total number of eggs available every day. Now, Janet uses some of these eggs for her own consumption and for making muffi...`
- **`mgsm_0002`** (`first_div_pos=238`, spec_tok=5005, ref_tok=2055 | `spec_pred=3`, `ref_pred=3`, `answer_changed=False`):
  - Spec: `...half as many white spools as green. So if green is 2, then white would be half of that, which is 1. Then total would be 2 + 1 = 3. But that seems too straightforward. Alternatively, maybe the problem ...`
  - Ref:  `...half as many white spools as green. So if green is 2, then white would be half of that, which is 1. So total would be 2 + 1 = 3 spools. But that seems too straightforward. Alternatively, maybe the pro...`
- **`mgsm_0003`** (`first_div_pos=500`, spec_tok=369, ref_tok=374 | `spec_pred=70000`, `ref_pred=70000`, `answer_changed=False`):
  - Spec: `..., which was $80k. So the new value is 80k + 150% of 80k = 200k as before.

But then, the total cost for Josh is the purchase price plus the repair cost, which is 80k + 50k = 130k. The selling price wo...`
  - Ref:  `..., which was $80k. So the new value is 80k + 150% of 80k = 200k as before.

But then, the total cost is 80k + 50k = 130k. The selling price is 200k. So profit is selling price minus total cost. 200,000...`
- **`mgsm_0004`** (`first_div_pos=46`, spec_tok=421, ref_tok=1156 | `spec_pred=180`, `ref_pred=180`, `answer_changed=False`):
  - Spec: `...ime he runs 60 meters. So the question is asking for the total distance he runs in a week.

Hmm, so if he does 3 laps each week, and each lap is 60 meters, then I need to multiply the number of laps b...`
  - Ref:  `...ime he runs 60 meters. So the question is asking for the total distance he runs in a week.

Hmm, so first, I need to figure out how much he runs each time and then multiply that by the number of times...`
- **`mgsm_0005`** (`first_div_pos=266`, spec_tok=1779, ref_tok=1990 | `spec_pred=20`, `ref_pred=20`, `answer_changed=False`):
  - Spec: `... + 25 = 40 cups. Then, 60 - 40 = 20 cups. Therefore, the last meal should be 20 cups.

Wait, let me check again. Total per day is 3 cups per chicken times 20 chickens, which is 60. Morning is 15, afte...`
  - Ref:  `... + 25 = 40 cups. Then, 60 - 40 = 20 cups. Therefore, the last meal should be 20 cups.

Wait, let me double-check. Total per day is 3 cups per chicken times 20 chickens, which is indeed 60. Morning and...`
- **`mgsm_0006`** (`first_div_pos=284`, spec_tok=13, ref_tok=11192 | `spec_pred=50`, `ref_pred=50`, `answer_changed=False`):
  - Spec: `... me calculate that.

First glass: 5 dollars. Then 15 glasses at 60% of 5. So 60% of 5 is 0.6 * 5 = 3. So each of the next 15 glasses is $3. So total cost is 5 + 15 * 3. Let me compute that. 15 * 3 is ...`
  - Ref:  `... me calculate that.

First glass: 5 dollars. Then 15 glasses at 60% of 5. So 60% of 5 is 0.6 * 5 = 3 dollars each. So total cost is 5 + 15 * 3. Let me compute that. 15 * 3 is 45, plus 5 is 50. So tota...`
- **`mgsm_0007`** (`first_div_pos=115`, spec_tok=220, ref_tok=16355 | `spec_pred=260`, `ref_pred=260`, `answer_changed=False`):
  - Spec: `...sheep. Then, Charleston has four times that number. So, Charleston's sheep would be 4 multiplied by 20. Let me calculate that: 4 * 20 = 80. So Charleston has 80 sheep.

Next, Toulouse has twice as man...`
  - Ref:  `...sheep. Then, Charleston has four times that number. So, Charleston's sheep would be 4 multiplied by Seattle's 20. Let me calculate that: 4 * 20 = 80. So Charleston has 80 sheep.

Next, Toulouse has tw...`
- **`mgsm_0008`** (`first_div_pos=167`, spec_tok=264, ref_tok=458 | `spec_pred=None`, `ref_pred=None`, `answer_changed=False`):
  - Spec: `...any interruptions, the time would be 200 GB divided by 2 GB/min, which is 100 minutes. But there's a catch here. When she reaches 40% of the file, there's a 20-minute interruption, and then she has to...`
  - Ref:  `...any interruptions, the time would be 200 GB divided by 2 GB/min, which is 100 minutes. But there's an interruption here.

The interruption happens when she reaches 40% of the file. Let me calculate wh...`
- **`mgsm_0009`** (`first_div_pos=129`, spec_tok=13, ref_tok=11 | `spec_pred=45`, `ref_pred=45`, `answer_changed=False`):
  - Spec: `...hose 4 hours.

First, let me calculate the distance he covered initially. He drove 3 hours at 60 mph. So, distance = speed × time. That would be 60 mph × 3 hours = 180 miles. So, he was 180 miles away...`
  - Ref:  `...hose 4 hours.

First, let me calculate the distance he covered initially. He drove 3 hours at 60 mph, so that's 3 * 60 = 180 miles. So, he was 180 miles away from home when he realized he forgot somet...`
- **`mgsm_0010`** (`first_div_pos=45`, spec_tok=1059, ref_tok=279 | `spec_pred=460`, `ref_pred=460`, `answer_changed=False`):
  - Spec: `...hour for the first 40 hours each week. Then, any hours beyond that are overtime, which is 1.2 times her regular hourly rate. She worked 45 hours this week. So, I need to calculate her total earnings f...`
  - Ref:  `...hour for the first 40 hours each week. Then, any hours beyond that are overtime, which is 1.2 times the regular rate. She worked 45 hours this week. So, I need to calculate her total earnings.

First,...`
- **`mgsm_0011`** (`first_div_pos=27`, spec_tok=429, ref_tok=594 | `spec_pred=366`, `ref_pred=366`, `answer_changed=False`):
  - Spec: `...>
Okay, let's see. I need to solve this problem step by step. So, the problem is about a new program that has downloads over three months. Let me break it down.

First, the first month has 60 download...`
  - Ref:  `...>
Okay, let's see. I need to solve this problem step by step. So, the problem is about a new program's download counts over three months. Let me break it down.

First, the first month has 60 downloads...`
- **`mgsm_0012`** (`first_div_pos=240`, spec_tok=6771, ref_tok=88190 | `spec_pred=694`, `ref_pred=694`, `answer_changed=False`):
  - Spec: `...ake at $80 each. That's 2*80 = 160 dollars.

Then, 6 tá of small cheese pastries at $55 each. 6*55. Let me do 5*55=275 and 1*55=55, so total 275+55=330 dollars.

Now, add all three amounts together: 2...`
  - Ref:  `...ake at $80 each. That's 2*80 = 160 dollars.

Then, 6 tá of small cheese pastries at $55 each. 6*55. Hmm, 5*55 is 275, plus 1*55 is 55, so total 330 dollars.

Now, add all three amounts together: 204 +...`

### `bf16__eagle3__k5__b1__ctxstd__cg__t0__math` vs. `bf16__base__k0__b1__ctxstd__cg__t0__math` (215 mẫu lệch)

- **`mgsm_0001`** (`first_div_pos=60`, spec_tok=8947, ref_tok=2500 | `spec_pred=18`, `ref_pred=18`, `answer_changed=False`):
  - Spec: `...break it down step by step.

First, the duck lays 16 eggs each day. That's the total number of eggs produced daily. Now, Janet uses some of these eggs for her own consumption and for making muffins. T...`
  - Ref:  `...break it down step by step.

First, the duck lays 16 eggs each day. That's the total number of eggs available every day. Now, Janet uses some of these eggs for her own consumption and for making muffi...`
- **`mgsm_0002`** (`first_div_pos=238`, spec_tok=5005, ref_tok=2055 | `spec_pred=3`, `ref_pred=3`, `answer_changed=False`):
  - Spec: `...half as many white spools as green. So if green is 2, then white would be half of that, which is 1. Then total would be 2 + 1 = 3. But that seems too straightforward. Alternatively, maybe the problem ...`
  - Ref:  `...half as many white spools as green. So if green is 2, then white would be half of that, which is 1. So total would be 2 + 1 = 3 spools. But that seems too straightforward. Alternatively, maybe the pro...`
- **`mgsm_0003`** (`first_div_pos=500`, spec_tok=369, ref_tok=374 | `spec_pred=70000`, `ref_pred=70000`, `answer_changed=False`):
  - Spec: `..., which was $80k. So the new value is 80k + 150% of 80k = 200k as before.

But then, the total cost for Josh is the purchase price plus the repair cost, which is 80k + 50k = 130k. The selling price wo...`
  - Ref:  `..., which was $80k. So the new value is 80k + 150% of 80k = 200k as before.

But then, the total cost is 80k + 50k = 130k. The selling price is 200k. So profit is selling price minus total cost. 200,000...`
- **`mgsm_0004`** (`first_div_pos=46`, spec_tok=421, ref_tok=1156 | `spec_pred=180`, `ref_pred=180`, `answer_changed=False`):
  - Spec: `...ime he runs 60 meters. So the question is asking for the total distance he runs in a week.

Hmm, so if he does 3 laps each week, and each lap is 60 meters, then I need to multiply the number of laps b...`
  - Ref:  `...ime he runs 60 meters. So the question is asking for the total distance he runs in a week.

Hmm, so first, I need to figure out how much he runs each time and then multiply that by the number of times...`
- **`mgsm_0005`** (`first_div_pos=266`, spec_tok=1779, ref_tok=1990 | `spec_pred=20`, `ref_pred=20`, `answer_changed=False`):
  - Spec: `... + 25 = 40 cups. Then, 60 - 40 = 20 cups. Therefore, the last meal should be 20 cups.

Wait, let me check again. Total per day is 3 cups per chicken times 20 chickens, which is 60. Morning is 15, afte...`
  - Ref:  `... + 25 = 40 cups. Then, 60 - 40 = 20 cups. Therefore, the last meal should be 20 cups.

Wait, let me double-check. Total per day is 3 cups per chicken times 20 chickens, which is indeed 60. Morning and...`
- **`mgsm_0006`** (`first_div_pos=284`, spec_tok=13, ref_tok=11192 | `spec_pred=50`, `ref_pred=50`, `answer_changed=False`):
  - Spec: `... me calculate that.

First glass: 5 dollars. Then 15 glasses at 60% of 5. So 60% of 5 is 0.6 * 5 = 3. So each of the next 15 glasses is $3. So total cost is 5 + 15 * 3. Let me compute that. 15 * 3 is ...`
  - Ref:  `... me calculate that.

First glass: 5 dollars. Then 15 glasses at 60% of 5. So 60% of 5 is 0.6 * 5 = 3 dollars each. So total cost is 5 + 15 * 3. Let me compute that. 15 * 3 is 45, plus 5 is 50. So tota...`
- **`mgsm_0007`** (`first_div_pos=115`, spec_tok=220, ref_tok=16355 | `spec_pred=260`, `ref_pred=260`, `answer_changed=False`):
  - Spec: `...sheep. Then, Charleston has four times that number. So, Charleston's sheep would be 4 multiplied by 20. Let me calculate that: 4 * 20 = 80. So Charleston has 80 sheep.

Next, Toulouse has twice as man...`
  - Ref:  `...sheep. Then, Charleston has four times that number. So, Charleston's sheep would be 4 multiplied by Seattle's 20. Let me calculate that: 4 * 20 = 80. So Charleston has 80 sheep.

Next, Toulouse has tw...`
- **`mgsm_0008`** (`first_div_pos=167`, spec_tok=264, ref_tok=458 | `spec_pred=None`, `ref_pred=None`, `answer_changed=False`):
  - Spec: `...any interruptions, the time would be 200 GB divided by 2 GB/min, which is 100 minutes. But there's a catch here. When she reaches 40% of the file, there's a 20-minute interruption, and then she has to...`
  - Ref:  `...any interruptions, the time would be 200 GB divided by 2 GB/min, which is 100 minutes. But there's an interruption here.

The interruption happens when she reaches 40% of the file. Let me calculate wh...`
- **`mgsm_0009`** (`first_div_pos=129`, spec_tok=13, ref_tok=11 | `spec_pred=45`, `ref_pred=45`, `answer_changed=False`):
  - Spec: `...hose 4 hours.

First, let me calculate the distance he covered initially. He drove 3 hours at 60 mph. So, distance = speed × time. That would be 60 mph × 3 hours = 180 miles. So, he was 180 miles away...`
  - Ref:  `...hose 4 hours.

First, let me calculate the distance he covered initially. He drove 3 hours at 60 mph, so that's 3 * 60 = 180 miles. So, he was 180 miles away from home when he realized he forgot somet...`
- **`mgsm_0010`** (`first_div_pos=45`, spec_tok=1059, ref_tok=279 | `spec_pred=460`, `ref_pred=460`, `answer_changed=False`):
  - Spec: `...hour for the first 40 hours each week. Then, any hours beyond that are overtime, which is 1.2 times her regular hourly rate. She worked 45 hours this week. So, I need to calculate her total earnings f...`
  - Ref:  `...hour for the first 40 hours each week. Then, any hours beyond that are overtime, which is 1.2 times the regular rate. She worked 45 hours this week. So, I need to calculate her total earnings.

First,...`
- **`mgsm_0011`** (`first_div_pos=27`, spec_tok=429, ref_tok=594 | `spec_pred=366`, `ref_pred=366`, `answer_changed=False`):
  - Spec: `...>
Okay, let's see. I need to solve this problem step by step. So, the problem is about a new program that has downloads over three months. Let me break it down.

First, the first month has 60 download...`
  - Ref:  `...>
Okay, let's see. I need to solve this problem step by step. So, the problem is about a new program's download counts over three months. Let me break it down.

First, the first month has 60 downloads...`
- **`mgsm_0012`** (`first_div_pos=240`, spec_tok=6771, ref_tok=88190 | `spec_pred=694`, `ref_pred=694`, `answer_changed=False`):
  - Spec: `...ake at $80 each. That's 2*80 = 160 dollars.

Then, 6 tá of small cheese pastries at $55 each. 6*55. Let me do 5*55=275 and 1*55=55, so total 275+55=330 dollars.

Now, add all three amounts together: 2...`
  - Ref:  `...ake at $80 each. That's 2*80 = 160 dollars.

Then, 6 tá of small cheese pastries at $55 each. 6*55. Hmm, 5*55 is 275, plus 1*55 is 55, so total 330 dollars.

Now, add all three amounts together: 204 +...`

### `bf16__dflash__k7__b1__ctxstd__cg__t0__math` vs. `bf16__base__k0__b1__ctxstd__cg__t0__math` (215 mẫu lệch)

- **`mgsm_0001`** (`first_div_pos=60`, spec_tok=8947, ref_tok=2500 | `spec_pred=18`, `ref_pred=18`, `answer_changed=False`):
  - Spec: `...break it down step by step.

First, the duck lays 16 eggs each day. That's the total number of eggs produced daily. Now, Janet uses some of these eggs for her own consumption and for making muffins. T...`
  - Ref:  `...break it down step by step.

First, the duck lays 16 eggs each day. That's the total number of eggs available every day. Now, Janet uses some of these eggs for her own consumption and for making muffi...`
- **`mgsm_0002`** (`first_div_pos=238`, spec_tok=5005, ref_tok=2055 | `spec_pred=3`, `ref_pred=3`, `answer_changed=False`):
  - Spec: `...half as many white spools as green. So if green is 2, then white would be half of that, which is 1. Then total would be 2 + 1 = 3. But that seems too straightforward. Alternatively, maybe the problem ...`
  - Ref:  `...half as many white spools as green. So if green is 2, then white would be half of that, which is 1. So total would be 2 + 1 = 3 spools. But that seems too straightforward. Alternatively, maybe the pro...`
- **`mgsm_0003`** (`first_div_pos=500`, spec_tok=369, ref_tok=374 | `spec_pred=70000`, `ref_pred=70000`, `answer_changed=False`):
  - Spec: `..., which was $80k. So the new value is 80k + 150% of 80k = 200k as before.

But then, the total cost for Josh is the purchase price plus the repair cost, which is 80k + 50k = 130k. The selling price wo...`
  - Ref:  `..., which was $80k. So the new value is 80k + 150% of 80k = 200k as before.

But then, the total cost is 80k + 50k = 130k. The selling price is 200k. So profit is selling price minus total cost. 200,000...`
- **`mgsm_0004`** (`first_div_pos=46`, spec_tok=421, ref_tok=1156 | `spec_pred=180`, `ref_pred=180`, `answer_changed=False`):
  - Spec: `...ime he runs 60 meters. So the question is asking for the total distance he runs in a week.

Hmm, so if he does 3 laps each week, and each lap is 60 meters, then I need to multiply the number of laps b...`
  - Ref:  `...ime he runs 60 meters. So the question is asking for the total distance he runs in a week.

Hmm, so first, I need to figure out how much he runs each time and then multiply that by the number of times...`
- **`mgsm_0005`** (`first_div_pos=266`, spec_tok=1779, ref_tok=1990 | `spec_pred=20`, `ref_pred=20`, `answer_changed=False`):
  - Spec: `... + 25 = 40 cups. Then, 60 - 40 = 20 cups. Therefore, the last meal should be 20 cups.

Wait, let me check again. Total per day is 3 cups per chicken times 20 chickens, which is 60. Morning is 15, afte...`
  - Ref:  `... + 25 = 40 cups. Then, 60 - 40 = 20 cups. Therefore, the last meal should be 20 cups.

Wait, let me double-check. Total per day is 3 cups per chicken times 20 chickens, which is indeed 60. Morning and...`
- **`mgsm_0006`** (`first_div_pos=284`, spec_tok=13, ref_tok=11192 | `spec_pred=50`, `ref_pred=50`, `answer_changed=False`):
  - Spec: `... me calculate that.

First glass: 5 dollars. Then 15 glasses at 60% of 5. So 60% of 5 is 0.6 * 5 = 3. So each of the next 15 glasses is $3. So total cost is 5 + 15 * 3. Let me compute that. 15 * 3 is ...`
  - Ref:  `... me calculate that.

First glass: 5 dollars. Then 15 glasses at 60% of 5. So 60% of 5 is 0.6 * 5 = 3 dollars each. So total cost is 5 + 15 * 3. Let me compute that. 15 * 3 is 45, plus 5 is 50. So tota...`
- **`mgsm_0007`** (`first_div_pos=115`, spec_tok=220, ref_tok=16355 | `spec_pred=260`, `ref_pred=260`, `answer_changed=False`):
  - Spec: `...sheep. Then, Charleston has four times that number. So, Charleston's sheep would be 4 multiplied by 20. Let me calculate that: 4 * 20 = 80. So Charleston has 80 sheep.

Next, Toulouse has twice as man...`
  - Ref:  `...sheep. Then, Charleston has four times that number. So, Charleston's sheep would be 4 multiplied by Seattle's 20. Let me calculate that: 4 * 20 = 80. So Charleston has 80 sheep.

Next, Toulouse has tw...`
- **`mgsm_0008`** (`first_div_pos=167`, spec_tok=264, ref_tok=458 | `spec_pred=None`, `ref_pred=None`, `answer_changed=False`):
  - Spec: `...any interruptions, the time would be 200 GB divided by 2 GB/min, which is 100 minutes. But there's a catch here. When she reaches 40% of the file, there's a 20-minute interruption, and then she has to...`
  - Ref:  `...any interruptions, the time would be 200 GB divided by 2 GB/min, which is 100 minutes. But there's an interruption here.

The interruption happens when she reaches 40% of the file. Let me calculate wh...`
- **`mgsm_0009`** (`first_div_pos=129`, spec_tok=13, ref_tok=11 | `spec_pred=45`, `ref_pred=45`, `answer_changed=False`):
  - Spec: `...hose 4 hours.

First, let me calculate the distance he covered initially. He drove 3 hours at 60 mph. So, distance = speed × time. That would be 60 mph × 3 hours = 180 miles. So, he was 180 miles away...`
  - Ref:  `...hose 4 hours.

First, let me calculate the distance he covered initially. He drove 3 hours at 60 mph, so that's 3 * 60 = 180 miles. So, he was 180 miles away from home when he realized he forgot somet...`
- **`mgsm_0010`** (`first_div_pos=45`, spec_tok=1059, ref_tok=279 | `spec_pred=460`, `ref_pred=460`, `answer_changed=False`):
  - Spec: `...hour for the first 40 hours each week. Then, any hours beyond that are overtime, which is 1.2 times her regular hourly rate. She worked 45 hours this week. So, I need to calculate her total earnings f...`
  - Ref:  `...hour for the first 40 hours each week. Then, any hours beyond that are overtime, which is 1.2 times the regular rate. She worked 45 hours this week. So, I need to calculate her total earnings.

First,...`
- **`mgsm_0011`** (`first_div_pos=27`, spec_tok=429, ref_tok=594 | `spec_pred=366`, `ref_pred=366`, `answer_changed=False`):
  - Spec: `...>
Okay, let's see. I need to solve this problem step by step. So, the problem is about a new program that has downloads over three months. Let me break it down.

First, the first month has 60 download...`
  - Ref:  `...>
Okay, let's see. I need to solve this problem step by step. So, the problem is about a new program's download counts over three months. Let me break it down.

First, the first month has 60 downloads...`
- **`mgsm_0012`** (`first_div_pos=240`, spec_tok=6771, ref_tok=88190 | `spec_pred=694`, `ref_pred=694`, `answer_changed=False`):
  - Spec: `...ake at $80 each. That's 2*80 = 160 dollars.

Then, 6 tá of small cheese pastries at $55 each. 6*55. Let me do 5*55=275 and 1*55=55, so total 275+55=330 dollars.

Now, add all three amounts together: 2...`
  - Ref:  `...ake at $80 each. That's 2*80 = 160 dollars.

Then, 6 tá of small cheese pastries at $55 each. 6*55. Hmm, 5*55 is 275, plus 1*55 is 55, so total 330 dollars.

Now, add all three amounts together: 204 +...`

### `bf16__dspark__k7__b1__ctxstd__cg__t0__math` vs. `bf16__base__k0__b1__ctxstd__cg__t0__math` (215 mẫu lệch)

- **`mgsm_0001`** (`first_div_pos=60`, spec_tok=8947, ref_tok=2500 | `spec_pred=18`, `ref_pred=18`, `answer_changed=False`):
  - Spec: `...break it down step by step.

First, the duck lays 16 eggs each day. That's the total number of eggs produced daily. Now, Janet uses some of these eggs for her own consumption and for making muffins. T...`
  - Ref:  `...break it down step by step.

First, the duck lays 16 eggs each day. That's the total number of eggs available every day. Now, Janet uses some of these eggs for her own consumption and for making muffi...`
- **`mgsm_0002`** (`first_div_pos=238`, spec_tok=5005, ref_tok=2055 | `spec_pred=3`, `ref_pred=3`, `answer_changed=False`):
  - Spec: `...half as many white spools as green. So if green is 2, then white would be half of that, which is 1. Then total would be 2 + 1 = 3. But that seems too straightforward. Alternatively, maybe the problem ...`
  - Ref:  `...half as many white spools as green. So if green is 2, then white would be half of that, which is 1. So total would be 2 + 1 = 3 spools. But that seems too straightforward. Alternatively, maybe the pro...`
- **`mgsm_0003`** (`first_div_pos=500`, spec_tok=369, ref_tok=374 | `spec_pred=70000`, `ref_pred=70000`, `answer_changed=False`):
  - Spec: `..., which was $80k. So the new value is 80k + 150% of 80k = 200k as before.

But then, the total cost for Josh is the purchase price plus the repair cost, which is 80k + 50k = 130k. The selling price wo...`
  - Ref:  `..., which was $80k. So the new value is 80k + 150% of 80k = 200k as before.

But then, the total cost is 80k + 50k = 130k. The selling price is 200k. So profit is selling price minus total cost. 200,000...`
- **`mgsm_0004`** (`first_div_pos=46`, spec_tok=421, ref_tok=1156 | `spec_pred=180`, `ref_pred=180`, `answer_changed=False`):
  - Spec: `...ime he runs 60 meters. So the question is asking for the total distance he runs in a week.

Hmm, so if he does 3 laps each week, and each lap is 60 meters, then I need to multiply the number of laps b...`
  - Ref:  `...ime he runs 60 meters. So the question is asking for the total distance he runs in a week.

Hmm, so first, I need to figure out how much he runs each time and then multiply that by the number of times...`
- **`mgsm_0005`** (`first_div_pos=266`, spec_tok=1779, ref_tok=1990 | `spec_pred=20`, `ref_pred=20`, `answer_changed=False`):
  - Spec: `... + 25 = 40 cups. Then, 60 - 40 = 20 cups. Therefore, the last meal should be 20 cups.

Wait, let me check again. Total per day is 3 cups per chicken times 20 chickens, which is 60. Morning is 15, afte...`
  - Ref:  `... + 25 = 40 cups. Then, 60 - 40 = 20 cups. Therefore, the last meal should be 20 cups.

Wait, let me double-check. Total per day is 3 cups per chicken times 20 chickens, which is indeed 60. Morning and...`
- **`mgsm_0006`** (`first_div_pos=284`, spec_tok=13, ref_tok=11192 | `spec_pred=50`, `ref_pred=50`, `answer_changed=False`):
  - Spec: `... me calculate that.

First glass: 5 dollars. Then 15 glasses at 60% of 5. So 60% of 5 is 0.6 * 5 = 3. So each of the next 15 glasses is $3. So total cost is 5 + 15 * 3. Let me compute that. 15 * 3 is ...`
  - Ref:  `... me calculate that.

First glass: 5 dollars. Then 15 glasses at 60% of 5. So 60% of 5 is 0.6 * 5 = 3 dollars each. So total cost is 5 + 15 * 3. Let me compute that. 15 * 3 is 45, plus 5 is 50. So tota...`
- **`mgsm_0007`** (`first_div_pos=115`, spec_tok=220, ref_tok=16355 | `spec_pred=260`, `ref_pred=260`, `answer_changed=False`):
  - Spec: `...sheep. Then, Charleston has four times that number. So, Charleston's sheep would be 4 multiplied by 20. Let me calculate that: 4 * 20 = 80. So Charleston has 80 sheep.

Next, Toulouse has twice as man...`
  - Ref:  `...sheep. Then, Charleston has four times that number. So, Charleston's sheep would be 4 multiplied by Seattle's 20. Let me calculate that: 4 * 20 = 80. So Charleston has 80 sheep.

Next, Toulouse has tw...`
- **`mgsm_0008`** (`first_div_pos=167`, spec_tok=264, ref_tok=458 | `spec_pred=None`, `ref_pred=None`, `answer_changed=False`):
  - Spec: `...any interruptions, the time would be 200 GB divided by 2 GB/min, which is 100 minutes. But there's a catch here. When she reaches 40% of the file, there's a 20-minute interruption, and then she has to...`
  - Ref:  `...any interruptions, the time would be 200 GB divided by 2 GB/min, which is 100 minutes. But there's an interruption here.

The interruption happens when she reaches 40% of the file. Let me calculate wh...`
- **`mgsm_0009`** (`first_div_pos=129`, spec_tok=13, ref_tok=11 | `spec_pred=45`, `ref_pred=45`, `answer_changed=False`):
  - Spec: `...hose 4 hours.

First, let me calculate the distance he covered initially. He drove 3 hours at 60 mph. So, distance = speed × time. That would be 60 mph × 3 hours = 180 miles. So, he was 180 miles away...`
  - Ref:  `...hose 4 hours.

First, let me calculate the distance he covered initially. He drove 3 hours at 60 mph, so that's 3 * 60 = 180 miles. So, he was 180 miles away from home when he realized he forgot somet...`
- **`mgsm_0010`** (`first_div_pos=45`, spec_tok=1059, ref_tok=279 | `spec_pred=460`, `ref_pred=460`, `answer_changed=False`):
  - Spec: `...hour for the first 40 hours each week. Then, any hours beyond that are overtime, which is 1.2 times her regular hourly rate. She worked 45 hours this week. So, I need to calculate her total earnings f...`
  - Ref:  `...hour for the first 40 hours each week. Then, any hours beyond that are overtime, which is 1.2 times the regular rate. She worked 45 hours this week. So, I need to calculate her total earnings.

First,...`
- **`mgsm_0011`** (`first_div_pos=27`, spec_tok=429, ref_tok=594 | `spec_pred=366`, `ref_pred=366`, `answer_changed=False`):
  - Spec: `...>
Okay, let's see. I need to solve this problem step by step. So, the problem is about a new program that has downloads over three months. Let me break it down.

First, the first month has 60 download...`
  - Ref:  `...>
Okay, let's see. I need to solve this problem step by step. So, the problem is about a new program's download counts over three months. Let me break it down.

First, the first month has 60 downloads...`
- **`mgsm_0012`** (`first_div_pos=240`, spec_tok=6771, ref_tok=88190 | `spec_pred=694`, `ref_pred=694`, `answer_changed=False`):
  - Spec: `...ake at $80 each. That's 2*80 = 160 dollars.

Then, 6 tá of small cheese pastries at $55 each. 6*55. Let me do 5*55=275 and 1*55=55, so total 275+55=330 dollars.

Now, add all three amounts together: 2...`
  - Ref:  `...ake at $80 each. That's 2*80 = 160 dollars.

Then, 6 tá of small cheese pastries at $55 each. 6*55. Hmm, 5*55 is 275, plus 1*55 is 55, so total 330 dollars.

Now, add all three amounts together: 204 +...`
