# Thống kê dữ liệu Threads

Số liệu ngày 16/12/2026, tính từ [combined.csv](../../data/combined.csv) và `data/preprocessed.csv` theo [cấu hình hiện tại](../../config/CONFIG.toml). Mốc thời gian là `posted_at` theo giờ Việt Nam (UTC+7). Mỗi bài là một bản ghi CSV, có thể chứa nhiều dòng văn bản.

## Từ dữ liệu gốc đến ba fold

| Bước | Bài bị loại ở bước này | Bài còn lại |
|---|---:|---:|
| Đọc dữ liệu gốc | — | 3.093 |
| Bỏ nội dung trống | 12 | 3.081 |
| Bỏ nội dung gốc trùng chính xác | 5 | 3.076 |
| Giữ bài được nhận diện là tiếng Việt | 753 | 2.323 |
| Giữ bài có ít nhất 15 từ sau làm sạch | 644 | 1.679 |
| Tách từ bằng pyvi | 0 | 1.679 |
| Giữ bài thuộc ba khung thời gian | 6 | 1.673 |

[preprocess.py](preprocess.py) nhận diện tiếng Việt theo tỷ lệ từ có ký tự đặc trưng, với ngưỡng 0,2. Các bài còn lại được phân loại bằng Lingua. Ngưỡng độ dài áp dụng cho `clean_text` tách theo khoảng trắng, trước khi [segment.py](segment.py) tạo `seg_text`.

- Sau tiền xử lý có 1.679 URL khác nhau. Độ dài `clean_text` có trung vị 36 từ, trung bình 47,42 từ, ngắn nhất 15 và dài nhất 136 từ.
- Cột `seg_text` có 77.119 token nếu đếm theo khoảng trắng, gồm cả dấu câu. Trong đó có 9.940 lượt xuất hiện của token chứa dấu gạch dưới như `bóng_đá`.
- Bài sớm nhất đăng ngày 26/05/2026, muộn nhất ngày 13/12/2026. Có 42 ngày có dữ liệu, trung vị 42 bài/ngày và đỉnh 86 bài vào 25/11. Ngày trống chỉ cho biết bộ dữ liệu không có bản ghi ngày đó.

## Ba khung thời gian

[split.py](split.py) duyệt ba khoảng liên tiếp, không chồng lấn. Chênh lệch giữa khung lớn nhất và nhỏ nhất được giới hạn ở 5 ngày lịch và 100 bài. Tối đa hóa số bài được giữ, sau đó ưu tiên chênh lệch số bài nhỏ hơn rồi đến chênh lệch độ dài nhỏ hơn. Ngày đầu và cuối đều được tính.

| Fold | Khoảng ngày đăng năm 2026 | Ngày lịch | Ngày có bài | Số bài | Ngày nhiều bài nhất |
|---|---|---:|---:|---:|---|
| 1 | 27/10 – 13/11 | 18 | 13 | 525 | 05/11 (67 bài) |
| 2 | 14/11 – 30/11 | 17 | 12 | 527 | 25/11 (86 bài) |
| 3 | 01/12 – 13/12 | 13 | 12 | 621 | 09/12 (77 bài) |
| **Tổng** | **27/10 – 13/12** | **48** | **37** | **1.673** | |

Ba fold giữ **99,64%** số bài sau tiền xử lý, chênh tối đa 5 ngày và 96 bài. Sáu bài ngoài khung gồm một bài vào mỗi ngày 26/05, 09/09, 18/09, 24/10 và hai bài ngày 26/10.

## Nội dung bài viết có thay đổi giữa các fold không?

**Có sự dịch chuyển phân bố nội dung (data drift), rõ nhất giữa fold 1 và fold 3.** Một số chủ đề thay đổi mạnh trong vài ngày, nhưng chưa đủ bằng chứng để kết luận nội dung thay đổi mạnh và đồng đều qua cả ba giai đoạn. Fold 2 và fold 3 khó phân biệt nhất theo cả từ vựng và ngữ nghĩa.

Phân tích ngày 17/12/2026 gộp train, validation và test trong từng fold, đối chiếu URL, thời điểm đăng và nội dung gốc của cả 1.673 bài với [combined.csv](../../data/combined.csv). Vì hai cách chia giữ nguyên các bài trong mỗi khung, nhận xét này áp dụng cho cả cắt dọc và cắt ngang.

### Những thay đổi thấy trong bài gốc

| Từ hoặc cụm từ xuất hiện trong bài | Fold 1 · 525 bài | Fold 2 · 527 bài | Fold 3 · 621 bài |
|---|---:|---:|---:|
| đọc sách, tự học, luyện thi, ôn thi, IELTS | 29 (5,5%) | 4 (0,8%) | 1 (0,2%) |
| Ngày Văn hóa | 0 | 17 (3,2%) | 0 |
| quà | 1 (0,2%) | 8 (1,5%) | 34 (5,5%) |
| Giáng sinh, Noel | 0 | 3 (0,6%) | 17 (2,7%) |
| mụn, da dầu, da khô, dưỡng da, skincare, kem chống nắng | 3 (0,6%) | 1 (0,2%) | 27 (4,3%) |

Mỗi dòng đếm bài có ít nhất một từ hoặc cụm từ trong nhóm, không phân biệt hoa thường và thống nhất “hoá” với “hóa”. Một bài có thể thuộc nhiều dòng. Các nhóm được chọn sau khi đọc mẫu bài và xem tần suất từ, nên tỷ lệ chỉ phản ánh lượt nhắc đến các từ này.

- **Fold 1** có các bài rủ lập nhóm đọc sách, hỏi tài liệu tự học và chia sẻ kinh nghiệm ôn thi. Nhóm từ này xuất hiện ở 7 ngày khác nhau.
- **Fold 2** có một đợt thảo luận ngắn về chương trình nghệ thuật và pháo hoa nhân Ngày Văn hóa. Trong 17 bài nhắc cụm từ này, 16 bài đăng từ 23 đến 25/11.
- **Fold 3** có nhiều bài xin gợi ý quà tặng và hỏi cách chăm sóc da. Chỉ 10 trong 34 bài nhắc “quà” có nhắc thêm Giáng sinh hoặc Noel. Cả 27 bài có từ khóa về da đều tập trung từ 09 đến 13/12.

### Mức độ khác biệt trên toàn bộ bài viết

Nhóm dùng hồi quy logistic để kiểm tra xem chỉ dựa vào nội dung có thể phân biệt hai giai đoạn đăng bài hay không. Nhóm thử hai cách biểu diễn gồm TF-IDF trên từ đơn của văn bản gốc (bỏ URL, lượt nhắc tài khoản, số và chữ “Translate”) và Bi-encoder cố định trên văn bản đã tách từ.

Với mỗi cặp fold, nhóm chia ngẫu nhiên các ngày có bài của từng fold thành 4 phần, lần lượt giữ lại một phần để kiểm tra và lặp 30 lần với seed 42. Mỗi lần, các bài cùng ngày nằm trọn trong tập học hoặc tập kiểm tra. AUC bằng 0,5 tương ứng với xếp hạng ngẫu nhiên, càng gần 1 thì hai giai đoạn càng dễ phân biệt.

| Cặp fold | AUC trung bình với TF-IDF | AUC trung bình với Bi-encoder | Bi-encoder sau khi loại bài chứa từ khóa trong bảng |
|---|---:|---:|---:|
| 1 và 2 | 0,714 | 0,736 | 0,724 |
| 1 và 3 | 0,756 | 0,772 | 0,756 |
| 2 và 3 | 0,650 | 0,655 | 0,614 |

Khi phân ngẫu nhiên nguyên ngày vào hai nhóm và giữ nguyên số ngày mỗi nhóm, AUC trung bình của Bi-encoder qua 200 lần chỉ từ 0,499 đến 0,503 tùy cặp. Với các khung thời gian thực, ngay cả sau khi loại 134 bài khớp ít nhất một nhóm từ khóa, fold 1 và fold 3 vẫn dễ phân biệt nhất. Khác biệt có thể đến từ cả chủ đề lẫn cách diễn đạt. Kết luận giới hạn trong 37 ngày có bài vì cách thu thập cũng có thể ảnh hưởng đến loại nội dung xuất hiện trong mẫu.

**Hệ quả cho thí nghiệm.** Ngay trong fold 3, khi cắt dọc, tỷ lệ bài có từ khóa về da tăng từ 8/468 (1,7%) trên train lên 10/78 (12,8%) trên test. Khi cắt ngang với seed 42, hai tỷ lệ tương ứng là 14/435 (3,2%) và 6/93 (6,5%). Trong ví dụ này, cắt ngang thu hẹp chênh lệch giữa train và test nhưng vẫn giữ nguyên khác biệt giữa ba khung thời gian.

## Cắt dọc theo ngày đăng

Mỗi fold có hai mốc cắt. Train đứng trước validation, validation đứng trước test. Hai mốc được chọn để tổng bình phương sai lệch của ba tỷ lệ bài so với 70% / 15% / 15% nhỏ nhất. Mỗi tập có ít nhất một bài. Khi hòa điểm, ưu tiên mốc sớm hơn.

| Fold | Train | Validation | Test |
|---|---|---|---|
| 1 | 27/10 – 04/11 · 348 (66,29%) | 05/11 · 67 (12,76%) | 06/11 – 13/11 · 110 (20,95%) |
| 2 | 14/11 – 26/11 · 375 (71,16%) | 27/11 – 28/11 · 81 (15,37%) | 29/11 – 30/11 · 71 (13,47%) |
| 3 | 01/12 – 09/12 · 468 (75,36%) | 10/12 · 75 (12,08%) | 11/12 – 13/12 · 78 (12,56%) |
| **Tổng** | **1.191 (71,19%)** | **223 (13,33%)** | **259 (15,48%)** |

Cắt dọc đo khả năng gán bài ở giai đoạn sau vào các cụm học từ giai đoạn trước. Chẳng hạn, ở fold 1, riêng ngày 06/11 có 53 bài. Dịch mốc cắt qua ngày đó làm tỷ lệ test thay đổi hơn 10 điểm phần trăm.

## Cắt ngang trong từng ngày

Vẫn dùng cùng 1.673 bài và giữ nguyên ba khung. Mỗi ngày có ít nhất ba bài dành trước một bài cho mỗi tập. Các bài còn lại lần lượt được phân cho tập đang thiếu nhiều nhất so với mục tiêu lũy kế trong fold. Khi bằng nhau, thứ tự ưu tiên là train, val, test. Mỗi fold bắt đầu lại phép tính này.

- Ngày có một bài đưa vào train. Ngày có hai bài đưa một vào train, bài kia vào tập đang thiếu nhiều hơn giữa val và test.
- Trong 37 ngày có bài, 36 ngày có đủ cả ba tập. Riêng 12/11 chỉ có một bài và thuộc train.
- Script xáo trộn nhãn tập trong từng ngày bằng NumPy với `project.random_state = 42`, rồi ghi từng CSV theo thứ tự đăng. Đổi seed có thể thay đổi bài thuộc mỗi tập, số lượng từng ngày giữ nguyên.

| Fold | Train | Validation | Test |
|---|---:|---:|---:|
| 1 | 367 (69,90%) | 79 (15,05%) | 79 (15,05%) |
| 2 | 369 (70,02%) | 79 (14,99%) | 79 (14,99%) |
| 3 | 435 (70,05%) | 93 (14,98%) | 93 (14,98%) |
| **Tổng** | **1.171 (69,99%)** | **251 (15,00%)** | **251 (15,00%)** |

Cắt ngang đo khả năng gán các bài khác trong cùng giai đoạn. Bài cùng ngày có thể cùng nhắc đến một sự kiện ở cả train và test. Hai chiến lược có tập test khác nhau, nên khi báo cáo điểm cần ghi rõ cách chia.

## Kiểm tra lại

Từ thư mục gốc, sau khi chạy tiền xử lý và tách từ, dùng hai lệnh sau để xem số lượng mà không ghi đè CSV.

```bash
uv run --project config python -m src.data.split --strategy vertical --analyze-folds
uv run --project config python -m src.data.split --strategy horizontal --analyze-folds
```

Xem [notebook EDA](../eda.ipynb) để đối chiếu phân bố theo ngày và [README](../../README.md) để chọn chiến lược cho toàn bộ pipeline.
