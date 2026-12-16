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
