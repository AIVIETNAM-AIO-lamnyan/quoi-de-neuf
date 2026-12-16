# Quoi de Neuf? — Phân cụm bài viết tiếng Việt trên Threads

**Quoi de Neuf?** tìm các nhóm bài viết có nội dung gần nhau trên Threads và trích xuất từ khóa để mô tả từng nhóm. Dự án so sánh cách biểu diễn văn bản và thuật toán phân cụm trên hai khía cạnh, gồm mức độ tách biệt giữa các cụm và chất lượng từ khóa đại diện.

## Tổng quan pipeline

```mermaid
flowchart TD
    A["data/combined.csv · 3.093 bài"] --> B["Làm sạch tiếng Việt và tách từ bằng pyvi"]
    B --> C["Chia theo thời gian · 3 fold"]
    C --> D["Train và validation của từng fold"]
    C --> T["Test chung · 230 bài"]
    D --> E["Optuna · tune TF-IDF + SVD cùng KMeans"]
    E --> F["Bộ biến đổi TF-IDF + SVD của từng fold"]
    E --> K["3 mô hình KMeans baseline"]

    subgraph EMB["Biểu diễn văn bản của từng fold"]
        direction LR
        G["TF-IDF + SVD"]
        H["PhoW2V"]
        I["Bi-encoder"]
    end
    F --> G
    F -->|Trọng số IDF| H
    P["Mô hình tải sẵn"] --> H
    P --> I
    D --> EMB
    EMB -->|Vector train và validation| J["Optuna · GMM và Agglomerative"]
    J --> M["18 mô hình · 2 thuật toán × 3 nhánh × 3 fold"]
    EMB -->|Bộ biến đổi đã cố định| V["Vector test theo nhánh và fold"]
    T --> V
    V --> N["Dự đoán trên test và trích từ khóa c-TF-IDF"]
    M --> N
    K -->|Chỉ dùng vector TF-IDF + SVD| N
    N --> O["Tính 5 điểm cho từng fold và lấy trung bình"]
    O --> R["6 tổ hợp so sánh và 1 baseline"]
```

### 1. Dữ liệu và tiền xử lý

Dữ liệu gốc [combined.csv](data/combined.csv) gồm nội dung, URL, thời gian đăng và thu thập, cùng các chỉ số tương tác. Pipeline dùng nội dung để phân cụm và thời gian đăng để chia dữ liệu. Trong [src/data/](src/data/), ba bước chạy theo thứ tự sau.

1. `preprocess.py` loại bài trùng, bỏ nhiễu khi thu thập, chuẩn hóa tiếng Việt và lọc theo ngôn ngữ, độ dài. Kết quả còn 1.679 bài.
2. `segment.py` dùng pyvi để tách từ và ghi vào cột `seg_text`. Ví dụ, “bóng đá” trở thành `bóng_đá`.
3. `split.py` tạo ba fold theo thời gian. Mỗi fold có tập train riêng và tập validation nằm ngay sau đó. Cả ba dùng chung các bài test ở giai đoạn cuối. Có 61 bài nằm ngoài các khoảng ngày đã chọn.

### 2. Baseline và ba cách biểu diễn văn bản

[baseline.py](src/pipeline/hyperparam_tuning/baseline.py) dùng Optuna để tìm đồng thời cấu hình TF-IDF, giảm chiều SVD và KMeans. Mỗi fold lưu riêng bộ biến đổi văn bản và mô hình KMeans tốt nhất. Hai thành phần này phục vụ các bước khác nhau trong thí nghiệm.

| Nhánh trong [src/pipeline/embeddings/](src/pipeline/embeddings/) | Cách tạo vector cho một bài viết |
|---|---|
| `tfidf_svd` | Dùng bộ biến đổi đã học ở bước baseline để biểu diễn tần suất từ có trọng số rồi giảm chiều. |
| `phow2v` | Lấy trung bình vector từ tiếng Việt, dùng IDF của baseline cùng fold làm trọng số và loại thành phần chính đầu tiên. |
| `bi_encoder` | Dùng mô hình `bkai-foundation-models/vietnamese-bi-encoder` đã huấn luyện sẵn để mã hóa cả bài. |

Các nhánh chuẩn hóa vector theo chuẩn L2. Những bước cần học từ dữ liệu của dự án chỉ dùng train của fold tương ứng. [data_loader.py](src/data/data_loader.py) đọc vector cùng bản sao CSV và kiểm tra thứ tự bài viết qua URL.

### 3. Phân cụm và lựa chọn cấu hình

Các thuật toán nằm trong [src/models/](src/models/). **KMeans** gán bài vào tâm cụm gần nhất và làm mốc so sánh. **GMM** mô hình hóa dữ liệu bằng hỗn hợp Gaussian rồi chọn thành phần có xác suất hậu nghiệm cao nhất. **Agglomerative** gộp dần các cụm trên train và gán bài mới theo độ tương đồng cosine với tâm cụm.

[other_tuning.py](src/pipeline/hyperparam_tuning/other_tuning.py) chạy một study Optuna cho mỗi tổ hợp thuật toán, nhánh embedding và fold. Mỗi trial học trên train rồi được chấm bằng [điểm tổng hợp S₀](src/pipeline/hyperparam_tuning/objective.py) trên validation. Pipeline giữ mô hình tốt nhất của **từng tổ hợp** để có thể so sánh cả ba cách biểu diễn cho cùng một thuật toán.

Trên cả validation và test, mỗi fold có hai điểm trung bình cộng $C=(S_1+S_2+S_3)/3$ và $T=(S_4+S_5)/2$. Với trọng số bằng nhau, điểm tổng hợp là **trung bình nhân** $S_0=\sqrt{CT}$. Điểm S₀ của một tổ hợp là trung bình cộng của ba giá trị S₀ theo fold trong `results/test/by_fold.csv`.

Để dùng lại trung bình cộng giữa hai nhóm, đặt `between_group_aggregation = "arithmetic"` trong phần `[objective]` của [CONFIG.toml](config/CONFIG.toml). Khi đổi cách tính, chạy lại từ bước 4 vì Optuna có thể chọn cấu hình và phép chiếu SVD khác.

### 4. Đánh giá trên tập test

[run_test.py](src/pipeline/run_test.py) nạp mô hình đã lưu và dự đoán trên vector test của đúng nhánh và fold. Bước này không huấn luyện lại mô hình. [evaluation.py](src/evaluation.py) gom văn bản theo nhãn cụm, dùng c-TF-IDF để chọn từ khóa đặc trưng và tính hai nhóm điểm.

- **Chất lượng phân cụm** gồm S₁ (Silhouette cosine), S₂ (Davies–Bouldin) và S₃ (Calinski–Harabasz).
- **Chất lượng chủ đề** gồm S₄ (độ đa dạng từ khóa) và S₅ (độ nhất quán từ khóa theo NPMI).

Cả năm điểm đã chuẩn hóa đều có cùng hướng, giá trị cao hơn là tốt hơn. Mỗi cột kết quả là trung bình của điểm đó trên ba fold. Có thể so sánh các hàng cùng thuật toán để xem ảnh hưởng của embedding, hoặc các hàng cùng embedding để xem ảnh hưởng của thuật toán.

## Tái lập thí nghiệm

Cần Bash, [uv](https://docs.astral.sh/uv/), kết nối Internet và dữ liệu gốc `data/combined.csv`. Dự án dùng Python 3.12. Chạy lần lượt từ thư mục gốc của repo, giữ cấu hình mặc định trong [config/CONFIG.toml](config/CONFIG.toml).

```bash
# 1. Cài các phiên bản thư viện trong config/uv.lock
uv sync --locked --directory config

# 2. Tải PhoW2V và vietnamese-bi-encoder vào saved_model/ (khoảng 1,3 GB)
./script/download_models.sh

# 3. Làm sạch, tách từ bằng pyvi và chia 3 fold
./script/pipeline.sh

# 4. Tune TF-IDF + SVD và KMeans trên từng fold
./script/train.sh

# 5. Tạo vector TF-IDF + SVD, PhoW2V và bi-encoder
./script/embed.sh

# 6. Tune GMM và Agglomerative trên 3 nhánh × 3 fold
uv run --project config python -m src.pipeline.hyperparam_tuning.other_tuning

# 7. Đánh giá 18 mô hình đã lưu và 3 baseline trên tập test
uv run --project config python -m src.pipeline.run_test
```

Bước 5 dùng lại TF-IDF của bước 4 cho cả nhánh TF-IDF + SVD và trọng số PhoW2V. Nếu tune lại baseline, chạy lại từ bước 5. Khi đã có đủ mô hình và vector tương ứng, có thể chạy riêng bước 7.

## Kiểm tra đầu ra

- Sau bước 3, `data/fold{1,2,3}/` có lần lượt 350/120, 416/68 và 390/44 bài train/validation. Mỗi fold có cùng 230 bài test.
- Sau bước 5, `data/embeddings/<nhánh>/fold{i}/` có các cặp `.npy` và `.csv` cho train, val và test.
- Sau bước 6, `saved_model/` chứa các mô hình theo fold. `results/tuning/summary.csv` có 18 dòng cấu hình tốt nhất của GMM và Agglomerative.

| File sau bước 7 | Nội dung |
|---|---|
| `results/test/by_fold.csv` | 21 dòng điểm test theo mô hình, nhánh và fold |
| `results/test/summary.csv` | 6 dòng cho 2 mô hình × 3 nhánh, mỗi dòng gồm tên mô hình, tên nhánh và 5 điểm trung bình qua 3 fold |
| `results/test/baseline.csv` | 1 dòng KMeans + TF-IDF/SVD cùng định dạng để đối chiếu |

PhoW2V chỉ dùng cho nghiên cứu và giáo dục. Không phân phối lại trọng số. Xem [nguồn PhoW2V](https://github.com/datquocnguyen/PhoW2V).
