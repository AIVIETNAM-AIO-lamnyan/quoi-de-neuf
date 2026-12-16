# Quoi de Neuf? — Phân cụm bài viết tiếng Việt trên Threads

**Quoi de Neuf?** tìm các nhóm bài viết có nội dung gần nhau trên Threads và trích xuất từ khóa để mô tả từng nhóm. Dự án so sánh cách biểu diễn văn bản và thuật toán phân cụm trên hai khía cạnh, gồm mức độ tách biệt giữa các cụm và chất lượng từ khóa đại diện.

## Chạy nhanh

Cần Bash, [uv](https://docs.astral.sh/uv/) và [data/combined.csv](data/combined.csv). Dự án dùng Python 3.12. Lần chạy đầu cần Internet để cài thư viện và tải PhoW2V cùng Vietnamese Bi-encoder nếu chưa có. Chọn **một** trong hai lệnh từ thư mục gốc.

```bash
./script/pipeline.sh                          # Cắt dọc (mặc định)
./script/pipeline.sh --strategy horizontal    # Cắt ngang
```

[Chạy toàn bộ pipeline](script/pipeline.sh) sẽ chuẩn bị môi trường, tải mô hình còn thiếu, xử lý dữ liệu, tuning, lưu mô hình, tạo vector, đánh giá test và vẽ biểu đồ. Kết quả mới dùng lại các đường dẫn hiện tại. Để giữ kết quả cũ, chạy `./script/archive.sh` **trước khi** bắt đầu lượt mới.

| Script | Phạm vi |
|---|---|
| [data.sh](script/data.sh) | Làm sạch, tách từ và chia dữ liệu. Nhận cùng tham số `--strategy` như pipeline. |
| [train.sh](script/train.sh) | Tuning và lưu baseline TF-IDF + SVD + KMeans theo fold. |
| [embed.sh](script/embed.sh) | Tạo vector cho train, val và test của từng fold. |
| [pipeline.sh](script/pipeline.sh) | Chạy đủ 8 bước, từ dữ liệu thô đến 6 biểu đồ điểm và 7 biểu đồ cụm. |
| [archive.sh](script/archive.sh) | Sao lưu các CSV và hình hiện tại trong `results/`, giữ nguyên bản gốc. |

### Sao lưu kết quả

```bash
./script/archive.sh
```

Mỗi lần chạy tạo một thư mục `results/archive/YYYY-MM-DD_HH-MM-SS/` theo giờ Việt Nam, ví dụ `results/archive/2026-12-16_18-30-05/`. Các đường dẫn tương đối như `test/by_fold.csv`, `tuning/summary.csv` và `figures/2d/` được giữ nguyên. Nếu cùng giây, script thêm hậu tố `_01`, `_02`, … để tránh ghi đè. Bản sao chỉ gồm các file CSV và nội dung của `results/figures/`, bỏ qua `results/archive/`. Mô hình và vector nằm ngoài thư mục kết quả.

## Tổng quan pipeline

```mermaid
flowchart TD
    A["data/combined.csv · 3.093 bài"] --> B["Làm sạch tiếng Việt và tách từ bằng pyvi"]
    B --> C["3 fold theo thời gian · cắt dọc hoặc cắt ngang trong từng fold"]
    C --> D["Train và validation của từng fold"]
    C --> T["Test riêng của từng fold"]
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
    N --> O["Tính S₀–S₅ từng fold rồi lấy trung bình"]
    O --> R["6 tổ hợp so sánh và 1 baseline"]
    O --> Q["Chọn fold có S₀ test cao nhất cho mỗi tổ hợp"]
    Q --> U["7 biểu đồ 2D · xếp hạng từ khóa bằng Bi-encoder và MMR"]
```

### 1. Dữ liệu và tiền xử lý

Dữ liệu gốc [combined.csv](data/combined.csv) gồm nội dung, URL, thời gian đăng và thu thập, cùng các chỉ số tương tác. Pipeline dùng nội dung để phân cụm và thời gian đăng để chia dữ liệu. Trong [src/data/](src/data/), ba bước chạy theo thứ tự sau.

1. `preprocess.py` loại bài trùng, bỏ nhiễu khi thu thập, chuẩn hóa tiếng Việt và lọc theo ngôn ngữ, độ dài. Kết quả còn 1.679 bài.
2. `segment.py` dùng pyvi để tách từ và ghi vào cột `seg_text`. Ví dụ, “bóng đá” trở thành `bóng_đá`.
3. [split.py](src/data/split.py) chọn ba fold liên tiếp theo ngày đăng (giờ Việt Nam). Script giữ nhiều bài nhất với chênh lệch tối đa 5 ngày và 100 bài giữa các fold. Ba fold gồm 525, 527 và 621 bài, tổng cộng 1.673 bài. Có 6 bài ngoài khung.

#### Hai chiến lược chia trong mỗi fold

Cả hai dùng cùng ba khung và hướng tới **70% train, 15% validation, 15% test** theo số bài. Mỗi bài thuộc đúng một tập trong một fold.

| Chiến lược | Cách chia | Câu hỏi đánh giá |
|---|---|---|
| Cắt dọc · `vertical` (mặc định) | Giữ nguyên từng ngày. Duyệt hai mốc cắt để tổng bình phương sai lệch tỷ lệ nhỏ nhất, theo thứ tự train → val → test. | Mô hình gán bài ở giai đoạn sau vào cụm đã học tốt đến đâu? |
| Cắt ngang · `horizontal` | Xáo trộn trong từng ngày với seed 42. Ngày có ít nhất ba bài góp vào cả ba tập. Bù sai số làm tròn qua các ngày trong cùng fold. | Mô hình gán các bài khác trong cùng giai đoạn tốt đến đâu? |

Với cắt ngang, bài cùng sự kiện có thể xuất hiện ở cả train và test. Khi so sánh hai chiến lược, cần lưu ý rằng các bài test đã thay đổi. Xem [số liệu từng fold và quy tắc cho ngày ít bài](src/data/_data.md) cùng [biểu đồ EDA](src/eda.ipynb).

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

#### Hàm mục tiêu

[objective.py](src/pipeline/hyperparam_tuning/objective.py) chuẩn hóa năm chỉ số về $[0,1]$ bằng công thức cố định. Điểm cao hơn là tốt hơn.

| Nhóm | Chỉ số gốc | Điểm chuẩn hóa |
|---|---|---|
| Phân cụm | Silhouette cosine | $S_1=(Sil+1)/2$ |
| Phân cụm | Davies–Bouldin | $S_2=1/(1+DB)$ |
| Phân cụm | Calinski–Harabasz | $S_3=CH/(CH+5)$ |
| Chủ đề | Độ đa dạng từ khóa | $S_4=TD$ |
| Chủ đề | Độ nhất quán từ khóa theo NPMI | $S_5=(NPMI+1)/2$ |

Trong mỗi fold, tính trung bình cộng **trong từng nhóm**, sau đó dùng trung bình nhân có trọng số **giữa hai nhóm**.

$$
C = (S_1+S_2+S_3)/3,\qquad T = (S_4+S_5)/2,\qquad S_0=C^{0.5}T^{0.5}=\sqrt{CT}
$$

Với trọng số bằng nhau, nếu $C=0{,}9$ và $T=0{,}1$ thì $S_0=0{,}3$, thấp hơn điểm trung bình cộng cũ là $0{,}5$. Với cùng trung bình cộng, hai nhóm càng cân bằng thì điểm tổng hợp càng cao. Khi tuning, trial dự đoán dưới 3 cụm trên validation nhận $S_0=0$.

Trong `[objective]` của [CONFIG.toml](config/CONFIG.toml), `cluster_weight` và `topic_weight` có tổng bằng 1. Đặt `between_group_aggregation = "arithmetic"` để dùng lại trung bình cộng có trọng số. Khi đổi hàm mục tiêu, chạy lại từ bước 4 vì Optuna có thể chọn cấu hình khác.

### 4. Đánh giá và chọn từ đại diện cho cụm

[run_test.py](src/pipeline/run_test.py) nạp mô hình đã học trên train của trial tốt nhất và gọi `predict` trên vector test đúng nhánh và fold. Điểm test $S_0$ của một tổ hợp là trung bình cộng ba giá trị $S_0$ theo fold trong `results/test/by_fold.csv`. Mỗi fold có trọng số như nhau.

**Từ khóa để chấm điểm.** [evaluation.py](src/evaluation.py) gom các bài theo nhãn dự đoán, tính c-TF-IDF và lấy tối đa 10 từ khóa mỗi cụm để tính $S_4$ và $S_5$ trên validation và test. Theo `[topic_extraction]`, ứng viên là unigram và bigram đã lọc stopword, xuất hiện trong ít nhất 3 bài và tối đa 85% số bài của tập đang chấm.

**Chọn fold để vẽ.** [visual_cluster_2d.py](src/analyze/visual_cluster_2d.py) đọc `results/test/by_fold.csv` và chọn fold có $S_0$ test cao nhất cho từng cặp mô hình và embedding. Nếu bằng điểm, ưu tiên fold có số thứ tự nhỏ hơn. Mỗi ảnh ghi rõ fold và điểm của fold đó. Sáu biểu đồ điểm và các bảng tổng hợp vẫn dùng đủ ba fold.

**Từ khóa trên biểu đồ.** Script dùng thêm Bi-encoder và Maximal Marginal Relevance (MMR) để giảm lặp ý trong chú thích. Các tham số trong `[visualization.topic_extraction]` chỉ ảnh hưởng đến cách hiển thị.

1. Lấy tối đa 30 ứng viên c-TF-IDF mỗi cụm. Dùng Bi-encoder để mã hóa từ khóa và tính cosine với vector trung bình của các bài trong cụm, kể cả khi mô hình phân cụm dùng nhánh khác.
2. Chuẩn hóa min–max riêng từng loại điểm trong cụm, rồi tính độ liên quan $R$ từ 50% điểm c-TF-IDF và 50% điểm cosine.
3. Chọn ứng viên có $R$ cao nhất. Với mỗi vị trí tiếp theo, chọn từ tối đa hóa $0{,}7R-0{,}3\max_{v\in K}\cos(w,v)$, trong đó $K$ là các từ đã chọn. Dừng sau 5 từ hoặc khi hết ứng viên.

t-SNE chỉ xác định vị trí điểm trên ảnh. Màu cụm đến từ dự đoán trên vector gốc. Các bài trùng vector được biểu diễn bằng một điểm lớn hơn.

## Chọn chiến lược chia

Chọn bằng `--strategy` khi chạy bước chia. Mặc định là `vertical`. Cả hai chiến lược **ghi đè cùng 9 CSV** trong `data/fold1/`, `data/fold2/` và `data/fold3/`. Tỷ lệ và seed lấy từ `split.ratios` và `project.random_state` trong [CONFIG.toml](config/CONFIG.toml).

Khi đã có `data/preprocessed.csv` với cột `seg_text`, dùng một trong các lệnh sau.

```bash
# Xem trước số lượng, giữ nguyên 9 CSV
uv run --project config python -m src.data.split --strategy horizontal --analyze-folds

# Chia ngang
uv run --project config python -m src.data.split --strategy horizontal

# Chia dọc
uv run --project config python -m src.data.split --strategy vertical
```

Nếu chỉ muốn xử lý lại dữ liệu từ `combined.csv`, dùng `./script/data.sh --strategy horizontal` hoặc `./script/data.sh --strategy vertical`. Sau khi đổi cách chia, cần chạy các bước 4–8 để mô hình, vector và kết quả khớp với CSV mới.

## Tái lập từng bước

Các lệnh dưới đây tương ứng với một lần chạy `./script/pipeline.sh --strategy vertical`. Đổi tham số ở bước 3 để dùng cắt ngang.

```bash
# 1. Cài các phiên bản thư viện trong config/uv.lock
uv sync --locked --inexact --directory config

# 2. Tải PhoW2V và vietnamese-bi-encoder vào saved_model/ (khoảng 1,3 GB)
./script/download_models.sh

# 3. Làm sạch, tách từ bằng pyvi và chia 3 fold
./script/data.sh --strategy vertical

# 4. Tune TF-IDF + SVD và KMeans trên từng fold
./script/train.sh

# 5. Tạo vector TF-IDF + SVD, PhoW2V và bi-encoder
./script/embed.sh

# 6. Tune GMM và Agglomerative trên 3 nhánh × 3 fold
uv run --project config python -m src.pipeline.hyperparam_tuning.other_tuning

# 7. Đánh giá 18 mô hình đã lưu và 3 baseline trên tập test
uv run --project config python -m src.pipeline.run_test

# 8. Vẽ điểm test của cả 3 fold và cụm của fold có S₀ test cao nhất mỗi tổ hợp
uv run --project config python -m src.analyze.plot_score
uv run --project config python -m src.analyze.visual_cluster_2d
```

Bước 5 dùng lại TF-IDF của bước 4 cho cả nhánh TF-IDF + SVD và trọng số PhoW2V. Nếu tune lại baseline, chạy lại từ bước 5. Khi đã có đủ mô hình và vector tương ứng, có thể chạy riêng bước 7.

## Kiểm tra đầu ra

- Sau bước 3, mỗi thư mục `data/fold{1,2,3}/` có `train.csv`, `val.csv` và `test.csv` riêng. Số bài của từng tập được ghi trong [thống kê dữ liệu](src/data/_data.md).
- Sau bước 5, `data/embeddings/<nhánh>/fold{i}/` có các cặp `.npy` và `.csv` cho train, val và test.
- Sau bước 6, `saved_model/` chứa các mô hình theo fold. `results/tuning/summary.csv` có 18 dòng cấu hình tốt nhất của GMM và Agglomerative.

| File sau bước 7 | Nội dung |
|---|---|
| `results/test/by_fold.csv` | 21 dòng điểm test theo mô hình, nhánh và fold |
| `results/test/summary.csv` | 6 dòng cho 2 mô hình × 3 nhánh, mỗi dòng gồm tên mô hình, tên nhánh và 5 điểm trung bình qua 3 fold |
| `results/test/baseline.csv` | 1 dòng KMeans + TF-IDF/SVD cùng định dạng để đối chiếu |

Bước 8 tạo 6 biểu đồ điểm $S_0$–$S_5$ trong `results/figures/` và 7 biểu đồ cụm trong `results/figures/2d/`. Sau khi vẽ xong, script xóa ảnh cũ của các fold còn lại trong thư mục này.

PhoW2V chỉ dùng cho nghiên cứu và giáo dục. Không phân phối lại trọng số. Xem [nguồn PhoW2V](https://github.com/datquocnguyen/PhoW2V).
