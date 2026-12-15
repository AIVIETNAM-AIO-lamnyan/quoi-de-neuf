# Quoi de Neuf? — Khám phá & Theo dõi Chủ đề Thảo luận trên Threads

> **Mục tiêu:** Phân cụm bài viết tiếng Việt trên mạng xã hội Threads để nhận diện các chủ đề đang được quan tâm, trích xuất từ khóa đại diện cho từng cụm (`c-TF-IDF`) và đánh giá khả năng mở rộng theo dòng thời gian với Dynamic Topic Modeling (DTM).

> Người làm model: xem [config/README.md](config/README.md) để biết cách tính điểm S0 và dùng config chung.

### Cài đặt nhanh (`uv`)

```bash
uv sync --directory config
./script/download_models.sh   # Tải PhoW2V và vietnamese-bi-encoder vào saved_model/ (khoảng 1,3 GB), bỏ qua model đã có
```

### Chạy nhanh

```bash
./script/pipeline.sh   # Gộp file CSV theo ngày, tiền xử lý, tách từ (pyvi) và chia theo thời gian -> data/preprocessed.csv, data/fold{1,2,3}/{train,val,test}.csv
./script/train.sh      # Chạy baseline (tự chạy pipeline.sh nếu chưa có data/preprocessed.csv)
./script/embed.sh      # Tạo embedding cho cả 3 nhánh -> data/embeddings/<nhánh>/ (tự chạy pipeline.sh nếu chưa có data/fold1/train.csv)
uv run --project config python -m src.analyze.plot_baseline   # Vẽ biểu đồ từ kết quả baseline
```

### Tạo embedding (3 nhánh)

Cả 3 nhánh đọc cột `seg_text` và ghi `data/embeddings/<nhánh>/fold{1,2,3}/{train,val,test}.{npy,csv}` + `info.json`. Mô tả phương pháp của từng nhánh: xem [mục 2.2](#22-biểu-diễn-văn-bản-3-nhánh-embedding).

```bash
./script/embed.sh                                    # Cả 3 nhánh, mọi fold
./script/embed.sh phow2v bi_encoder                  # Chỉ các nhánh được nêu
./script/embed.sh -- --folds 1 3                     # Tùy chọn sau "--" được truyền cho mọi nhánh được chọn
./script/embed.sh tfidf_svd -- --min-df 2 --n-components 100
```

Hoặc chạy trực tiếp từng nhánh:

```bash
uv run --project config python -m src.pipeline.embeddings.tfidf_svd     # TF-IDF + TruncatedSVD
uv run --project config python -m src.pipeline.embeddings.phow2v        # PhoW2V (word-level, 100d), trung bình có trọng số
uv run --project config python -m src.pipeline.embeddings.bi_encoder    # bkai-foundation-models/vietnamese-bi-encoder (768d)
```

- Siêu tham số của `tfidf_svd` và `phow2v` có mặc định trong `config/CONFIG.toml` và có thể đặt bằng cờ dòng lệnh (xem `--help`), ví dụ:
  - `... tfidf_svd --min-df 2 --ngram-max 1 --n-components 100 --folds 1 3`
  - `... phow2v --weighting mean --max-df 0.5`
- Nhánh `phow2v` với `weighting = "tfidf"` dùng TF-IDF đã fit của nhánh `tfidf_svd`, nên phải chạy `tfidf_svd` trước (`script/embed.sh` chạy theo đúng thứ tự này).
- `bi_encoder` không có siêu tham số: đầu ra luôn chuẩn hóa $L_2$, đầu vào tối đa 256 token. Cờ `--batch-size` và `--device` không làm thay đổi vector đầu ra.
- Mỗi lần chạy, các nhánh tính lại embedding và ghi đè file `.npy` của các split được chọn.
- Hai mô hình huấn luyện sẵn được tải bằng `./script/download_models.sh`, vào đường dẫn trong `features.phow2v.archive` và `features.bi_encoder.model_dir`:
  - PhoW2V: `word2vec_vi_words_100dims.zip` từ mirror Google Drive liệt kê tại [PhoW2V](https://github.com/datquocnguyen/PhoW2V), lưu vào `saved_model/phow2v/`. Lần chạy đầu của nhánh `phow2v` chuyển file này sang `vectors.npy` + `vocab.txt`. Giấy phép của PhoW2V chỉ cho phép dùng cho nghiên cứu/giáo dục và không cho phép phân phối lại.
  - Bi-encoder: lưu vào `saved_model/vietnamese-bi-encoder/`.

### Chạy từng bước xử lý dữ liệu

`script/pipeline.sh` chạy lần lượt 4 script dưới đây. Có thể chạy riêng từng script từ thư mục gốc của repo, **theo đúng thứ tự**:

```bash
uv run --project config src/data/concat.py       # 1. Gộp file CSV theo ngày
uv run --project config src/data/preprocess.py   # 2. Làm sạch, chuẩn hóa dấu thanh (hòa -> hoà), giữ bài tiếng Việt
uv run --project config src/data/segment.py      # 3. Tách từ bằng pyvi (cột seg_text)
uv run --project config src/data/split.py        # 4. Chia theo thời gian thành 3 fold và tập test
```

| Script | Đầu vào | Đầu ra | Tùy chọn |
| :--- | :--- | :--- | :--- |
| `concat.py` | `data/<ngày>-<tháng>.csv` | `data/combined.csv` | `--input-dir`, `--pattern`, `--output` |
| `preprocess.py` | `data/combined.csv`, `src/data/teencode.txt` | `data/preprocessed.csv` (thêm cột `clean_text`, `lang`) | `--input`, `--output`, `--teencode` |
| `segment.py` | `data/preprocessed.csv` | `data/preprocessed.csv` (thêm cột `seg_text`, ví dụ `bóng_đá`) | `--input`, `--output` |
| `split.py` | `data/preprocessed.csv` | `data/fold{1,2,3}/{train,val,test}.csv` | `--input`, `--output-dir` |

- Mọi đường dẫn và tham số (số từ tối thiểu, ngôn ngữ giữ lại, mốc ngày của từng fold, ...) nằm trong [`config/CONFIG.toml`](config/CONFIG.toml), ở các mục `[paths]`, `[data]`, `[preprocessing]` và `[split]`.
- Tùy chọn dòng lệnh chỉ ghi đè config cho lần chạy đó, ví dụ: `uv run --project config src/data/preprocess.py --output data/preprocessed_new.csv`. Đường dẫn tương đối được tính từ thư mục gốc của repo.
- Cả 4 script đều có `--config` để dùng file config khác, và `--help` để xem tất cả tùy chọn.
---

## 1. Mục tiêu dự án

Trong bối cảnh nội dung trên mạng xã hội Threads ngắn, đa dạng chủ đề và chứa nhiều nhiễu ngôn ngữ, dự án tập trung xây dựng pipeline học máy cổ điển để tự động trả lời câu hỏi: ***"Trong khoảng thời gian thu thập dữ liệu, cộng đồng đang bàn tán về những chủ đề gì?"***

Trọng tâm của dự án là thiết kế một quy trình thực nghiệm chặt chẽ — từ tiền xử lý dữ liệu thô, thử nghiệm và so sánh các họ thuật toán phân cụm, trích xuất từ khóa đại diện, đến đánh giá định lượng lẫn định tính.

**Các câu hỏi nghiên cứu & kỹ thuật chính:**

1. **Biểu diễn & làm sạch văn bản:** Chiến lược tiền xử lý và vector hóa nào (ví dụ: `TF-IDF` kết hợp giảm chiều `TruncatedSVD`) xử lý hiệu quả đặc thù văn bản ngắn và nhiễu crawl trên Threads?
2. **Hiệu năng phân cụm & chất lượng chủ đề:** Giữa các họ mô hình phân cụm và không gian siêu tham số khác nhau, cấu hình nào tạo ra các cụm tách biệt nhất đồng thời cho tập từ khóa `c-TF-IDF` có tính nhất quán và độ đa dạng cao?
3. **Biến động theo thời gian *(Mở rộng)*:** Khi áp dụng góc nhìn Dynamic Topic Modeling (DTM) theo từng tuần, nội dung thảo luận bên trong cùng một chủ đề dịch chuyển như thế nào?

Dự án đánh giá kết quả trên hai nhóm bằng chứng song song:

- **Chất lượng phân cụm (Clustering Quality):** Bộ độ đo không giám sát (Silhouette Score theo khoảng cách Cosine, Davies-Bouldin Index, Calinski-Harabasz Index, Inertia) kết hợp thẩm định mẫu có giám sát trên 10% bài viết mỗi cụm.
- **Chất lượng từ khóa đại diện (Topic Quality):** Topic Coherence ($C_v$ / NPMI) và Topic Diversity (TD) trên Top-$K$ từ khóa của từng cụm.

---

## 2. Phạm vi và giao thức thực nghiệm

### 2.1. Dữ liệu đầu vào và quy tắc tiền xử lý

**Nguồn dữ liệu:** Dữ liệu dạng bảng được crawl từ Threads qua nhiều ngày, lưu theo từng ngày tại `data/<ngày>-<tháng>.csv` (ví dụ `data/3-11.csv`). [`script/pipeline.sh`](script/pipeline.sh) gộp chúng thành `data/combined.csv` (hiện có **3.093 bài viết**) và tiền xử lý thành `data/preprocessed.csv` (hiện có **1.679 bài viết tiếng Việt**, chỉ giữ ngôn ngữ trong `preprocessing.languages = ["vi"]`, với mốc `posted_at` từ `2026-05-25` đến `2026-12-12`).

| Cột | Kiểu / Định dạng | Mô tả |
| :--- | :--- | :--- |
| `url` | String | Đường dẫn định danh tới bài đăng Threads |
| `text` | String | Nội dung văn bản của bài viết |
| `posted_at` | ISO-8601 Timestamp | Thời điểm bài viết được đăng (dùng cho phân tích theo thời gian / DTM) |
| `collected_at` | ISO-8601 Timestamp | Thời điểm crawler thu thập dữ liệu |
| `likes` | Numeric (có thể khuyết) | Số lượt thích ghi nhận tại thời điểm crawl |
| `shares` | Numeric (có thể khuyết) | Số lượt chia sẻ ghi nhận tại thời điểm crawl |
| `comments` | Numeric (có thể khuyết) | Số lượt bình luận ghi nhận tại thời điểm crawl |

**Pipeline xử lý dữ liệu** ([`script/pipeline.sh`](script/pipeline.sh)): `concat.py` → `preprocess.py` → `segment.py` → `split.py`.

**Tiền xử lý (`preprocess.py`)**, đầu ra là cột `clean_text` và `lang`:

1. Loại bài rỗng và bài trùng lặp hoàn toàn.
2. Bỏ HTML, chữ `Translate` và chỉ số ảnh dạng `1 / 2` do giao diện Threads sinh ra khi crawl.
3. Chuẩn hóa Unicode (NFKC), bỏ ký tự ẩn.
4. Bỏ URL, email, số điện thoại, `@mention`; giữ lại chữ trong hashtag.
5. Bỏ emoji và emoticon (`:))`, `<3`, `^^`, `T_T`, ...).
6. Bỏ tiếng cười (`kkk`, `haha`, `hihi`) và rút gọn ký tự lặp (`họcccc` → `học`).
7. Chỉ với tiếng Việt: đổi đơn vị tiền (`50k` → `50 nghìn`, `2tr` → `2 triệu`), teencode (`ko` → `không`), và chuẩn hóa vị trí dấu thanh về kiểu cũ (`hòa` → `hoà`, `thủy` → `thuỷ`) theo [quy tắc của VinAI](https://github.com/VinAIResearch/BARTpho/blob/main/VietnameseToneNormalization.md).
8. Chuẩn hóa dấu câu và khoảng trắng.
9. Xác định ngôn ngữ (tiếng Việt nếu ≥ 20% số từ chứa chữ cái riêng của tiếng Việt, còn lại dùng bộ phát hiện `lingua`) và chỉ giữ ngôn ngữ trong `preprocessing.languages`.
10. Loại bài có ít hơn 15 từ (`preprocessing.min_words`).

**Tách từ (`segment.py`)**, đầu ra là cột `seg_text`: tách từ tiếng Việt bằng [pyvi](https://github.com/trungtv/pyvi). Các âm tiết của một từ được nối bằng `_` (`bóng đá` → `bóng_đá`), dấu câu được tách riêng, giữ nguyên chữ hoa/thường. Cả 3 nhánh embedding dùng cột này.

**Chia dữ liệu theo thời gian (`split.py`)**: 3 fold, mỗi fold gồm tập train và tập validation (2 ngày cuối của fold), cùng một tập test. Kết quả ghi vào `data/fold{1,2,3}/train.csv`, `val.csv`, `test.csv`; tập test giống nhau và được chép vào cả 3 thư mục fold. Ngày tính theo giờ `Asia/Ho_Chi_Minh`; mốc ngày nằm trong mục `[split]` của `config/CONFIG.toml`. Bài nằm ngoài mọi khoảng ngày (hiện là 61 bài) không được dùng.

| Tập | Train | Validation |
| :--- | :--- | :--- |
| fold 1 | 26/10 – 04/11: 350 bài | 05/11 – 06/11: 120 bài |
| fold 2 | 18/11 – 27/11: 416 bài | 28/11 – 29/11: 68 bài |
| fold 3 | 30/11 – 06/12: 390 bài | 07/12 – 08/12: 44 bài |
| test | 09/12 – 13/12: 230 bài | |

### 2.2. Biểu diễn văn bản (3 nhánh embedding)

Mỗi bài viết được biểu diễn bằng 3 cách độc lập, mỗi cách là một file trong `src/pipeline/embeddings/`. Với mỗi fold, nhánh nào có bước fit thì chỉ fit trên tập train của fold đó, rồi biến đổi tập train, tập validation và tập test. Mọi vector đầu ra đều được chuẩn hóa $L_2$ (luôn áp dụng, không phải siêu tham số).

| Nhánh | Phương pháp | Số chiều | Học từ tập train | Siêu tham số |
| :--- | :--- | :--- | :--- | :--- |
| `tfidf_svd` | `TF-IDF` (unigram + bigram) → `TruncatedSVD` (LSA) → chuẩn hóa $L_2$, dạng `Pipeline` của scikit-learn | 50 (mặc định) | Từ vựng, IDF, các thành phần SVD; `Pipeline` đã fit của mỗi fold được lưu (đóng băng) tại `saved_model/tfidf_svd/fold{1,2,3}/pipeline.joblib` | `ngram_max`, `min_df`, `max_df`, `max_features`, `sublinear_tf`, `n_components`, `n_iter` |
| `phow2v` | Vector từ [PhoW2V](https://github.com/datquocnguyen/PhoW2V) (word2vec mức từ, 100 chiều, huấn luyện trên 20 GB văn bản tiếng Việt), lấy trung bình có trọng số theo các từ trong bài; luôn loại bỏ thành phần chính thứ nhất; chuẩn hóa $L_2$ | 100 | Tần suất văn bản; thành phần chính thứ nhất. IDF lấy từ TF-IDF đã đóng băng của nhánh `tfidf_svd` cùng fold | `weighting` (`tfidf` / `mean`), `max_df` |
| `bi_encoder` | [`bkai-foundation-models/vietnamese-bi-encoder`](https://huggingface.co/bkai-foundation-models/vietnamese-bi-encoder) (sentence-transformer dựa trên PhoBERT-base-v2), mean pooling, chuẩn hóa $L_2$, tối đa 256 token | 768 | Không (mô hình huấn luyện sẵn) | Không có |

Chi tiết:

- **Từ dừng:** `tfidf_svd` và `phow2v` dùng chung danh sách `src/pipeline/stopwords_vi.txt` cộng từ dừng tiếng Anh của scikit-learn (`features.english_stopwords`). Cụm nhiều từ được loại cả khi pyvi đã nối (`mọi_người`) lẫn khi chưa nối (`mọi người`). `bi_encoder` giữ nguyên từ dừng và dấu câu.
- **Token:** chuỗi chữ cái dài từ 2 ký tự hoặc từ ghép của pyvi (`bóng_đá`, `Hà_Nội`); số và token chứa chữ số bị bỏ qua.
- **PhoW2V:**
  - `tfidf`: mỗi lần xuất hiện của từ có trọng số IDF lấy từ TF-IDF đã fit của nhánh `tfidf_svd` (cùng fold, chỉ dùng từ đơn). Từ nằm ngoài từ vựng của TF-IDF đó (hiếm trong tập train hoặc chưa gặp) nhận IDF lớn nhất.
  - `mean`: mọi từ có trọng số 1.
  - Ở cả 2 cách, từ xuất hiện trong nhiều hơn `max_df` bài của tập train có trọng số 0.
  - Luôn áp dụng (không phải siêu tham số): tìm thành phần chính thứ nhất của các vector bài viết trong tập train (`TruncatedSVD` với 1 thành phần, không trừ trung bình, theo Arora et al.) và trừ phần chiếu lên thành phần này khỏi mọi vector. Nếu không có bước này, mọi vector bài viết gần như cùng một hướng (cosine giữa hai bài khác nhau khoảng 0,72); có bước này thì khoảng 0,01.
  - Từ ghép không có trong PhoW2V được thay bằng trung bình vector các âm tiết của nó; từ không có vector bị bỏ qua.
  - `info.json` ghi tỷ lệ token có vector và số bài không có vector nào.
- **Đầu ra:** thư mục `data/embeddings/<nhánh>/` gồm `fold{1,2,3}/{train,val,test}.{npy,csv}` và `info.json` (tham số đã dùng và thống kê theo từng fold). Mỗi file `.npy` là mảng `float32` kích thước (số bài × số chiều); file `.csv` cùng tên là bản sao của split tương ứng, dòng thứ i của `.npy` ứng với dòng thứ i của `.csv`.
- **Tập test:** mỗi fold có một bản `test.npy` riêng cho cùng 230 bài test. Với TF-IDF + SVD và PhoW2V, bản này được tạo bằng phần đã fit trên tập train của fold đó, nên cùng không gian vector với `train.npy` và `val.npy` của fold. Bi-encoder không có bước fit nên `test.npy` giống nhau ở cả 3 fold. Bỏ qua bằng `--no-test`.
- **Mô hình** lưu tại `saved_model/` (không có trong git): mô hình huấn luyện sẵn `phow2v/` (khoảng 654 MB sau khi chuyển đổi) và `vietnamese-bi-encoder/` (khoảng 542 MB); `tfidf_svd/fold{1,2,3}/pipeline.joblib` do nhánh `tfidf_svd` tạo ra.

**Tài liệu tham khảo:**

- Deerwester, S. et al. (1990). *Indexing by Latent Semantic Analysis.* JASIS, 41(6).
- Arora, S., Liang, Y. & Ma, T. (2017). *A Simple but Tough-to-Beat Baseline for Sentence Embeddings.* ICLR 2017. (loại bỏ thành phần chính thứ nhất)
- Nguyen, A. T., Dao, M. H. & Nguyen, D. Q. (2020). *A Pilot Study of Text-to-SQL Semantic Parsing for Vietnamese.* Findings of EMNLP 2020. (PhoW2V)
- Nguyen, D. Q. & Nguyen, A. T. (2020). *PhoBERT: Pre-trained language models for Vietnamese.* Findings of EMNLP 2020.
- Reimers, N. & Gurevych, I. (2019). *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks.* EMNLP 2019.

### 2.3. Các họ mô hình và ràng buộc thuật toán

Theo yêu cầu môn học về việc sử dụng các thuật toán Machine Learning cổ điển (như K-Means, KNN, SVM, Decision Tree, ...), vai trò của từng nhóm thuật toán được tách bạch để giữ đúng bản chất bài toán không giám sát:

- **Các họ mô hình phân cụm cốt lõi (Core Clustering Models):**
  - **K-Means & K-Means++:** Mô hình baseline sử dụng tâm cụm và khoảng cách trên không gian đặc trưng đã giảm chiều / chuẩn hóa $L_2$.
  - **Các họ mô hình ứng viên cần đối chiếu:** *MiniBatchKMeans*, *Agglomerative Clustering* (phân cụm phân cấp), *DBSCAN / HDBSCAN* (phân cụm theo mật độ), *Gaussian Mixture Model (GMM)* hoặc *Spectral / k-NN Graph Clustering*. *(Không gian siêu tham số của GMM và Agglomerative đã chốt, xem bên dưới; của các model còn lại do người phụ trách cập nhật.)*
  - **Không gian siêu tham số của GMM và Agglomerative** (nguồn duy nhất là `[hyperparams.gmm]` và `[hyperparams.agglomerative]` trong [`config/CONFIG.toml`](config/CONFIG.toml); mỗi study Optuna chạy `tuning.n_trials = 50` trial, sampler TPE):

    | Model | Tham số | Miền giá trị |
    | :--- | :--- | :--- |
    | GMM | `n_components` | số nguyên 3 – 50, lấy mẫu theo thang log (cùng khoảng với `k_range` của K-Means baseline) |
    | GMM | `covariance_type` | `diag`, `spherical`, `tied` (bỏ `full`: ma trận hiệp phương sai 50×50 mỗi thành phần với khoảng 600 bài dễ overfit train, val/test dồn vào 1–2 thành phần) |
    | GMM | `reg_covar` | 1e-6 – 1e-2, lấy mẫu theo thang log |
    | GMM | `init_params` | `kmeans`, `k-means++` |
    | GMM | `n_init`, `max_iter` | cố định 3 và 300 |
    | Agglomerative | `n_clusters` | số nguyên 3 – 50, lấy mẫu theo thang log (cùng khoảng với `k_range` của K-Means baseline) |
    | Agglomerative | `linkage` | `ward`, `average`, `complete` |
    | Agglomerative | `metric` | `euclidean`, `cosine` (`ward` chỉ dùng `euclidean` nên không lấy mẫu `metric` khi chọn `ward`) |

    Agglomerative không có `predict`, nên bài mới được gán vào cụm có centroid gần nhất theo cosine (`src/models/agglomerative.py`). Mỗi study chạy riêng trên từng (nhánh embedding, fold); điểm mục tiêu là S0 trên tập validation ([config/README.md](config/README.md)).
- **Vai trò bổ trợ của các thuật toán có giám sát (`KNN`, `SVM`, `Decision Tree`):**
  - Không thay thế bước phân cụm khám phá chủ đề ban đầu, nhưng có thể sử dụng làm **bài kiểm tra khả năng tách biệt (Cluster Separability Check)** hoặc gán nhãn nhanh bài viết mới dựa trên tập cụm đã xác định.

### 2.4. Pipeline thiết kế thí nghiệm

Pipeline thực nghiệm được chuẩn hóa theo 6 bước tuần tự:

1. **Tiền xử lý dữ liệu:** Gộp các file `data/<ngày>-<tháng>.csv`; loại bài rỗng, trùng lặp hoặc ít hơn 15 từ; bỏ artifact crawl, URL, emoji; chuẩn hóa teencode và dấu thanh; tách từ bằng pyvi; chia theo thời gian thành 3 fold và tập test (mục 2.1).
2. **Vector hóa:** Biểu diễn bài viết bằng 3 nhánh embedding: `TF-IDF` + `TruncatedSVD`, PhoW2V và vietnamese-bi-encoder (mục 2.2).
3. **Huấn luyện & Tìm kiếm siêu tham số:** Chạy phân cụm trên các họ mô hình với từng không gian siêu tham số và dải giá trị số cụm $N$ khác nhau.
4. **Đánh giá & Chọn cấu hình tối ưu:** Chấm điểm toàn bộ cấu hình bằng bộ độ đo phân cụm không giám sát để chọn ra cấu hình tốt nhất cho mỗi họ mô hình.
5. **Trích xuất & Đánh giá từ khóa (`c-TF-IDF`):** Sinh tập Top-$K$ từ khóa đại diện cho từng cụm từ mô hình tối ưu; đánh giá bằng Topic Coherence và Topic Diversity; lặp lại bước bổ sung stopwords nếu TD thấp.
6. **Xuất kết quả & Trực quan hóa:** Lưu cấu hình/mô hình tối ưu và xuất kết quả trực quan hóa không gian cụm 2D/3D (qua giảm chiều PCA / t-SNE / UMAP) phục vụ phân tích.

### 2.5. Giao thức đánh giá (Evaluation Protocol)

#### A. Đánh giá khả năng phân cụm — Độ đo không giám sát

| Độ đo | Hướng tối ưu | Vai trò trong thực nghiệm |
| :--- | :--- | :--- |
| **Silhouette Score** *(bắt buộc `metric='cosine'`)* | Càng cao càng tốt ($\in [-1, 1]$) | Đo độ gắn kết nội cụm so với cụm lân cận gần nhất. Với văn bản ngắn và thưa trên Threads, khoảng cách Cosine phản ánh tương đồng ngữ nghĩa chính xác hơn Euclidean. *(Thử nghiệm sơ bộ trên `data.csv` với `TF-IDF` + `TruncatedSVD` 50 chiều cho thấy giá trị dao động quanh `0.02 – 0.06` do nhiễu mạng xã hội, nên chủ yếu dùng để so sánh tương đối giữa các cấu hình).* |
| **Davies-Bouldin Index (DBI)** | Càng thấp càng tốt (gần `0`) | Đo tỷ lệ trung bình giữa độ phân tán nội cụm và khoảng cách giữa tâm cụm; nhạy với các chủ đề bị chồng lấn từ vựng (ví dụ: *Sinh viên ôn thi* và *Học tiếng Anh*). |
| **Calinski-Harabasz Index (CH)** | Càng cao càng tốt | Đo tỷ lệ phương sai giữa các cụm trên phương sai nội cụm, giúp kiểm tra mức độ tách biệt về mật độ khi chia thành $N$ cụm. |
| **Inertia (WCSS)** | Giảm dần theo $N$ | Tổng bình phương khoảng cách tới tâm cụm trong **K-Means**, dùng để vẽ biểu đồ khuỷu tay (Elbow Method) xác định vùng giá trị hợp lý cho số cụm $N$. |

#### B. Đánh giá khả năng phân cụm — Kiểm chứng có giám sát *(Cần thảo luận & chốt giao thức)*

- **Ý tưởng thiết kế:** Sau khi thu được $N$ cụm từ cấu hình tối ưu, lấy ngẫu nhiên **10% số bài viết trong mỗi cụm** để nhóm thành viên gán nhãn thủ công hoặc dùng LLM đánh giá xem nội dung từng bài có khớp với chủ đề đại diện của cụm hay không.
- **Các điểm cần thống nhất trước khi thực hiện:**
  1. Chuẩn hóa thang chấm (nhị phân *khớp / không khớp* hay thang Likert 1–3) và ngưỡng tối thiểu số bài lấy mẫu đối với cụm có kích thước nhỏ.
  2. Quy định tách biệt vai trò nếu dùng LLM (tránh trường hợp cùng một LLM vừa tóm tắt tên cụm vừa tự chấm điểm độ khớp, gây thiên lệch đánh giá).
  3. Tiêu chí đánh giá độ đồng thuận (Inter-Annotator Agreement) khi có nhiều thành viên cùng kiểm tra chéo.

#### C. Đánh giá chất lượng từ khóa đại diện (`c-TF-IDF`)

- **Topic Coherence ($C_v$ hoặc NPMI — Normalized Pointwise Mutual Information):** Đo mức độ đồng xuất hiện về mặt ngữ nghĩa của Top-$K$ từ khóa (ví dụ Top-10) trong cùng một cụm trên toàn bộ tập dữ liệu. Chỉ số NPMI cao cho thấy các từ khóa thực sự mô tả một chủ đề nhất quán (ví dụ: `giáo trình`, `ôn thi`, `sinh viên`, `học kỳ`).
- **Topic Diversity (TD):** Tỷ lệ số từ khóa duy nhất trên tổng số từ khóa đại diện của tất cả $N$ cụm:

  $$\text{Topic Diversity} = \frac{\left|\bigcup_{c=1}^{N} \text{TopK}(c)\right|}{N \times K}$$

  Giá trị nằm trong $[0, 1]$ (càng gần $1.0$ càng tốt). Nếu $\text{TD} < 0.5$, nhiều cụm đang bị lặp lại cùng nhóm từ phổ biến trên Threads (như `mọi người`, `hôm nay`, `translate`) và cần quay lại bước tiền xử lý để bổ sung danh sách stopwords.

---

## 3. Hướng mở rộng: Dynamic Topic Modeling (DTM)

Ngoài bài toán phân cụm tĩnh trên toàn bộ khoảng thời gian, dự án cân nhắc mở rộng sang **Dynamic Topic Modeling (DTM)** bằng cách tận dụng trường `posted_at`. Đây là điểm khác biệt cốt lõi so với phân cụm thông thường: mô hình hóa sự dịch chuyển từ khóa và trọng tâm thảo luận trong **cùng một chủ đề** qua từng tuần.

**Ví dụ minh họa kịch bản đầu ra kỳ vọng theo tuần:**

| Chủ đề | Cuối tháng 10 (26/10 – 01/11) | Đầu tháng 11 (02/11 – 08/11) | Giữa – Cuối tháng 11 (13/11 – 23/11) |
| :--- | :--- | :--- | :--- |
| **Học tập & Sinh viên** | `giáo trình`, `ielts`, `speaking`, `giữa kỳ` | `đăng ký tín chỉ`, `thực tập`, `tiếng anh` | `20/11`, `kỷ yếu`, `studio`, `ôn thi cuối kỳ` |
| **Mua sắm & Tiêu dùng** | `pass đồ`, `thanh lý`, `máy ảnh`, `trọ` | `local brand`, `ngáo giá`, `trà sữa 711` | `black friday`, `săn sale`, `mã giảm giá` |
| **AI & Công nghệ** | `claude`, `ai agent`, `video ai`, `bản quyền` | `chatgpt pro`, `tool`, `code`, `server` | `gemini`, `tự động hóa`, `prompt`, `api` |

---

## 4. Đầu vào, đầu ra và cấu trúc repository

### Đầu vào (Inputs)

- Các file CSV bài viết Threads theo từng ngày tại `data/` (ví dụ `data/3-11.csv`). Trong thư mục `data/`, chỉ `combined.csv` được đưa lên git.
- Danh sách từ dừng (stopwords) tùy biến cho văn bản tiếng Việt trên Threads.
- Mô hình huấn luyện sẵn cho nhánh embedding: PhoW2V (word-level, 100 chiều) và `bkai-foundation-models/vietnamese-bi-encoder`, lưu tại `saved_model/`.
- Cấu hình không gian siêu tham số và dải số cụm $N$ cho các họ mô hình phân cụm.

### Đầu ra kỳ vọng (Outputs)

- Embedding của từng fold cho 3 nhánh tại `data/embeddings/<nhánh>/` (tạo bởi `script/embed.sh`).
- Bảng so sánh các độ đo phân cụm (Silhouette Cosine, DBI, CH, Inertia) giữa các họ mô hình và siêu tham số.
- Danh sách $N$ cụm tối ưu kèm Top-$K$ từ khóa `c-TF-IDF`, điểm Topic Coherence ($C_v$/NPMI) và Topic Diversity.
- Bảng tổng hợp kết quả thẩm định mẫu 10% (thủ công / LLM).
- File trọng số/artifact mô hình lưu tại `saved_model/` (không có trong git, tạo bởi `script/train.sh`) và các biểu đồ trực quan hóa cụm 2D/3D.

### Cấu trúc thư mục

```text
quoi-de-neuf/
├── config/                   # CONFIG.toml, pyproject.toml, uv.lock
├── results/
├── data/                     # Chỉ combined.csv có trong git
│   ├── <ngày>-<tháng>.csv    # Dữ liệu crawl theo từng ngày
│   ├── combined.csv          # Tạo bởi concat.py
│   ├── preprocessed.csv      # Tạo bởi preprocess.py (clean_text, lang) và segment.py (seg_text), đầu vào của baseline
│   ├── fold{1,2,3}/          # train.csv, val.csv, test.csv; tạo bởi split.py (chia theo thời gian, test giống nhau ở 3 fold)
│   ├── embeddings/           # <nhánh>/fold{1,2,3}/{train,val,test}.{npy,csv}, tạo bởi src/pipeline/embeddings/
├── docs/
├── saved_model/              # baseline/, phow2v/, vietnamese-bi-encoder/ (không có trong git)
├── src/
│   ├── analyze/              # Vẽ biểu đồ từ kết quả baseline
│   ├── data/                 # concat.py, preprocess.py, segment.py, split.py, teencode.txt
│   ├── pipeline/             # Pipeline vector hóa, phân cụm, trích xuất từ khóa & đánh giá
│   │   ├── embeddings/       # tfidf_svd.py, phow2v.py, bi_encoder.py (mỗi nhánh embedding một file)
├── script/                   # pipeline.sh, train.sh, embed.sh, download_models.sh
├── .gitignore
└── README.md
```

---

## 5. Các điểm cần chốt & Tiêu chí hoàn thành

### Các quyết định cần nhóm thống nhất trước khi chạy full experiment

- [ ] Chốt danh sách chính xác các họ mô hình phân cụm sẽ đưa vào bảng so sánh (bên cạnh K-Means / K-Means++).
- [ ] Chốt giao thức đánh giá có giám sát trên 10% mẫu mỗi cụm (thang chấm, người chấm / LLM prompt, xử lý cụm nhiễu).

### Tiêu chí hoàn thành

Dự án được xem là hoàn thành khi đạt đủ các đầu mục sau:

1. **Dữ liệu sạch & tái lập được:** Quy trình tiền xử lý loại bỏ triệt để artifact crawl (`Translate`, ký tự nhiễu) và xử lý stopwords hiệu quả (TD $\ge 0.5$).
2. **So sánh mô hình đầy đủ:** Có kết quả thực nghiệm đối chiếu ít nhất 2–3 họ mô hình phân cụm với các độ đo Silhouette (`cosine`), DBI, CH và phân tích chọn số cụm $N$.
3. **Diễn giải chủ đề rõ ràng:** Trích xuất được Top-$K$ từ khóa `c-TF-IDF` kèm điểm Coherence/Diversity, kết hợp trực quan hóa 2D/3D và kiểm chứng mẫu 10%.
4. **Mở rộng *(nếu triển khai)*:** Hoàn thiện phân tích diễn biến chủ đề theo tuần (DTM) dựa trên trường `posted_at`.
