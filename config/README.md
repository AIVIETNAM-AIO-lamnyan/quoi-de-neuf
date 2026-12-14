# Config và hàm chấm điểm dùng chung

Dành cho mọi người làm model. Ai cũng chấm điểm bằng cùng một hàm và cùng một [CONFIG.toml](CONFIG.toml) thì bảng so sánh mới có ý nghĩa.

## 1. Cài đặt và tạo dữ liệu

Cần `uv` và Python từ 3.12. Chạy từ thư mục gốc của repo:

```bash
uv sync --directory config
uv run --project config src/data/preprocess.py   # data/combined.csv -> data/preprocessed.csv
uv run --project config src/data/split.py        # -> data/fold{1,2,3}_{train,val}.csv, data/test.csv
```

Nếu có đủ các file crawl theo ngày trong `data/` thì dùng `./script/pipeline.sh`.

Cách dùng từng tập: **train** để fit model, **val** để chọn tham số, **test** chỉ để chấm cấu hình đã chọn.

## 2. Điểm S0

| | Metric | Chuẩn hóa về [0, 1] | Nhóm |
|---|---|---|---|
| S1 | Silhouette (cosine) | (s + 1) / 2 | cluster |
| S2 | Davies-Bouldin (càng thấp càng tốt) | 1 / (1 + DB) | cluster |
| S3 | Calinski-Harabasz | CH / (CH + `ch_norm_const`) | cluster |
| S4 | Topic Diversity | giữ nguyên | topic |
| S5 | Topic Coherence (NPMI) | (NPMI + 1) / 2 | topic |

```
S0 = (S1 + S2 + S3) / 3 x cluster_weight + (S4 + S5) / 2 x topic_weight
```

Giá trị đang dùng: `ch_norm_const = 5`, `cluster_weight = 0.5`, `topic_weight = 0.5`.

Nếu tập được chấm có ít hơn 2 cụm thì S0 = 0.

## 3. Cách gọi `score_split`

Bạn chỉ cần đưa vào `X` (mỗi post một vector) và `labels` (cụm của từng post), đúng thứ tự dòng của file CSV.

```python
import tomllib

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from src.pipeline.objective import score_split
from src.pipeline.text_features import load_stopwords, strip_stop_phrases

with open("config/CONFIG.toml", "rb") as f:
    config = tomllib.load(f)

# Stopwords: giống baseline (file tiếng Việt + danh sách tiếng Anh của scikit-learn)
unigrams, phrases = load_stopwords(config["paths"]["stopwords_file"])
feat = config["features"]
english = set(ENGLISH_STOP_WORDS) | set(feat["english_stopwords_extra"])
stop_words = sorted(set(unigrams) | (english - set(feat["english_stopwords_exclude"])))

val = pd.read_csv("data/fold1_val.csv")
texts = strip_stop_phrases(val["clean_text"].tolist(), phrases)

# X: mảng (len(val), số chiều), labels: mảng len(val) do model của bạn tạo ra
scores = score_split(X, labels, texts, stop_words, config)
print(scores["S0"], scores["cluster_score"], scores["topic_score"])
```

Chạy script từ thư mục gốc:

```bash
PYTHONPATH=. uv run --project config python duong_dan/script_cua_ban.py
```

Kết quả là một dict gồm metric thô, S1-S5 (`S1_sil`, `S2_db`, `S3_ch`, `S4_td`, `S5_tc`), `cluster_score`, `topic_score`, `S0`, `n_clusters`, kích thước cụm và `noise_ratio`.

## 4. Mục nào trong CONFIG.toml là của chung

| Mục | Quy định |
|---|---|
| `[objective]`, `[split]`, `[features]`, `[topic_extraction]`, `[evaluation]`, `random_state` | **Chung.** Chỉ đổi khi cả nhóm đồng ý, vì đổi là điểm cũ không còn so được |
| `[hyperparams.<model>]` | Của người làm model đó. Thêm mục mới, ví dụ `[hyperparams.dbscan]` |
| `[tuning]`, `[hyperparams.gmm]`, `[hyperparams.agglomerative]` | Cấu hình cho phần tuning GMM và Agglomerative. Code tuning chưa có trên nhánh này |

## 5. Lưu ý và việc còn mở

- **Điểm nhiễu (nhãn -1, DBSCAN) chưa bị phạt.** Các bài này bị loại khỏi phần tính điểm, nên bỏ nhiều bài khó có thể làm S0 tăng. Trong lúc nhóm chưa chốt cách xử lý, hãy báo `noise_ratio` cùng với S0.
- **`ch_norm_const = 5` chọn theo TF-IDF.** Với embedding khác, CH có thể ở thang khác, cần xem lại.
- **NPMI tính trên chính tập đang chấm**, nên với val nhỏ (khoảng 100 bài) điểm dễ dao động.
- Định dạng file embedding sẽ được bổ sung sau.
