# Quoi de Neuf? — Phân cụm bài viết tiếng Việt trên Threads

**Nhóm 12** · Báo cáo thực nghiệm ngày 16/12/2026

**Tóm tắt.** Từ 3.093 bài viết trên Threads, nhóm giữ lại 1.679 bài tiếng Việt sau tiền xử lý và đưa 1.673 bài vào ba khung thời gian. Nhóm đã đánh giá bảy tổ hợp biểu diễn văn bản và phân cụm theo hai cách chia. Khi chia bài trong từng ngày, **GMM kết hợp PhoW2V** có điểm tổng hợp $S_0$ trung bình cao nhất (0,5292), sát với Agglomerative kết hợp PhoW2V (0,5267). Khi giữ nguyên ngày và kiểm tra trên các ngày sau, **KMeans kết hợp TF-IDF + SVD** dẫn đầu (0,5421). Ở cách chia trong ngày, cả bảy tổ hợp đều có NPMI trung bình âm. Các cụm có thể có bộ từ khóa riêng nhưng những từ này ít xuất hiện cùng nhau trong một bài.

## Bài toán và phạm vi

Một bài viết ngắn có thể vừa hỏi mua sản phẩm, vừa kể trải nghiệm cá nhân. Hai bài cùng chủ đề cũng có thể dùng từ vựng khác nhau. Khi giữ nguyên thuật toán, thay đổi cách biểu diễn văn bản ảnh hưởng thế nào đến độ tách biệt giữa các cụm? Khi các cụm tách biệt hơn, từ khóa đại diện có nhất quán hơn không?

Đơn vị phân tích là một bài viết. Các thuật toán nhận vector văn bản và gán mỗi bài một nhãn cụm. Nhóm dùng thời điểm đăng để chia dữ liệu. KMeans với TF-IDF + SVD là mô hình cơ sở (baseline). Nhóm thử mỗi thuật toán còn lại, GMM và Agglomerative, với cả ba cách biểu diễn. Các trường URL, thời điểm thu thập, lượt thích, chia sẻ và bình luận phục vụ quản lý dữ liệu, không tham gia tính khoảng cách. Do thiếu nhãn chủ đề chuẩn, nhóm đánh giá độ tách biệt và đặc trưng từ vựng trên mẫu khảo sát.

## Dữ liệu và thiết kế theo thời gian

### Từ bài viết thô đến văn bản đã tách từ

Nhóm loại bài rỗng và bài trùng hoàn toàn theo nội dung gốc. Bước làm sạch loại HTML, chữ “Translate”, chỉ số ảnh, ký tự ẩn, liên kết, email, số điện thoại và tài khoản được nhắc tên. Với hashtag, nhóm giữ phần chữ. Chương trình chuẩn hóa Unicode NFKC, xử lý biểu tượng cảm xúc, tiếng cười, ký tự lặp, dấu câu và khoảng trắng.

Bản chuẩn hóa tiếng Việt mở rộng cách viết tắt như “ko” thành “không”, quy đổi “50k” thành “50 nghìn” và thống nhất vị trí dấu thanh. Nếu ít nhất 20% số từ chứa chữ cái đặc trưng của tiếng Việt, chương trình nhận diện bài là tiếng Việt. Các trường hợp còn lại được phân loại bằng Lingua. Chương trình giữ bài tiếng Việt có ít nhất 15 đơn vị phân cách bằng khoảng trắng. Sau đó pyvi ghép các âm tiết thuộc cùng một từ, chẳng hạn “bóng đá” thành “bóng_đá”.

### Ba khung thời gian

Trong 3.093 bài ban đầu, nhóm loại 12 bài trống và 5 bài trùng. Sau bước nhận diện ngôn ngữ còn 2.323 bài tiếng Việt. Ngưỡng độ dài loại thêm 644 bài. [Phân tích dữ liệu](../src/eda.ipynb) cho thấy 1.679 bài còn lại trải trên 42 ngày có bài từ 26/05 đến 13/12/2026. Ngày 25/11 có nhiều bài nhất (86 bài). Ngày trống chỉ cho biết bộ dữ liệu không có bản ghi vào ngày đó.

Nhóm quy đổi thời điểm đăng sang giờ Việt Nam (UTC+7). [Thuật toán chia dữ liệu](../src/data/split.py) tìm ba khung liên tiếp, không chồng lấn, chênh nhau tối đa 5 ngày lịch và 100 bài. Trong các phương án hợp lệ, thuật toán ưu tiên giữ nhiều bài nhất, sau đó giảm chênh lệch số bài rồi giảm chênh lệch độ dài. Cả ngày đầu và ngày cuối đều được tính.

| Fold | Ngày đăng năm 2026 | Ngày lịch | Ngày có bài | Số bài |
| --- | --- | ---: | ---: | ---: |
| 1 | 27/10–13/11 | 18 | 13 | 525 |
| 2 | 14/11–30/11 | 17 | 12 | 527 |
| 3 | 01/12–13/12 | 13 | 12 | 621 |
| **Tổng** | **27/10–13/12** | **48** | **37** | **1.673** |

Ba khung giữ 99,64% số bài sau tiền xử lý. Sáu bài nằm trước ngày 27/10. Chênh lệch lớn nhất giữa các khung là 5 ngày và 96 bài.

### Hai cách chia trong mỗi fold

Mỗi fold có tập train, validation và test riêng với tỷ lệ mục tiêu 70% / 15% / 15%. Trong cùng một cách chia, bảy tổ hợp được đánh giá trên đúng các bài test của fold tương ứng. Mỗi bài chỉ thuộc một tập trong một fold.

- **Cắt dọc (`vertical`)** đo khả năng gán bài đăng ở những ngày sau vào các cụm đã học từ những ngày trước. Nhóm chọn hai mốc cắt giữa các ngày để tổng bình phương sai lệch so với ba tỷ lệ mục tiêu nhỏ nhất. Do giữ nguyên ngày, tỷ lệ test của fold 1 lên tới 20,95%.
- **Cắt ngang (`horizontal`)** đo khả năng gán bài khác trong cùng giai đoạn. Với mỗi ngày có ít nhất ba bài, nhóm dành trước một bài cho mỗi tập. Các bài còn lại được phân bổ theo phần còn thiếu so với tỷ lệ mục tiêu lũy kế trong fold. Nhóm xáo trộn việc gán bài trong từng ngày với seed 42. Có 36 trong 37 ngày có bài góp mặt ở cả ba tập. Ngày 12/11 chỉ có một bài và bài này thuộc train.

| Fold | Train dọc | Val dọc | Test dọc | Train ngang | Val ngang | Test ngang |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 348 | 67 | 110 | 367 | 79 | 79 |
| 2 | 375 | 81 | 71 | 369 | 79 | 79 |
| 3 | 468 | 75 | 78 | 435 | 93 | 93 |
| **Tổng** | **1.191** | **223** | **259** | **1.171** | **251** | **251** |

Các phần tiếp theo trình bày chi tiết **lần chạy cắt ngang** đã sao lưu. Bảng so sánh hai chiến lược dùng thêm kết quả cắt dọc đã sao lưu. [Thống kê dữ liệu](../src/data/_data.md) ghi rõ các mốc cắt và tỷ lệ từng tập.

## Biểu diễn văn bản

Mỗi nhánh nhận văn bản đã tách từ. TF-IDF và PhoW2V chuyển chữ về dạng thường, loại từ dừng tiếng Việt và tiếng Anh, xử lý cả cụm từ dừng đã ghép lẫn chưa ghép. Bộ tách token nhận chuỗi chữ cái dài ít nhất hai ký tự hoặc từ ghép nối bằng dấu gạch dưới. Bi-encoder giữ từ dừng và dấu câu. Với mỗi vector có độ dài lớn hơn 0, chương trình chia vector cho chuẩn $L_2$ của nó.

### TF-IDF và phân rã giá trị kỳ dị

Với $n$ bài train và $\mathrm{df}(t)$ bài chứa từ $t$, trọng số IDF có làm trơn là

$$
  \mathrm{idf}(t)=1+\log\frac{1+n}{1+\mathrm{df}(t)}.
$$

Trọng số của từ trong bài bằng IDF nhân số lần xuất hiện $f$ hoặc $1+\log f$ khi bật biến đổi dưới tuyến tính và $f>0$. Ma trận TF-IDF sau chuẩn hóa được xấp xỉ bằng $X\simeq U_r\Sigma_r V_r^\top$. Phép chiếu $XV_r$ cho biểu diễn $r$ chiều theo ý tưởng phân tích ngữ nghĩa tiềm ẩn [[1](#ref-lsa)]. Nhóm chọn từ vựng và số chiều cùng với KMeans trên từng fold. GMM và Agglomerative dùng lại chính phép chiếu đó.

### PhoW2V với trọng số IDF

Nhóm dùng vector từ PhoW2V 100 chiều [[3](#ref-phow2v)]. Nếu thiếu vector của từ ghép, chương trình lấy trung bình các vector âm tiết tìm được. Mỗi lần xuất hiện của từ nhận trọng số IDF từ baseline cùng fold. Từ ngoài từ vựng TF-IDF nhận IDF lớn nhất. Từ xuất hiện trong hơn 85% bài train bị bỏ qua.

Gọi $m_d$ là trung bình có trọng số các vector từ của bài $d$ và $u$ là hướng chính đầu tiên học bằng SVD trên các vector trung bình của train, không trừ trung bình toàn tập. Nhóm loại thành phần chung theo [[2](#ref-arora)] rồi chuẩn hóa theo công thức sau.

$$
    z_d=m_d-(m_d^\top u)u,\qquad x_d=z_d/\lVert z_d\rVert_2
    \quad\text{khi } \lVert z_d\rVert_2>0.
$$

Tỷ lệ token tìm được vector trên các tập con nằm trong khoảng 97,21–98,96%. Mọi bài đều có vector.

### Bi-encoder tiếng Việt

Nhóm dùng mô hình `bkai-foundation-models/vietnamese-bi-encoder` với kiến trúc mã hóa câu [[5](#ref-sbert), [4](#ref-phobert)]. Mô hình tổng hợp biểu diễn token bằng phép lấy trung bình và trả vector 768 chiều. Không bài nào vượt giới hạn 256 token trong lần chạy này. Cả ba fold dùng chung trọng số của bộ mã hóa. Mỗi fold có bộ vector test riêng tương ứng với các bài của fold đó.

## Thuật toán và tối ưu siêu tham số

### Ba cách gán nhãn

**KMeans.** Mô hình tối thiểu hóa tổng bình phương khoảng cách trong cụm
$J=\sum_i\lVert x_i-\mu_{c_i}\rVert_2^2$, với $\mu_{c_i}$ là tâm của cụm chứa $x_i$. Bài mới nhận nhãn của tâm gần nhất theo khoảng cách Euclid. Đại lượng $J$ là inertia trên train.

**Gaussian Mixture Model (GMM).** Mật độ hỗn hợp có dạng
$p(x)=\sum_{k=1}^{K}\pi_k\mathcal{N}(x\mid\mu_k,\Sigma_k)$, với $\sum_k\pi_k=1$.
Mô hình ước lượng tham số bằng thuật toán EM. Nhãn dùng khi đánh giá là thành phần có xác suất hậu nghiệm lớn nhất. Ràng buộc cấu trúc hiệp phương sai giúp hạn chế số tham số khi số chiều lớn so với số bài train.

**Agglomerative.** Thuật toán bắt đầu từ các cụm đơn và lần lượt gộp hai cụm theo tiêu chí liên kết. Ward chọn bước gộp làm tăng tổng bình phương sai số ít nhất. Average và complete lần lượt dùng khoảng cách trung bình và lớn nhất giữa các cặp điểm của hai cụm. Sau khi tạo cây trên các vector train khác không, nhóm tính tâm chuẩn hóa của từng cụm. Bài mới nhận nhãn có độ tương đồng cosine lớn nhất với tâm. Đây là quy tắc dự đoán bổ sung vì thuật toán phân cấp chỉ trực tiếp gán nhãn cho dữ liệu đã học.

### Không gian tìm kiếm

| Thành phần | Miền tìm kiếm và giá trị cố định |
| --- | --- |
| TF-IDF | Unigram hoặc thêm bigram. Ngưỡng tần suất tài liệu tối thiểu từ 2 đến 10 bài, tối đa từ 60% đến 95%. Giới hạn 1.000, 2.000, 3.000 hoặc 5.000 đặc trưng. Có hoặc không dùng TF dưới tuyến tính. |
| SVD | 20–100 chiều theo thang log, 10 vòng lặp. |
| KMeans | 3–50 cụm theo thang log, khởi tạo k-means++ với 5, 10, 20, 30 hoặc 50 lần khởi tạo. Ngưỡng hội tụ từ $10^{-6}$ đến $10^{-2}$ theo thang log, tối đa 300 vòng lặp. |
| GMM | 3–50 thành phần theo thang log. Hiệp phương sai dạng chéo, cầu hoặc dùng chung. Hệ số điều chuẩn từ $10^{-6}$ đến $10^{-2}$ theo thang log. Khởi tạo bằng kmeans hoặc k-means++, 3 lần, tối đa 300 vòng lặp. |
| Agglomerative | 3–50 cụm theo thang log. Ward dùng Euclid. Average và complete dùng Euclid hoặc cosine. |

### Huấn luyện và lưu mô hình

Với mỗi cách chia, nhóm chạy 21 đợt tối ưu bằng Optuna. Mỗi đợt dùng bộ lấy mẫu TPE với seed 42 và ngân sách 50 lượt thử. Trong từng lượt, mô hình học trên train và dự đoán trên validation. Nhóm giữ mô hình có $S_0$ validation cao nhất, ưu tiên lượt đạt điểm đó đầu tiên nếu hòa. Chỉ số lượt thử bắt đầu từ 0.

Ở ba đợt dành cho baseline, mỗi fold có một lần tìm kiếm đồng thời các tham số của TF-IDF, SVD và KMeans. Nếu số đặc trưng còn lại không đủ cho số chiều SVD đã chọn, Optuna bỏ qua lượt đó. Hai fold đầu chọn unigram và TF thông thường. Fold 3 chọn cả unigram lẫn bigram và TF dưới tuyến tính.

| Fold | Min DF | Max DF | Từ vựng | Chiều SVD | Số cụm | Số lần khởi tạo | Trial | $S_0$ validation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 10 | 0,8772 | 56 | 37 | 3 | 10 | 43 | 0,5863 |
| 2 | 7 | 0,9287 | 142 | 20 | 8 | 50 | 24 | 0,5267 |
| 3 | 3 | 0,8038 | 733 | 20 | 4 | 30 | 49 | 0,5561 |

Tiếp theo, GMM và Agglomerative được tối ưu trên ba cách biểu diễn ở từng fold, tổng cộng 18 đợt tối ưu. Nhóm lưu 21 mô hình đã học cùng siêu tham số và điểm validation. Khi dự đoán trên test, [chương trình đánh giá](../src/pipeline/run_test.py) nạp lại tâm KMeans, phân phối của GMM hoặc các tâm chuẩn hóa của Agglomerative theo đúng fold. Validation chỉ dùng để chọn lượt thử. Mô hình được giữ nguyên sau khi chọn, không huấn luyện lại trên train gộp với validation.

## Từ khóa và giao thức đánh giá

### Chất lượng phân cụm

Với bài $i$, gọi $a_i$ là khoảng cách cosine trung bình đến các bài khác cùng cụm và $b_i$ là khoảng cách trung bình nhỏ nhất đến một cụm khác. Silhouette là trung bình của $(b_i-a_i)/\max(a_i,b_i)$, với điểm của cụm đơn bằng 0. Giá trị gần 0 cho thấy hai khoảng cách tương đương nhau.

Davies–Bouldin (DB) lấy trung bình trên các cụm của tỷ số bất lợi nhất giữa tổng độ phân tán của hai cụm và khoảng cách hai tâm. DB càng thấp càng tốt. Calinski–Harabasz (CH) so sánh biến thiên giữa các cụm với biến thiên trong cụm, có hiệu chỉnh theo số cụm và số mẫu. CH càng cao càng tốt. Nhóm tính DB và CH trên các vector đã chuẩn hóa bằng các hàm của scikit-learn.

### Trích từ khóa bằng c-TF-IDF

Với mỗi tập đang đánh giá, nhóm ghép các bài có cùng nhãn thành một văn bản đại diện. Tập ứng viên gồm unigram và bigram xuất hiện trong ít nhất 3 bài và tối đa 85% số bài, giới hạn 5.000 đặc trưng. Gọi $f_{tc}$ là số lần từ $t$ xuất hiện trong cụm $c$, $L_c$ là tổng số lượt từ của cụm, $A$ là trung bình của $L_c$ và $f_t=\sum_c f_{tc}$. Điểm từ khóa là

$$
  w_{tc}=\frac{f_{tc}}{\max(1,L_c)}
          \log\left(1+\frac{A}{\max(1,f_t)}\right).
$$

Nhóm giữ tối đa 10 từ khóa có điểm dương cho mỗi cụm, loại bigram lặp từ và bỏ unigram đã nằm trong bigram xếp cao hơn. Các từ khóa trên test được trích sau khi dự đoán nhãn và chỉ phục vụ đánh giá, không dùng để điều chỉnh mô hình.

**Độ đa dạng (TD).** Với $C$ cụm và tập từ khóa $T_c$ của cụm $c$, nhóm tính
$\mathrm{TD}=|\bigcup_c T_c|/(10C)$. Mẫu số cố định nên cụm thiếu từ khóa cũng làm giảm TD.

**Độ nhất quán (NPMI).** Xác suất được ước lượng theo tỷ lệ bài có chứa từ trên toàn bộ tập đang chấm. Với hai từ khóa $a,b$ cùng xuất hiện ít nhất một lần, công thức trước khi thêm hằng số ổn định số học là

$$
  \mathrm{NPMI}(a,b)=
   \frac{\log[p(a,b)/(p(a)p(b))]}{-\log p(a,b)}.
$$

Cặp không đồng xuất hiện nhận $-1$. Nhóm lấy trung bình qua các cặp hợp lệ trong từng cụm rồi lấy trung bình đều qua các cụm. Cụm không có cặp hợp lệ nhận 0.

### Chọn cấu hình trên validation và tổng hợp trên test

Nhóm chuẩn hóa các chỉ số để giá trị cao hơn luôn tốt hơn. Các phép biến đổi cố định giúp điểm của một lượt thử không phụ thuộc vào các lượt thử khác.

$$
\begin{aligned}
S_1&=(\mathrm{Sil}_{\mathrm{cos}}+1)/2, &
S_2&=1/(1+\mathrm{DB}), &
S_3&=\mathrm{CH}/(\mathrm{CH}+5),\\
S_4&=\mathrm{TD}, &
S_5&=(\mathrm{NPMI}+1)/2.
\end{aligned}
$$

Nhóm lấy trung bình cộng trong từng nhóm chỉ số, rồi dùng trung bình nhân với trọng số bằng nhau giữa chất lượng phân cụm $C$ và chất lượng từ khóa $T$.

$$
 C=\frac{S_1+S_2+S_3}{3},\qquad T=\frac{S_4+S_5}{2},\qquad
 S_0=\sqrt{C\,T}.
$$

Với cùng tổng $C+T$, điểm $S_0$ cao hơn khi hai nhóm cân bằng hơn. Chẳng hạn, $C=0{,}9$ và $T=0{,}1$ cho $S_0=0{,}3$, trong khi $C=T=0{,}5$ cho $S_0=0{,}5$. [Hàm mục tiêu](../src/pipeline/hyperparam_tuning/objective.py) tính điểm tổng hợp trước khi làm tròn các điểm chuẩn hóa. Trong quá trình tối ưu, lượt thử tạo ra dưới ba cụm trên validation nhận $S_0=0$.

Với thuật toán $M$ và cách biểu diễn $E$, nhóm tính điểm riêng trên test của từng fold rồi lấy trung bình đều, kể cả khi số bài khác nhau.

$$
 \overline S_j(M,E)=\frac13\sum_{f=1}^{3} S_j^{\mathrm{test}}(M,E,f),
 \qquad j=0,\dots,5.
$$

Cụ thể, $\overline S_0$ là trung bình của ba điểm tổng hợp đã tính ở từng fold. Việc gộp tất cả bài test rồi tính một điểm duy nhất sẽ làm mất thông tin về mô hình riêng của từng giai đoạn.

### Chọn từ khóa và fold để minh họa

**Chọn fold.** Với mỗi cặp thuật toán $M$ và cách biểu diễn $E$, nhóm [vẽ một biểu đồ](../src/analyze/visual_cluster_2d.py) cho fold có $S_0$ trên test cao nhất.

$$
f^*(M,E)=\underset{f\in\{1,2,3\}}{\arg\max}\; S_0^{\mathrm{test}}(M,E,f).
$$

Bảy biểu đồ minh họa kết quả tốt nhất của từng tổ hợp. Khi so sánh các tổ hợp, nhóm vẫn dùng điểm trung bình của cả ba fold.

**Chọn từ khóa.** Với mỗi cụm $c$, nhóm lấy tối đa 30 ứng viên theo c-TF-IDF và tính độ liên quan của từ $t$ với cụm theo công thức

$$
R(t,c)=0{,}5\,N_c(w_{tc})+0{,}5\,N_c\!\left(\cos(v_t,\mu_c)\right).
$$

- **c-TF-IDF** cho điểm $w_{tc}$, phản ánh mức độ đặc trưng của từ đối với cụm.
- **Bi-encoder** đo độ gần về nghĩa qua cosine giữa vector từ khóa $v_t$ và vector trung bình $\mu_c$ của các bài trong cụm.
- **Chuẩn hóa min–max** $N_c$ đưa từng loại điểm về cùng thang $[0,1]$ trong mỗi cụm.

**Giảm lặp ý.** [Maximal Marginal Relevance (MMR)](../src/evaluation.py) chọn từ có $R$ cao nhất trước. Với tập từ đã chọn $A$, mỗi lượt tiếp theo lấy ứng viên có điểm lớn nhất theo công thức

$$
\mathrm{MMR}(t\mid A,c)=0{,}7\,R(t,c)-0{,}3\max_{a\in A}\cos(v_t,v_a).
$$

Số hạng đầu ưu tiên từ sát nội dung cụm, còn số hạng sau giảm điểm của từ gần nghĩa với từ đã chọn. Mỗi cụm hiển thị tối đa 5 từ khóa. Điểm $S_4$ và $S_5$ vẫn dùng tối đa 10 từ khóa theo c-TF-IDF ban đầu.

## Kết quả và thảo luận

### So sánh hai chiến lược chia dữ liệu

Bảng trình bày $\overline S_0$ trên test, tính từ [kết quả cắt dọc đã lưu](../results/archive/2026-12-16_18-38-16/test/by_fold.csv) và [kết quả cắt ngang đã lưu](../results/archive/2026-12-17_01-04-00_horizontal/test/by_fold.csv). Chữ đậm đánh dấu giá trị cao nhất trong mỗi cột.

| Mô hình | Biểu diễn | Cắt dọc | Cắt ngang |
| --- | --- | ---: | ---: |
| KMeans | TF-IDF + SVD | **0,5421** | 0,5082 |
| GMM | TF-IDF + SVD | 0,5295 | 0,5037 |
| GMM | PhoW2V | 0,5310 | **0,5292** |
| GMM | Bi-encoder | 0,4689 | 0,4463 |
| Agglomerative | TF-IDF + SVD | 0,5293 | 0,5051 |
| Agglomerative | PhoW2V | 0,5318 | 0,5267 |
| Agglomerative | Bi-encoder | 0,4587 | 0,4528 |

Cả bảy tổ hợp đều có điểm trung bình thấp hơn ở lần cắt ngang. Thứ hạng cũng thay đổi. KMeans giảm từ 0,5421 xuống 0,5082, trong khi GMM với PhoW2V chỉ chênh 0,0018 giữa hai lần chạy. Hai chiến lược thay đổi cả bài dùng để học lẫn bài dùng để đánh giá. Với 259 bài test khi cắt dọc và 251 bài khi cắt ngang, chênh lệch trên chưa đủ để khẳng định chiến lược nào tốt hơn.

### Điểm validation khi cắt ngang

Mỗi ô là $S_0$ validation của lượt thử được giữ lại. Điểm baseline lấy từ tệp `meta.json` lưu cùng mô hình KMeans của từng fold. Mười tám kết quả còn lại lấy từ [bảng tổng hợp tối ưu](../results/archive/2026-12-17_01-04-00_horizontal/tuning/summary.csv).

| Mô hình | Biểu diễn | Fold 1 | Fold 2 | Fold 3 |
| --- | --- | ---: | ---: | ---: |
| KMeans | TF-IDF + SVD | 0,5863 | 0,5267 | 0,5561 |
| GMM | TF-IDF + SVD | 0,5304 | 0,5327 | 0,5810 |
| GMM | PhoW2V | 0,5216 | 0,5302 | 0,5495 |
| GMM | Bi-encoder | 0,4676 | 0,4623 | 0,4797 |
| Agglomerative | TF-IDF + SVD | 0,5351 | 0,5209 | 0,5603 |
| Agglomerative | PhoW2V | 0,5217 | 0,5399 | 0,5484 |
| Agglomerative | Bi-encoder | 0,4561 | 0,4935 | 0,4761 |

### Điểm test khi cắt ngang

Các cột dưới đây là trung bình đều của ba fold. Cột $\overline S_0$ lấy từ điểm từng fold, còn năm cột thành phần có thể đối chiếu với [baseline](../results/archive/2026-12-17_01-04-00_horizontal/test/baseline.csv) và [sáu tổ hợp còn lại](../results/archive/2026-12-17_01-04-00_horizontal/test/summary.csv). Giá trị cao hơn tốt hơn ở cả sáu cột.

| Mô hình | Biểu diễn | $\overline S_0$ | $\overline S_1$ | $\overline S_2$ | $\overline S_3$ | $\overline S_4$ | $\overline S_5$ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| KMeans | TF-IDF + SVD | 0,5082 | 0,5420 | 0,2959 | 0,4667 | 0,8306 | 0,3572 |
| GMM | TF-IDF + SVD | 0,5037 | 0,5126 | **0,3271** | 0,4279 | 0,7611 | **0,4419** |
| GMM | PhoW2V | **0,5292** | 0,5469 | 0,2455 | 0,5149 | 0,9233 | 0,3623 |
| GMM | Bi-encoder | 0,4463 | 0,5089 | 0,1693 | 0,2968 | 0,9222 | 0,3040 |
| Agglomerative | TF-IDF + SVD | 0,5051 | 0,5282 | 0,2909 | 0,4541 | 0,8292 | 0,3759 |
| Agglomerative | PhoW2V | 0,5267 | **0,5532** | 0,2396 | **0,5418** | **0,9556** | 0,2923 |
| Agglomerative | Bi-encoder | 0,4528 | 0,5051 | 0,2310 | 0,2631 | 0,8511 | 0,3827 |

![Điểm S₀ trên ba fold khi cắt ngang. Hình thoi biểu diễn trung bình của từng tổ hợp.](../results/archive/2026-12-17_01-04-00_horizontal/figures/plot_score.png)

**So sánh hai tổ hợp dẫn đầu.** GMM với PhoW2V đạt $\overline S_0=0{,}5292$, hơn Agglomerative với PhoW2V khoảng 0,0025. Agglomerative dẫn đầu ở fold 1, còn GMM dẫn đầu ở fold 2 và 3. Agglomerative có Silhouette cosine trung bình cao hơn (0,1063 so với 0,0938) và độ đa dạng từ khóa cao hơn (0,9556 so với 0,9233). GMM có NPMI trung bình cao hơn (−0,2754 so với −0,4154). Khoảng cách điểm tổng hợp nhỏ và chỉ có ba fold nên thứ hạng cần được diễn giải thận trọng.

**Độ cân bằng giữa các cụm.** GMM với TF-IDF + SVD có điểm DB chuẩn hóa và điểm nhất quán từ khóa trung bình cao nhất. Tuy nhiên, ở fold 2, mô hình này gán 62 trong 79 bài vào một cụm, có cụm chỉ gồm một bài và Silhouette cosine là −0,0462. Điểm từng thành phần cần được đọc cùng phân bố kích thước cụm.

**Khả năng diễn giải.** Ngay cả tổ hợp có $\overline S_5$ cao nhất cũng chỉ đạt NPMI trung bình −0,1161. Độ dài bài viết và quy mô tập test có thể ảnh hưởng đến số lần quan sát được các cặp từ cùng xuất hiện. Độ đa dạng cao cho biết các cụm ít dùng chung từ khóa, nhưng chưa đủ để xác nhận mỗi cụm có một chủ đề rõ ràng.

Các biểu đồ thành phần cho phép đối chiếu [Silhouette](../results/archive/2026-12-17_01-04-00_horizontal/figures/plot_score_s1.png), [Davies–Bouldin](../results/archive/2026-12-17_01-04-00_horizontal/figures/plot_score_s2.png), [Calinski–Harabasz](../results/archive/2026-12-17_01-04-00_horizontal/figures/plot_score_s3.png), [độ đa dạng từ khóa](../results/archive/2026-12-17_01-04-00_horizontal/figures/plot_score_s4.png) và [độ nhất quán từ khóa](../results/archive/2026-12-17_01-04-00_horizontal/figures/plot_score_s5.png) trên cả ba fold.

### Bảy biểu đồ cụm trên tập test

Mỗi hàng ghi $S_0$ test của ba fold. **Điểm in đậm** dẫn đến ảnh 2D của fold được chọn. Cột cuối ghi số cụm thực tế trên ảnh. Hai tổ hợp Bi-encoder dùng 79 bài test của fold 1, năm tổ hợp còn lại dùng 93 bài của fold 3.

| Mô hình | Biểu diễn | Fold 1 | Fold 2 | Fold 3 | Số cụm trên ảnh |
| --- | --- | ---: | ---: | ---: | ---: |
| KMeans | TF-IDF + SVD | 0,4763 | 0,5113 | [**0,5369**](../results/archive/2026-12-17_01-04-00_horizontal/figures/2d/kmeans_tfidf_svd_fold3.png) | 4 |
| GMM | TF-IDF + SVD | 0,4727 | 0,5036 | [**0,5347**](../results/archive/2026-12-17_01-04-00_horizontal/figures/2d/gmm_tfidf_svd_fold3.png) | 3 |
| GMM | PhoW2V | 0,5172 | 0,5180 | [**0,5525**](../results/archive/2026-12-17_01-04-00_horizontal/figures/2d/gmm_phow2v_fold3.png) | 3 |
| GMM | Bi-encoder | [**0,4543**](../results/archive/2026-12-17_01-04-00_horizontal/figures/2d/gmm_bi_encoder_fold1.png) | 0,4365 | 0,4480 | 3 |
| Agglomerative | TF-IDF + SVD | 0,4780 | 0,5045 | [**0,5329**](../results/archive/2026-12-17_01-04-00_horizontal/figures/2d/agglomerative_tfidf_svd_fold3.png) | 3 |
| Agglomerative | PhoW2V | 0,5293 | 0,5143 | [**0,5365**](../results/archive/2026-12-17_01-04-00_horizontal/figures/2d/agglomerative_phow2v_fold3.png) | 3 |
| Agglomerative | Bi-encoder | [**0,4660**](../results/archive/2026-12-17_01-04-00_horizontal/figures/2d/agglomerative_bi_encoder_fold1.png) | 0,4426 | 0,4499 | 3 |

### Ví dụ từ GMM và PhoW2V ở fold 3

Mô hình chia 93 bài test thành ba cụm, đạt $S_0=0{,}5525$. Bảng đối chiếu năm từ đầu theo c-TF-IDF với năm từ hiển thị sau khi xếp hạng lại từ danh sách tối đa 30 ứng viên.

| Cụm | Số bài | Năm từ đầu theo c-TF-IDF | Từ khóa trên ảnh |
| --- | ---: | --- | --- |
| 0 | 38 | học, giải, mẹ, nhận, tăng | mẹ, học, nhận, đức, giải |
| 1 | 24 | nhớ, mùa, quà, yêu, ảnh | quà, nhớ, mùa, yêu, tone |
| 2 | 31 | mua, nhỏ, da, ngon, thơm | mua, ngon, túi, thơm, nhỏ |

![GMM với PhoW2V ở fold 3, gồm 93 bài trong ba cụm và năm từ khóa hiển thị cho mỗi cụm.](../results/archive/2026-12-17_01-04-00_horizontal/figures/2d/gmm_phow2v_fold3.png)

Ở cụm 2, “túi” đi vào danh sách hiển thị còn “da” rời khỏi nhóm năm từ đầu. Các từ “mua”, “ngon”, “thơm” và “túi” gợi ý nhiều loại sản phẩm. Với danh sách dùng để chấm điểm, 30 vị trí từ khóa của ba cụm đều khác nhau nên TD đạt 1,0000. NPMI chỉ đạt −0,3555. Cần đọc bài trong cụm trước khi đặt tên chủ đề cụ thể.

## Giới hạn và hướng phát triển

- **Độ phủ từ vựng.** Từ vựng TF-IDF của ba fold lần lượt có 56, 142 và 733 đặc trưng. Khi cắt ngang, 14/79, 8/79 và 0/93 bài test tương ứng có vector TF-IDF + SVD bằng 0. Các bài có cùng vector nhận cùng dự đoán dù nội dung có thể khác nhau. Cần theo dõi tỷ lệ này khi chọn ngưỡng tần suất tài liệu.
- **Phụ thuộc giữa các nhánh.** TF-IDF và SVD được tối ưu cùng KMeans trước khi dùng cho GMM và Agglomerative. PhoW2V cũng dùng IDF từ baseline. Kết quả mô tả các tổ hợp trong quy trình đã chạy. Có thể thử tối ưu riêng từng cách biểu diễn cho từng thuật toán để đánh giá ảnh hưởng của việc dùng chung.
- **Phạm vi suy luận.** Cắt ngang cho phép bài cùng ngày, cùng sự kiện xuất hiện ở cả train và test. Ba khung chỉ bao phủ 48 ngày lịch. Các ảnh chọn theo điểm test cao nhất dễ tạo ấn tượng lạc quan về chất lượng điển hình. Khi so sánh, cần xem đủ ba fold và tránh suy diễn nhãn cùng số ở hai fold là cùng chủ đề.
- **Đánh giá chủ đề.** Nhóm chưa có nhãn chuẩn hoặc đánh giá độc lập của người đọc. Bước tiếp theo là lấy mẫu phân tầng theo cụm, kiểm tra mức phù hợp của từ khóa với bài viết và đo độ đồng thuận giữa người đánh giá.

## Tái lập thí nghiệm

Từ thư mục gốc, với Bash, uv và [dữ liệu thô](../data/combined.csv), chọn một trong hai lệnh dưới đây. [Pipeline](../script/pipeline.sh) chuẩn bị môi trường, tải các mô hình tiền huấn luyện còn thiếu, tiền xử lý, chia dữ liệu, tối ưu baseline, tạo vector, tối ưu GMM và Agglomerative, đánh giá và vẽ biểu đồ theo [cấu hình dự án](../config/CONFIG.toml).

```bash
./script/pipeline.sh --strategy horizontal
./script/pipeline.sh --strategy vertical
```

Lệnh không truyền `--strategy` mặc định cắt dọc. Hai chiến lược ghi vào cùng các đường dẫn dữ liệu, vector, mô hình và kết quả. Để giữ số liệu và hình trước khi chạy lại, dùng `./script/archive.sh`. [Script sao lưu](../script/archive.sh) tạo thư mục `results/archive/YYYY-MM-DD_HH-MM-SS/` theo giờ Việt Nam, chỉ lưu CSV và hình. Ảnh và bảng điểm cắt ngang trong báo cáo liên kết đến [bản sao lưu ngày 17/12/2026](../results/archive/2026-12-17_01-04-00_horizontal/).

## Tài liệu tham khảo

1. <a id="ref-lsa"></a> S. Deerwester và cộng sự (1990).
Indexing by Latent Semantic Analysis. *JASIS*, 41(6).

2. <a id="ref-arora"></a> S. Arora, Y. Liang và T. Ma (2017).
A Simple but Tough-to-Beat Baseline for Sentence Embeddings. *ICLR*.

3. <a id="ref-phow2v"></a> A. T. Nguyen, D. P. Nguyen và D. Q. Nguyen (2020).
A Pilot Study of Text-to-SQL Semantic Parsing for Vietnamese.
*Findings of EMNLP*. [Kho mô hình PhoW2V](https://github.com/datquocnguyen/PhoW2V).

4. <a id="ref-phobert"></a> D. Q. Nguyen và A. T. Nguyen (2020).
PhoBERT: Pre-trained Language Models for Vietnamese. *Findings of EMNLP*.

5. <a id="ref-sbert"></a> N. Reimers và I. Gurevych (2019).
Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks.
*EMNLP-IJCNLP*. [Bi-encoder tiếng Việt dùng trong thí nghiệm](https://huggingface.co/bkai-foundation-models/vietnamese-bi-encoder).
