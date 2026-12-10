# Hệ thống hỗ trợ gợi ý sản phẩm TMĐT

Đồ án xây dựng prototype gợi ý sản phẩm điện tử dựa trên lịch sử đánh giá, sử dụng Baseline Popularity, KNNBasic và SVD. Ứng dụng minh họa được xây dựng bằng Python và Streamlit.

> **Lưu ý về các tệp không có trong GitHub:** Repository không chứa hai tệp dữ liệu gốc `reviews.json.gz`, `meta_Electronics.json.gz` và tệp mô hình nhị phân `best_svd_model.joblib` vì dung lượng của chúng vượt giới hạn upload/push thông thường của GitHub. Đây là các tệp được lưu riêng, không phải file bị thiếu do lỗi tải lên. Hướng dẫn lấy dữ liệu và tạo lại mô hình được trình bày bên dưới.

## 1. Cấu trúc repository

Các thành phần chính được đưa lên GitHub:

| Tệp/thư mục | Chức năng |
|---|---|
| `app.py` | Giao diện ứng dụng Streamlit |
| `train_recommender.py` | Pipeline tiền xử lý, huấn luyện và đánh giá mô hình |
| `recsys_utils.py` | Các hàm chia dữ liệu và tính chỉ số đánh giá |
| `1_EDA.ipynb` | Notebook phân tích dữ liệu và khởi chạy pipeline |
| `tests/` | Các kiểm thử tự động cho hàm xử lý cốt lõi |
| `TEST_CASES.md` | Mô tả các trường hợp kiểm thử |
| `requirements.txt` | Danh sách thư viện cần cài đặt |
| `popular_items_with_meta.csv` | Bảng catalog sản phẩm đã ghép metadata, được dùng làm đầu vào cho giao diện |
| `model_comparison_metrics.csv` | Bảng kết quả đánh giá mô hình được lưu kèm repository |
| `model_metadata.json` | Thông tin lần huấn luyện và cấu hình đánh giá |
| `best_svd_model.txt` | Bản ghi dạng văn bản về tham số/thông tin mô hình; **không phải** tệp mô hình để nạp chạy |
| `eda_summary.txt` | Bản tóm tắt thống kê và thực nghiệm |
| `sample_user_ids.txt` | Danh sách User ID mẫu đã xuất hiện trong Trainset, dùng để thử nghiệm chức năng gợi ý cá nhân hóa |
| `README.md` | Tài liệu hướng dẫn này |

### Các tệp được lưu riêng, không commit lên GitHub

| Tệp | Lý do và cách sử dụng |
|---|---|
| `reviews.json.gz` | Dataset review gốc, dung lượng lớn. Tải từ nguồn dữ liệu được nêu tại Mục 2 và đặt cạnh `train_recommender.py` khi huấn luyện lại. |
| `meta_Electronics.json.gz` | Dataset metadata gốc, dung lượng lớn. Tải từ cùng nguồn và đặt cạnh `train_recommender.py` khi huấn luyện lại. |
| `best_svd_model.joblib` | Mô hình SVD nhị phân, dung lượng vượt giới hạn GitHub thông thường. Tệp được tạo lại khi chạy pipeline huấn luyện; `best_svd_model.txt` không thể thay thế tệp này. |

Các thư mục/tệp phụ như `.venv/`, `.pytest_cache/`, `__pycache__/`, `.ipynb_checkpoints/` và `legacy_artifacts/` không phải thành phần bắt buộc để cài đặt hoặc chạy ứng dụng nên không được đưa vào repository.

## 2. Dataset đầu vào

Đồ án sử dụng Amazon Product Reviews 5-core thuộc danh mục **Electronics**.

**Nguồn dữ liệu:** [UCSD McAuley Lab – Amazon Product Data](https://mcauleylab.ucsd.edu/public_datasets/data/amazon/datasets.html)

Tải đúng phiên bản dữ liệu Electronics tương ứng, gồm hai tệp:

- `reviews.json.gz`
- `meta_Electronics.json.gz`

Sau khi tải, đặt hai tệp trực tiếp trong thư mục dự án, cùng cấp với `train_recommender.py`. Pipeline đọc đúng hai tên tệp này. Dữ liệu cần ở dạng JSON Lines nén gzip, mỗi dòng là một JSON object.

Các trường review cần có: `reviewerID`, `asin`, `overall`, `unixReviewTime`. Metadata cần có `asin`, `title`; `brand` và `categories` được đọc bổ sung nếu có.

### Danh sách User ID mẫu

Tệp `sample_user_ids.txt` chứa các User ID đã xuất hiện trong Trainset của mô hình SVD. Những người dùng này đã có lịch sử đánh giá trong dữ liệu huấn luyện, do đó có thể được sử dụng để kiểm tra chức năng gợi ý sản phẩm cá nhân hóa.

Cách sử dụng:

1. Mở tệp `sample_user_ids.txt` trên GitHub hoặc tải về máy.
2. Chọn một User ID bất kỳ trong danh sách.
3. Sao chép User ID và nhập vào ô User ID trên giao diện Streamlit.
4. Chọn số lượng sản phẩm Top-K và nhấn nút "Gợi ý sản phẩm".
5. Hệ thống kiểm tra User ID trong Trainset, sử dụng SVD để dự đoán điểm đánh giá và hiển thị danh sách sản phẩm được cá nhân hóa.

Tệp này chỉ đóng vai trò danh sách tham khảo để lựa chọn người dùng khi demo; ứng dụng không tự động đọc danh sách từ `sample_user_ids.txt`. Người dùng nhập User ID trực tiếp trên giao diện.

Khi thay đổi dataset hoặc huấn luyện lại mô hình trên một Trainset khác, cần kiểm tra và cập nhật danh sách User ID để bảo đảm các ID mẫu vẫn tồn tại trong mô hình đang sử dụng.

**Nếu chỉ muốn kiểm tra giao diện mà không huấn luyện lại:** cần có thêm tệp `best_svd_model.joblib` được cung cấp riêng. Nếu chưa có tệp này, thực hiện các bước tải dataset và huấn luyện tại Mục 4 để tạo mô hình. Ứng dụng không thể dùng `best_svd_model.txt` thay cho tệp `.joblib`.

## 3. Môi trường

Khuyến nghị Python 3.12 và môi trường ảo riêng. Trong PowerShell tại thư mục dự án:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Nếu máy đã có môi trường Surprise hoạt động, có thể cài các thư viện còn thiếu trong môi trường đó thay vì tạo mới.

## 4. Huấn luyện và đánh giá

Đảm bảo hai dataset đã được đặt cạnh `train_recommender.py`, sau đó chạy:

```powershell
python train_recommender.py
```

Notebook `1_EDA.ipynb` cũng có thể khởi chạy cùng pipeline bằng cách chạy cell cuối.

Pipeline thực hiện:

1. Đọc reviews theo dòng, chỉ giữ `User_ID`, `Item_ID`, `Rating` và `Timestamp`.
2. Kiểm tra trường bắt buộc, rating 1–5 và loại bản ghi trùng hoàn toàn.
3. Temporal Split toàn cục 80/20 theo `unixReviewTime`. Các bản ghi có cùng timestamp ở mốc chia được đưa cùng sang Test để bảo đảm `max(Train Timestamp) < min(Test Timestamp)`.
4. Popularity và SVD chỉ học từ Train.
5. GridSearchCV 3-Fold chỉ chạy trên Dataset Train. Test được giữ độc lập đến bước đánh giá.
6. KNN lấy tối đa 70.000 tương tác từ Train vì giới hạn RAM; KNN vẫn được đánh giá trên cùng tập Test. Do số tương tác huấn luyện khác nhau, kết quả KNN cần được diễn giải thận trọng.
7. Top-K dùng relevance `Rating >= 4`, loại item đã được user đánh giá trong Train, lấy tối đa 500 negative candidates/user từ catalog Train và dùng cùng candidate sets cho ba mô hình. Macro-averaging trên tối đa 300 users có ít nhất một relevant item phù hợp.

Grid tìm kiếm trong `train_recommender.py` có 4 cấu hình SVD (50/100 factors và reg 0.02/0.05), 3 folds. Có thể giảm lưới nếu máy thiếu RAM hoặc thời gian.

### Các tệp được tạo/cập nhật sau khi huấn luyện

Pipeline tạo hoặc cập nhật các tệp sau trong thư mục dự án:

- `best_svd_model.joblib`: mô hình SVD nhị phân để ứng dụng nạp và dự đoán.
- `best_svd_model.txt`: tham số và thông tin mô hình ở dạng văn bản.
- `model_metadata.json`: split cutoff, số lượng dữ liệu, tham số và protocol đánh giá.
- `popular_items_with_meta.csv`: catalog Train ghép metadata.
- `model_comparison_metrics.csv`: kết quả RMSE, MAE, Precision@10, Recall@10, NDCG@10 và HitRate@10.
- `eda_summary.txt`: thống kê và nhật ký tóm tắt thực nghiệm.

Các tệp CSV/JSON/TXT có trong repository là bản kết quả được lưu kèm để tham khảo. Khi chạy lại pipeline, chúng có thể được cập nhật theo dữ liệu và môi trường thực nghiệm mới. Báo cáo đồ án cũng lưu ý rằng cấu hình candidate set trong một số tệp kết quả đã lưu chưa hoàn toàn đồng nhất với cấu hình được khai báo trong mã nguồn; vì vậy cần chạy lại pipeline với một cấu hình thống nhất trước khi dùng các chỉ số Top-K để kết luận thứ hạng mô hình.

## 5. Chạy ứng dụng

Sau khi đã có `best_svd_model.joblib` và các tệp dữ liệu/metadata cần thiết (có thể tạo bằng cách chạy pipeline tại Mục 4), khởi chạy:

```powershell
streamlit run app.py
```

- Người dùng có trong Train: SVD dự đoán trên sản phẩm có trong catalog và loại sản phẩm người đó đã đánh giá.
- Người dùng chưa có trong Train: dùng Popularity Baseline.
- Khu vực khám phá dùng tên “Sản phẩm ít lượt đánh giá”, không gọi đó là sản phẩm mới ra mắt vì dataset hiện tại không cung cấp trường ngày ra mắt đáng tin cậy.
- Thời gian tạo danh sách gợi ý SVD được đo và hiển thị trong ứng dụng.

Để thử chức năng cá nhân hóa, có thể lấy User ID từ `sample_user_ids.txt`. Để thử chức năng User Cold-Start, nhập một User ID không xuất hiện trong Trainset.

## 6. Kiểm thử

Cài đặt các thư viện trong `requirements.txt`, sau đó chạy tại thư mục dự án:

```powershell
pytest -q
```

Các kiểm thử hiện tập trung vào những hàm xử lý dữ liệu và metric cốt lõi trong `tests/`; chúng chưa thay thế kiểm thử end-to-end, kiểm thử tải hoặc kiểm thử bảo mật cho toàn bộ ứng dụng.

## 7. Giới hạn của sản phẩm

- KNN huấn luyện trên tối đa 70.000 tương tác do chi phí RAM của ma trận similarity item-item; không kết luận KNN và SVD công bằng tuyệt đối về lượng dữ liệu Train.
- User Cold-Start đã có fallback Popularity. Product Cold-Start thực sự bằng metadata/content-based chưa được hiện thực; khu vực khám phá chỉ giới thiệu sản phẩm có ít đánh giá trong Train.
- Dataset là review/rating, không có lịch sử mua hàng, click hoặc ngày phát hành sản phẩm. Không được diễn giải `rating_count` là số lượt mua.
- Đây là prototype offline; chưa có database, cập nhật sở thích trực tuyến, API production, A/B testing hoặc số liệu chuyển đổi kinh doanh.
