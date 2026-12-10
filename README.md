# Hệ thống hỗ trợ gợi ý sản phẩm TMĐT

## 1. Dữ liệu đầu vào

Đặt hai tệp dữ liệu đầy đủ cạnh `train_recommender.py`:

- `reviews.json.gz`
- `meta_Electronics.json.gz`

Pipeline chỉ đọc hai tên tệp trên. Các tệp JSON rút gọn dùng để minh họa không được sử dụng trong quá trình huấn luyện chính thức.

Dữ liệu cần ở dạng JSON Lines nén gzip, mỗi dòng là một JSON object. Reviews cần có `reviewerID`, `asin`, `overall`, `unixReviewTime`. Metadata cần có `asin`, `title`; `brand` và `categories` được đọc bổ sung nếu có.

## 2. Môi trường

Khuyến nghị Python 3.12 và môi trường ảo riêng. Trong PowerShell tại thư mục dự án:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Nếu máy đã có môi trường Surprise hoạt động, có thể cài các thư viện còn thiếu trong môi trường đó thay vì tạo mới.

## 3. Huấn luyện và đánh giá

```powershell
python train_recommender.py
```

Notebook `1_EDA.ipynb` cũng có thể khởi chạy cùng pipeline bằng cách chạy cell cuối.

Pipeline thực hiện:

1. Đọc reviews theo dòng, chỉ giữ User_ID, Item_ID, Rating và Timestamp.
2. Kiểm tra trường bắt buộc, rating 1–5 và loại bản ghi trùng hoàn toàn.
3. Temporal Split toàn cục 80/20 theo `unixReviewTime`. Các bản ghi có cùng timestamp ở mốc chia được đưa cùng sang Test để bảo đảm `max(Train Timestamp) < min(Test Timestamp)`.
4. Popularity và SVD chỉ học từ Train.
5. GridSearchCV 3-Fold chỉ chạy trên Dataset Train. Test được giữ độc lập đến bước đánh giá.
6. KNN lấy tối đa 70.000 tương tác từ Train vì giới hạn RAM; KNN vẫn đánh giá trên cùng tập Test, cùng candidate sets với Baseline và SVD. Do số tương tác huấn luyện khác nhau, kết quả KNN vẫn cần được diễn giải thận trọng.
7. Top-K dùng relevance `Rating >= 4`, loại item đã được user đánh giá trong Train, lấy tối đa 500 negative candidates/user từ catalog Train, và dùng cùng candidate sets cho ba mô hình. Macro-averaging trên tối đa 300 users có ít nhất một relevant item phù hợp.

Grid nhỏ trong file `train_recommender.py` có 4 cấu hình SVD (50/100 factors và reg 0.02/0.05), 3 folds. Có thể giảm lưới nếu máy thiếu RAM hoặc thời gian.

## 4. Tệp đầu ra

Sau khi chạy thành công, pipeline tạo/cập nhật:

- `best_svd_model.joblib`: mô hình SVD mới.
- `best_svd_model.txt`: tham số và thông tin mô hình.
- `model_metadata.json`: split cutoff, số lượng dữ liệu, tham số và protocol đánh giá.
- `popular_items_with_meta.csv`: catalog Train ghép metadata.
- `model_comparison_metrics.csv`: kết quả RMSE, MAE, Precision@10, Recall@10, NDCG@10, HitRate@10.
- `eda_summary.txt`: thống kê và nhật ký tóm tắt thực nghiệm.

Không sử dụng số liệu trong CSV cũ nếu chưa chạy lại pipeline. `app.py` sẽ cảnh báo và ẩn bảng metric nếu chưa có metadata Temporal Split hợp lệ.

## 5. Chạy ứng dụng

Sau khi pipeline chạy thành công:

```powershell
streamlit run app.py
```

- Người dùng có trong Train: SVD dự đoán trên sản phẩm có trong catalog và loại sản phẩm người đó đã đánh giá.
- Người dùng chưa có trong Train: dùng Popularity Baseline.
- Khu vực khám phá dùng tên “Sản phẩm ít lượt đánh giá”, không gọi đó là sản phẩm mới ra mắt vì dataset hiện tại không cung cấp trường ngày ra mắt đáng tin cậy.
- Thời gian tạo danh sách gợi ý SVD được đo và hiển thị trong ứng dụng.

## 6. Kiểm thử helper

```powershell
pytest -q
```

## 7. Giới hạn cần nêu trong báo cáo

- KNN huấn luyện trên tối đa 70.000 tương tác do chi phí RAM của ma trận similarity item-item; không kết luận KNN và SVD công bằng tuyệt đối về lượng dữ liệu Train.
- User Cold-Start đã có fallback Popularity. Product Cold-Start thực sự bằng metadata/content-based chưa được hiện thực; khu vực khám phá chỉ giới thiệu sản phẩm có ít đánh giá trong Train.
- Dataset là review/rating, không có lịch sử mua hàng, click hoặc ngày phát hành sản phẩm. Không được diễn giải `rating_count` là số lượt mua.
- Đây là prototype offline; chưa có database, cập nhật sở thích trực tuyến, API production, A/B testing hoặc số liệu chuyển đổi kinh doanh.

## 8. Kết quả cũ

Thư mục `legacy_artifacts/` chỉ lưu bản sao model/CSV từ lần chạy Random Split trước đó để tham khảo. Các tệp này không được ứng dụng sử dụng và không được trích làm kết quả cuối. Sau khi huấn luyện lại, các artifact mới sẽ được tạo ở thư mục gốc.
