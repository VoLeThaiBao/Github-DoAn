# Kế hoạch kiểm thử hệ thống

Điền cột “Kết quả thực tế” và “Pass/Fail” sau khi chạy ứng dụng. Không ghi Pass trước khi thực hiện.

| Mã | Dữ liệu/thao tác | Kết quả mong đợi | Kết quả thực tế | Pass/Fail |
|---|---|---|---|---|
| TC01 | Để trống User ID rồi nhấn Gợi ý | Hiện cảnh báo yêu cầu nhập ID |  |  |
| TC02 | Nhập User ID có trong Train | Chạy SVD, hiện danh sách Top-K |  |  |
| TC03 | Nhập User ID không có trong Train | Chuyển sang Popularity Baseline |  |  |
| TC04 | Chọn Top-K = 1 | Hiện tối đa 1 sản phẩm |  |  |
| TC05 | Chọn Top-K = 20 | Hiện tối đa 20 sản phẩm |  |  |
| TC06 | Chọn user đã đánh giá một vài sản phẩm | Các sản phẩm đã đánh giá trong Train không xuất hiện trong gợi ý cá nhân hóa |  |  |
| TC07 | Xóa/đổi tên model file rồi tải lại ứng dụng | Hiện thông báo không tải được mô hình, không giả vờ chạy SVD |  |  |
| TC08 | Xóa/đổi tên file danh mục sản phẩm | Hiện lỗi thiếu CSV, không dựng bảng dữ liệu giả |  |  |
| TC09 | Mở tab Tổng quan | Nhãn biểu đồ ghi rõ đây là rating trung bình theo sản phẩm; số lượt là số lượt đánh giá |  |  |
| TC10 | Mở khu vực khám phá | Tiêu đề là “Sản phẩm ít lượt đánh giá”, không gọi là sản phẩm mới ra mắt |  |  |

## Đo thời gian phản hồi

1. Chọn ít nhất 10 User ID khác nhau có trong Train.
2. Mỗi lần nhấn Gợi ý, ghi lại “Thời gian tạo gợi ý” hiển thị trong giao diện.
3. Nếu có thể, chạy lặp lại cùng user 2 lần để quan sát chênh lệch do cache/trình duyệt.
4. Báo cáo số lần đo, thời gian trung vị, nhỏ nhất và lớn nhất. Ghi rõ phép đo là thời gian chấm điểm danh mục trong prototype, không phải thời gian đáp ứng của website production.
