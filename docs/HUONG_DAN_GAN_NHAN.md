# Hướng dẫn gán nhãn mức ngập

Nhãn dựa vào **bộ phận xe bị nước che**, không dựa vào số cm.

| Nhãn | Ô tô (đúng theo dữ liệu train) | Xe máy (3 mức, chốt ngày 25/12/2026) |
|---|---|---|
| 0 | Không có nước đọng | Không có nước đọng, đường chỉ ướt |
| 1 | Nước chạm phần dưới lốp | Chỉ ngập phần lốp, chưa tới vành |
| 2 | Ngập phần lớn bánh, tới gầm hoặc cản | Từ vành bánh trở lên, sâu hơn nữa cũng chọn mức này |
| 3 | Tới nắp ca-pô | Không dùng |
| 4 | Tới cửa kính hoặc cao hơn | Không dùng |
| bỏ | Không thấy bánh xe và mặt nước, ảnh quá mờ | Như ô tô |

Mô tả cho ô tô được suy ra khi xem ảnh trong bộ dữ liệu, không phải định nghĩa chính thức của tác giả.

**Hai cột không cùng độ sâu.** Mức 2 của ô tô thường sâu hơn mức 2 của xe máy, nên xe máy có mô hình riêng
(`floodlevel/motorbike.py`) và không được so mức của hai loại xe với nhau. Nhãn xe máy 5 mức cũ tự chuyển được: mức 2,
3, 4 gộp thành mức 2.

## Quy tắc

1. Có sóng hoặc nước bắn: lấy mực nước chung quanh xe, bỏ qua chỗ nước bắn.
2. Phân vân giữa hai mức: chọn mức cao hơn.
3. Không chắc: bỏ ảnh, đừng đoán.
4. Hai người gán độc lập 100 ảnh đầu, tính Cohen's kappa có trọng số. Dưới 0,7 thì sửa quy tắc rồi gán lại.
5. Ghi nơi chụp và ngày ngập. Ảnh cùng nơi, cùng trận ngập phải nằm trong cùng một tập.

## Ảnh xe máy mới gom

`python -m floodlevel.collect --limit 200` tải ảnh vào `data/motorbike/`, rồi duyệt bằng
`python -m floodlevel.review --folder data/motorbike`. Trang duyệt không hiện nhãn nháp của mô hình cho các xe này, để
người duyệt không bị ảnh hưởng. Nhãn người duyệt luôn được ưu tiên. Lần huấn luyện xe máy thứ hai dùng
nhãn Claude trong `claude_labels_2.csv` cho xe chưa có người duyệt, bỏ qua nhãn nháp của mô hình.

## Ảnh Việt Nam đang có

Tập ảnh ở Hà Nội và TP.HCM có 15 ảnh, trong đó 14 ảnh có tổng cộng 31 xe trong `data/external/labels.csv`.
Cột `level` là **nhãn nháp do Claude gán**,
cột `review` là nhãn một người đã duyệt (đủ 31 xe, 25/12/2026). Hai bên lệch nhau một mức ở 12 xe.

Để duyệt, chạy `python -m floodlevel.review` rồi mở <http://localhost:8001>. Lựa chọn được lưu ngay vào cột `review`;
nhãn nháp ở cột `level` được giữ nguyên để so sánh. Duyệt xong, chạy `python -m floodlevel.external` để chấm lại.

Lệnh gửi từng ảnh gốc, kể cả ảnh chưa có nhãn, tới `POST /predict` trên máy. Mỗi khung đã duyệt
chỉ ghép với một xe cùng loại trong cùng ảnh. Tỷ lệ diện tích giao trên diện tích hợp của hai khung
(IoU) phải từ 0,5 trở lên. Khi có nhiều cách ghép, ưu tiên ghép được nhiều xe nhất rồi chọn tổng IoU
cao nhất. Việc ghép độc lập với mức dự đoán và điểm mô hình.

- Chỉ các nhãn số ở cột `review` được dùng để chấm. Nhãn trống, `skip` và xe chưa được duyệt không tính vào điểm.
- Trong [file CSV](../reports/external_predictions.csv), `vehicle_id` là số xe trên giao diện, `level` là
  mức đã duyệt sau khi quy đổi thang đo, `pred` là mức hiển thị. Nếu API từ chối, `pred` để trống.
- [Báo cáo](../reports/external.json) tính `coverage` trên tất cả xe đã duyệt, kể cả xe không ghép được
  khung. `accuracy_when_answered` chỉ tính trên các xe đã duyệt có kết luận. Các xe chưa có kết luận
  được tách theo nguyên nhân gồm điểm thấp, bị che hoặc cắt, loại xe chưa hỗ trợ và không ghép được khung.
