# Tiêu chí để bật tính năng xe máy

Viết ngày 26/12/2026, **trước khi train** trên bộ dữ liệu mới và trước khi biết điểm. Không được nới sau khi thấy điểm.
Không đạt thì app tiếp tục từ chối kết luận về xe máy.

Phần kiểm tra được viết trong hàm `gate` của `floodlevel/motorbike.py`, các ngưỡng nằm ở đầu file.

## Dữ liệu

- Ít nhất 100 xe máy trong tập train, có đủ 3 mức.
- Tập val và tập test: mỗi mức có ít nhất 10 xe, từ ít nhất 3 nhóm trận ngập khác nhau.
- Ảnh của một trận ngập chỉ nằm trong một tập. Tập của ảnh cũ giữ nguyên. Tập được cố định trước khi train.
- Ảnh trong `data/external` không dùng để train hay chọn mô hình.

## Điểm trên val

1. macro-F1 ít nhất 0,65.
2. Mức nào cũng nhận ra được ít nhất một nửa số xe của mức đó.
3. Hơn mô hình ô tô (5 mức gộp thành 3) và hơn cách luôn đoán mức hay gặp nhất trong tập train. "Hơn" nghĩa là cận dưới
   của khoảng tin cậy 90% cho phần chênh macro-F1 lớn hơn 0, tính bằng bootstrap theo nhóm trận ngập.

Được thử 4 cấu hình: tốc độ học 3e-5 hoặc 1e-4, train 15 hoặc 30 vòng, mỗi cấu hình 3 seed. Chọn cấu hình có macro-F1
trung bình cao nhất trên val, rồi dùng seed 0 của cấu hình đó để xét các điểm trên.

## Điểm trên test

Chỉ chạy một lần, sau khi đã commit cấu hình chốt. Phải đạt cả ba điểm ở trên, và macro-F1 không thấp hơn val quá 0,15.
Không chỉnh gì theo kết quả test.

## Giới hạn đã biết

- Nhãn do Claude gán khi xem ảnh, chưa có người duyệt. Điểm số là mức khớp với nhãn đó.
- Val vừa dùng để chọn cấu hình vừa dùng để xét đạt, nên điểm val hơi lạc quan. Vì vậy cần thêm tập test.
