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

## Bộ dữ liệu đã khóa trước khi train (26/12/2026)

Số xe dùng được theo mức 0/1/2, nhãn do Claude gán:

| Tập | Mức 0 | Mức 1 | Mức 2 | Số nhóm trận ngập theo mức |
|---|---|---|---|---|
| train | 92 | 62 | 43 | 37 / 19 / 15 |
| val | 20 | 11 | 15 | 9 / 9 / 11 |
| test | 23 | 10 | 15 | 9 / 9 / 4 |

- SHA-256 (16 ký tự đầu): `claude_labels.csv` 48baed274af9e67a, `splits.csv` 10b4a87cccb271b9.
- 131 xe chụp ở Philippines chỉ nằm trong train, vì gần như của một người. Bỏ các ảnh Philippines chụp cách ảnh test cũ
  không quá 14 ngày. Vài ảnh test cũ (hầu hết mức 0) vẫn cùng người chụp với train nhưng khác trận.
- Trận ngập mới có xe mức 1 hoặc 2 được chia cho val và test để cân số xe từng mức, làm trước khi train.
- Ảnh cũ giữ nguyên tập. Trận lụt Malaysia tháng 12/2021 có ảnh ở cả train và test, khác thị trấn.
- Lụt Sumatra cuối tháng 11/2025 có ảnh ở cả train (Aceh Tamiang) và val (Padang Pariaman), khác tỉnh.

## Kết quả trên val (26/12/2026): không đạt

Cấu hình có trung bình cao nhất: tốc độ học 1e-4, 15 vòng (0,664; ba seed 0,642 / 0,623 / 0,728). Xét seed 0 như đã chốt:

| Tiêu chí | Kết quả | Đạt? |
|---|---|---|
| Đủ dữ liệu | 20 / 11 / 15 xe | Có |
| macro-F1 ít nhất 0,65 | 0,642 | **Không** |
| Mức nào cũng nhận ra ít nhất một nửa | 80% / **36%** / 73% | **Không** |
| Hơn mô hình ô tô (0,460) | chênh 0,07 đến 0,30 | Có |
| Hơn cách luôn đoán mức 0 | chênh 0,31 đến 0,55 | Có |

Vì vậy chưa chạy test, chưa nối vào app. Seed 2 có điểm cao hơn nhưng không được chọn sau khi đã thấy điểm.

Mô hình không lần nào nhầm giữa mức 0 và mức 2. Lỗi tập trung ở mức 1: 6 trong 11 xe mức 1 bị đoán thành mức 0. Val này đã
dùng để xét một lần, nên đợt sau cần thêm trận ngập mới vào val trước khi train lại.

Nhãn cũng là một nghi vấn: 9 trong 11 xe mức 1 của val là ca khó, Claude ghi không chắc khi gán. Trên val, mô hình sai 9 trong
16 ca khó và 6 trong 30 ca còn lại. Nên có người duyệt các ca `hard` trước khi train lại.
