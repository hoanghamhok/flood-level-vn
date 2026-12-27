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

## Lần thử thứ hai: quy trình chốt trước khi train (26/12/2026)

Các ngưỡng đạt ở trên **giữ nguyên**. Chỉ đổi dữ liệu và cách train, viết ra trước khi có mô hình mới:

- **Val mới** chỉ gồm trận ngập chưa từng dùng ở tập nào. Val cũ đã bị xét một lần nên chuyển sang train. Test giữ nguyên
  danh sách ảnh và vẫn chưa được chấm.
- **Nhãn** lấy từ `claude_labels_2.csv`: Claude chấm lại 212 xe mà không nhìn nhãn cũ hay dự đoán của mô hình, gồm mọi xe
  mức 1, mọi ca không chắc, toàn bộ test và 40 xe ngẫu nhiên. Hai lượt khớp 90% trong 164 xe có mức ở cả hai lượt (kappa có
  trọng số 0,90; riêng test 96%). Xe lệch được chấm lần ba, lấy mức có 2 trong 3 lượt đồng ý, không có thì bỏ.
- **Cách cắt ảnh**: dùng hai cách cùng lúc, cả xe và chỉ phần bánh xe (bỏ 45% phía trên khung). Chọn bằng kiểm tra chéo trên
  252 xe của train cũ và val cũ, 2 seed: macro-F1 cả xe 0,67, phần bánh xe 0,68, gộp cả hai 0,70. Chênh lệch nhỏ, riêng việc
  đổi seed đã làm điểm lệch tới 0,035, nên chưa chắc cách gộp thực sự tốt hơn. Các điểm này không phải điểm val.
- **Chọn cấu hình** bằng kiểm tra chéo 5 phần theo trận ngập, chỉ trong train. Vẫn 4 cấu hình cũ. Val không dùng để chọn.
- **Mô hình được xét** là trung bình xác suất của 6 mô hình (2 cách cắt, mỗi cách seed 0, 1, 2), train trên toàn bộ train với cấu hình đó. Không
  chọn seed. Lần trước ba seed lệch nhau tới 0,10 nên lấy trung bình để bớt phụ thuộc may rủi.
- Chấm val mới **một lần**. Đạt thì commit rồi chạy test một lần. Không đạt thì dừng, không thử cấu hình khác trên val này.

### Bộ dữ liệu đã khóa cho lần thử thứ hai

| Tập | Mức 0 | Mức 1 | Mức 2 | Nhóm trận ngập |
|---|---|---|---|---|
| train | 124 | 69 | 65 | 78 |
| val | 107 | 24 | 17 | 40 (theo mức: 33 / 12 / 9) |
| test | 22 | 11 | 15 | 15, cùng danh sách ảnh như trước |

- SHA-256 (16 ký tự đầu): `labels.csv` 1b1074af26bf197a, `claude_labels_2.csv` 99d9e6e9e525c332, `splits.csv`
  ab46925fff348d4d, nội dung 351 ảnh 3fdad26979abbbee.
- Quy tắc chia, định trước khi train: mọi trận ngập mới không dính ảnh cũ đều vào val, không chọn lọc thêm. Trận dính train
  thì vào train, dính test thì bỏ. Các ảnh lũ Iran tháng 3 và 4/2019 của nhiều người chụp được gộp thành một nhóm.
- Ảnh mới lấy từ Wikimedia Commons và hãng tin Mehr (Iran, trang ghi CC BY 4.0). Vài ảnh Tasnim trên Commons còn chờ
  Commons kiểm tra giấy phép; ảnh chỉ dùng trên máy, không đưa lên repo.
- Mỗi xe mới được Claude xem hai lượt, lượt hai xáo trộn và không nhìn nhãn cũ. Ở 149 xe có mức ở cả hai lượt, hai lượt khớp
  hết; 9 xe lệch giữa có mức và không rõ được xem lần ba. Hai lượt đều do Claude chấm trong cùng một ngày, nên con số này
  chỉ cho thấy sự nhất quán, không chứng minh nhãn đúng. 4 xe cuối chỉ được xem lại bằng ảnh phóng to.

Điểm yếu của val này: phần lớn xe mức 1 và 2 chụp ở Iran, 15 trong 41 xe mức 1 và 2 từ một trận lũ năm 2019, và mức 0 chiếm
72%. Val thiếu cảnh Việt Nam bị ngập.

### Lần hai đạt tiêu chí trên val (27/12/2026)

Kiểm tra chéo 5 phần trên 258 xe thuộc 78 nhóm trận ngập của tập train. Mỗi phần dùng cả hai cách cắt với seed 0.

| Tốc độ học | Số vòng | Macro-F1 kiểm tra chéo |
|---|---:|---:|
| 0,00003 | 15 | 0,7092 |
| 0,00003 | 30 | 0,6879 |
| **0,0001** | **15** | **0,7130** |
| 0,0001 | 30 | 0,6700 |

Chốt ConvNeXt-Tiny, tốc độ học 0,0001, 15 vòng. Huấn luyện lại trên cả 258 xe, lấy trung bình xác suất của
6 mô hình (cả xe và phần bánh, mỗi cách dùng seed 0, 1, 2). File `models/motorbike.pt` chỉ lưu trên máy.
SHA-256 của file là `ba4f55aaebf81043d306bdd66ad1522b4a2b88550c2324ba8d70dee5e13b439e`.

Chấm một lần trên 148 xe trong 119 ảnh thuộc 40 nhóm trận ngập mới. Mô hình đoán đúng 123/148 xe (83,1%).

| Tiêu chí trên val | Kết quả | Đạt? |
|---|---|---|
| Đủ dữ liệu từng mức | 107 / 24 / 17 xe thuộc 33 / 12 / 9 nhóm | Có |
| Macro-F1 ít nhất 0,65 | 0,7275 | Có |
| Nhận ra ít nhất một nửa số xe ở mỗi mức | 97/107 (90,7%), 12/24 (50%), 14/17 (82,4%) | Có |
| Hơn mô hình ô tô gộp mức (0,5935) | Khoảng tin cậy 90% của chênh lệch từ +0,026 đến +0,230 | Có |
| Hơn cách luôn đoán mức 0 | Khoảng tin cậy 90% của chênh lệch từ +0,325 đến +0,529 | Có |

Mức 1 vừa đủ ngưỡng. Trong 24 xe chỉ ngập lốp, mô hình báo 8 xe không ngập và 4 xe ngập từ vành trở lên.
Cả 148 nhãn đều do Claude gán. Hai lần huấn luyện dùng hai tập val khác nhau nên không thể quy trực tiếp
chênh lệch điểm cho việc đổi cách huấn luyện.

Đây là cấu hình được chốt trước khi chạy test. Tất cả ngưỡng đánh giá giữ nguyên.

### Lần hai đạt tiêu chí trên test (27/12/2026)

Đã chốt cấu hình tại commit `ad319fd`, sau đó chấm test đúng một lần. Có 48 xe trong 37 ảnh thuộc 15 nhóm
trận ngập. Mô hình đoán đúng 42/48 xe (87,5%). Cả 48 nhãn test đều do Claude gán, chưa có người duyệt.

| Tiêu chí trên test | Kết quả | Đạt? |
|---|---|---|
| Đủ dữ liệu từng mức và số nhóm | 22 / 11 / 15 xe, mỗi mức có ít nhất 3 nhóm | Có |
| Macro-F1 ít nhất 0,65 | 0,8484 | Có |
| Nhận ra ít nhất một nửa số xe ở mỗi mức | 22/22 (100%), 7/11 (63,6%), 13/15 (86,7%) | Có |
| Hơn mô hình ô tô gộp mức (0,5227) | Khoảng tin cậy 90% của chênh lệch từ +0,228 đến +0,446 | Có |
| Hơn cách luôn đoán mức 0 | Khoảng tin cậy 90% của chênh lệch từ +0,537 đến +0,732 | Có |
| Macro-F1 không thấp hơn val quá 0,15 | Cao hơn val 0,121 | Có |

**Cả 6 lỗi đều báo thấp một mức.** Bốn xe chỉ ngập lốp bị báo không ngập. Hai xe ngập từ vành trở lên bị báo
chỉ ngập lốp. Kết quả này đo trên từng khung xe đã cắt sẵn, trước khi áp dụng điều kiện từ chối của web.

### Ảnh Việt Nam và bản demo

Trên 18 xe có người duyệt nhãn trong 9 ảnh Việt Nam, cả mô hình xe máy và mô hình ô tô gộp mức đều đúng
14/18 xe (macro-F1 0,800). Mẫu nhỏ này chưa cho thấy lợi thế của mô hình riêng ở Việt Nam.

Khi gửi 9 ảnh gốc qua `POST /predict`, 18 khung xe máy trùng khớp với khung đã duyệt. Web dùng ngưỡng 0,80
như với ô tô, đồng thời kiểm tra phần dưới xe có nhìn thấy không. Điểm xe máy là xác suất lớn nhất sau khi lấy
trung bình 6 mô hình, chưa hiệu chỉnh trên dữ liệu Việt Nam. Không điều chỉnh ngưỡng theo kết quả test.

| Kết quả từ API | Số xe |
|---|---:|
| Có kết luận đúng | 8 |
| Có kết luận sai (ngập lốp bị báo tới vành) | 1 |
| Điểm dưới 0,80, không kết luận | 8 |
| Bị che hoặc cắt khung, không kết luận | 1 |

Xem [kết quả đầy đủ](../reports/motorbike.json) và [đối chiếu ONNX với PyTorch](../reports/export_motorbike.json).
Để đánh giá các phiên bản sau cần một tập test mới, tách theo trận ngập, ưu tiên ảnh Việt Nam có người duyệt nhãn.

### Đối chiếu lại trước khi đưa vào main (27/12/2026)

Lần train bắt đầu tối 26/12 bị ngắt khi mới xong 2 trong 4 cấu hình, rồi được chạy lại từ đầu ngày 27/12. Hai cấu hình đầu
cho điểm kiểm tra chéo giống hệt ở cả hai lần. Kiểm tra lại độc lập cho kết quả:

- Train lại đúng cấu hình đã chốt cho ra trọng số trùng với `motorbike.pt` ở cả 6 mô hình (lệch dưới 0,0000005).
  Các mô hình này không được dùng để chọn hay chấm gì thêm.
- Nhãn, danh sách tập và 351 ảnh trùng mã với bản đã khóa trước khi train.
- Không có nhóm trận ngập nào nằm ở hai tập. So dHash 256 bit, kể cả ảnh lật ngang, không có cặp ảnh nào giữa train, val,
  test và `data/external` lệch từ 50 bit trở xuống.
- Tính lại val từ file mô hình cho đúng các số trong báo cáo. Test không được chạy lại.

Khoảng tin cậy 95% của macro-F1: val 0,59–0,81 (lấy mẫu lại theo trận ngập), test 0,72–0,95. Dự đoán từng xe trên test
không được lưu, nên khoảng của test chỉ lấy mẫu lại theo xe và có thể hẹp hơn thực tế. Hai khoảng chồng lên nhau, nên
điểm test cao hơn val không có nghĩa là mô hình tốt hơn mức val cho thấy.
