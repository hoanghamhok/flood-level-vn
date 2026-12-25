# Báo cáo: ước lượng mức ngập đường phố từ ảnh

Ngày 25/12/2026. Mọi con số lấy từ các file trong `reports/`.

## 1. Tóm tắt

- App nhận một ảnh, tìm các xe, ước lượng nước dâng tới đâu trên thân **ô tô** theo 5 mức, rồi đưa lời khuyên.
- Trên 505 ảnh test mô hình chưa từng thấy, macro-F1 đạt **0,788**. Cách làm cổ điển HOG + SVM đạt 0,537.
- 98% dự đoán đúng hoặc chỉ lệch một mức.
- App chỉ trả lời khi đủ chắc: trả lời 64% số ảnh test, đúng 90% trong số đó.
- **Chưa dùng được cho xe máy.** Trên 18 xe máy ở Việt Nam, mô hình chỉ đúng 7. App vì vậy không kết luận dựa trên xe máy.

Macro-F1 là điểm trung bình của 5 mức, mỗi mức quan trọng như nhau; 1,0 là hoàn hảo.

## 2. Năm mức ngập

| Mức | Nước tới đâu trên ô tô |
|---|---|
| 0 | Không ngập |
| 1 | Chạm phần dưới lốp |
| 2 | Ngập phần lớn bánh |
| 3 | Tới nắp ca-pô |
| 4 | Tới cửa kính hoặc cao hơn |

Mô tả này mình suy ra khi xem ảnh, không phải định nghĩa chính thức của tác giả bộ dữ liệu.

## 3. Đã làm gì và làm thế nào

### Bước 1. Dữ liệu

- Dùng bộ [STURM-FloodDepth Flooded Cars](https://zenodo.org/records/14833532) (CC BY 4.0): 3.367 ảnh ô tô đã gán nhãn.
- **Phát hiện dữ liệu bị rò rỉ.** Trong cách chia có sẵn, 65% ảnh test được cắt từ cùng ảnh gốc với ảnh train. Mô hình có thể nhớ khung cảnh thay vì học mực nước.
- Mình chia lại: ảnh cùng nguồn hoặc gần giống nhau luôn nằm chung một tập. Kết quả là 2.358 ảnh train, 504 val, 505 test.

| EfficientNet-B0 | Macro-F1 |
|---|---|
| Val, cách chia có sẵn (2 lần chạy) | 0,818 |
| Val, cách chia sạch (3 lần chạy) | 0,749 |
| Test có sẵn, phần trùng nguồn với train (223 ảnh) | 0,769 |
| Test có sẵn, phần không trùng (117 ảnh) | 0,679 |

Rò rỉ làm điểm trông cao hơn khoảng 0,07 đến 0,09. Các nhóm ảnh có thể khó dễ khác nhau, nên đây là ước lượng, không phải con số chính xác.

### Bước 2. Mốc so sánh

HOG + màu + SVM bằng OpenCV và scikit-learn, không dùng deep learning. Có mốc này mới biết deep learning giúp được bao nhiêu.

### Bước 3. Train

Dùng transfer learning: lấy mạng đã học từ ImageNet rồi dạy tiếp bằng ảnh ngập. Đã chạy 12 thí nghiệm, mỗi lần 15 vòng, 2 đến 7 phút trên RTX 3050 4 GB.

![So sánh mô hình](figures/model_comparison.png)

- **ConvNeXt-Tiny** tốt nhất trên val: 0,772 trung bình 3 lần chạy.
- Mình đoán đầu ra "có thứ tự" sẽ hợp hơn vì các mức ngập có thứ tự. **Kết quả ngược lại:** nó kém softmax ở cả ba mạng. Mỗi mạng mới thử một lần với đầu ra này.
- Mô hình được chọn bằng val. Tập test không tham gia việc chọn.

### Bước 4. Đánh giá

![Ma trận nhầm lẫn](figures/confusion_matrix.png)

| Trên 505 ảnh test | HOG + SVM | ConvNeXt-Tiny |
|---|---|---|
| Macro-F1 | 0,537 | **0,788** (khoảng tin cậy 95%: 0,723 đến 0,833) |
| Độ chính xác | 54,9% | **78,8%** |
| Lệch trung bình | 0,62 mức | **0,23 mức** |
| Ngập từ mức 2 nhưng báo thấp hơn mức 2 | 12,5% | **8,2%** |

- **Ưu tiên an toàn:** app tính việc báo thấp hơn thực tế nặng gấp đôi báo cao. Tỷ lệ bỏ sót ở dòng cuối giảm tiếp từ 8,2% xuống 5,0%.
- **Ảnh xấu:** với ảnh tối, mờ, mưa, nén mạnh hoặc độ phân giải thấp (giả lập), điểm còn 0,730 đến 0,770. Mưa ảnh hưởng nhiều nhất.
- **Yếu nhất:** mức 1 (F1 0,69) và mức 3 (F1 0,70), hay nhầm với mức liền kề.

Grad-CAM tô sáng vùng mô hình chú ý. Ở các ảnh đoán đúng mức 0 đến 2, vùng sáng thường nằm quanh bánh xe và mép nước.

![Ảnh đoán đúng](figures/correct.png)

Các lỗi nặng thường rơi vào ảnh mờ, ảnh đêm, ảnh không thấy bánh xe.

![Lỗi nặng nhất](figures/errors.png)

### Bước 5. Thử trên ảnh Việt Nam

15 ảnh ngập ở Hà Nội và TP.HCM từ Wikimedia Commons, 31 xe:

| Loại xe | Đúng | Lệch tối đa một mức |
|---|---|---|
| Ô tô | 11/13 | 13/13 |
| Xe máy | 7/18 | 14/18 |

**Nhãn này do Claude gán nháp và chưa có người kiểm tra**, số ảnh cũng quá ít. Chỉ nên coi là tín hiệu. Sau khi thấy kết quả, mình đã sửa app để không kết luận từ xe máy, xe buýt và xe tải.

Chạy cả hệ thống trên 15 ảnh đó: 6 ảnh có kết luận, 5 ảnh app báo không đủ chắc, 4 ảnh không có ô tô. Trong 6 kết luận có **một lần báo thấp**: ảnh đường Nguyễn Trãi, app báo mức 0 còn nhãn nháp là mức 1.

### Bước 6. Đưa vào sử dụng

- **Xuất ONNX:** kết quả khớp bản PyTorch. Phân loại một xe mất khoảng 39 ms trên CPU.
- **Nén INT8:** nhỏ hơn 4 lần nhưng không nhanh hơn trên máy này và giảm 0,023 điểm F1, nên không dùng.
- **Tìm xe:** YOLOX-s có sẵn, chưa train thêm. Phần giải mã kết quả và NMS được viết riêng.
- **Web và API:** FastAPI kèm trang tiếng Việt. Một ảnh có 7 xe mất khoảng 0,4 đến 0,5 giây. App không lưu ảnh.
- **Lỗi tìm thấy khi thử video:** một xe buýt bị cắt ở mép ảnh và bị xe khác che gầm từng khiến app báo nhầm mức 4, trong khi đường chỉ ngập mức 1. Giờ app bỏ qua xe bị cắt hoặc bị che phần dưới.
- **Video:** theo dõi xe bằng IoU và lấy trung bình 10 lần thấy gần nhất.

## 4. Đã kiểm tra gì

- 20 test tự động đều qua; kiểm tra mã bằng ruff không có lỗi.
- Đã thử web ở cỡ máy tính và điện thoại: ảnh có ô tô, ảnh chỉ có xe máy, file không phải ảnh.
- Bản chạy demo hoạt động trong môi trường Python sạch, không cần PyTorch.
- CI trên GitHub chạy qua. Nhóm test API được bỏ qua ở đó vì repo không chứa file mô hình.
- **Chưa kiểm tra:** `Dockerfile` chưa build vì Docker trên máy đang tắt; video mới thử bằng clip ghép từ một ảnh, chưa thử video ngập thật.

## 5. So với yêu cầu tuyển dụng

Danh sách kỹ năng tổng hợp từ phần tóm tắt tìm kiếm của các tin [GLOBALTECH](https://itviec.com/it-jobs/ai-engineer-computer-vision-machine-learning-python-globaltech-4016), [MISA](https://www.topcv.vn/viec-lam/ai-engineer-computer-vision/1214711.html), [ICOMM](https://www.topcv.vn/viec-lam/ai-engineer-computer-vision/1275607.html), [AI+DI](https://itviec.com/viec-lam-it/ai-engineer-computer-vision-python-llm-ai-di-2812) và [CMC TS](https://bebee.com/vn/jobs/computer-vision-engineer-cmc-technology-solution-cmc-ts-ha-noi--fj-2451061717). Có tin có thể đã hết hạn.

| Kỹ năng | Mức | Ở đâu trong dự án |
|---|---|---|
| Python, PyTorch, CNN | Có | `train.py`, `models.py` |
| Phân loại ảnh, transfer learning | Có | 3 mạng, 12 thí nghiệm |
| Xử lý và làm sạch dữ liệu, augmentation | Có | `prepare.py`, `augment.py` |
| OpenCV, ML cổ điển | Có | `baseline.py` |
| Đánh giá, phân tích lỗi, Grad-CAM | Có | `evaluate.py` |
| Theo dõi thí nghiệm (MLflow) | Có | `mlflow.db` |
| ONNX, lượng tử hóa, đo tốc độ | Có | `export.py` |
| REST API, test tự động | Có | `server.py`, `tests/` |
| Object detection (YOLO) | Một phần | Dùng mô hình có sẵn, chưa tự train |
| Video, tracking | Một phần | `video.py`, chưa đo trên video thật |
| Git, GitHub Actions (CI) | Có | Commit theo từng phần, `ci.yml` |
| Docker | Một phần | Đã viết, chưa build |
| Segmentation, OCR | Chưa | |
| TensorRT, DeepStream, C++ | Chưa | |

## 6. Hạn chế

- Dữ liệu train là ảnh ô tô, nhiều ảnh có biển số Trung Quốc; chưa có ảnh Việt Nam.
- Ảnh không cho thấy hố ga, dòng chảy hay đoạn sâu hơn phía trước. **App không bao giờ kết luận đường an toàn.**
- Không có ô tô thấy rõ phần dưới trong ảnh thì app không trả lời được.
- Các điểm số ở bước 4 đo riêng phần phân loại trên ảnh đã cắt sẵn từng xe. Chưa đo cả hệ thống từ ảnh đường phố đến kết luận.
- Nhãn của bộ dữ liệu có chỗ mâu thuẫn: 4 cặp ảnh gần giống nhau nhưng khác nhãn.

## 7. Nên làm tiếp

1. Chụp hoặc thu thập ảnh xe máy ngập ở Việt Nam và gán nhãn theo [hướng dẫn](../docs/HUONG_DAN_GAN_NHAN.md). Đây là việc giúp app hợp Việt Nam nhất.
2. Tự train phần tìm xe để có trọn kỹ năng detection.
3. Thêm segmentation vùng nước.
4. Build thử Docker và đăng file mô hình ở mục Releases để người khác chạy được ngay.
