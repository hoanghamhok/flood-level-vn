# Mức ngập đường phố

Web tìm xe trong ảnh và ước lượng mực nước tại từng xe. Ô tô có 5 mức (0–4). Xe máy có 3 mức (0 không ngập,
1 chỉ ngập lốp, 2 từ vành trở lên). Cùng một số mức có thể ứng với hai độ sâu khác nhau ở hai loại xe.
App từ chối kết luận khi điểm thấp, xe bị cắt khung hoặc phần dưới xe bị che.

**Bản thử nghiệm.** Không dùng kết quả để quyết định có đi qua đường ngập hay không. Mức 0 chỉ nói về chỗ chiếc xe
đang đứng, nơi khác trong ảnh vẫn có thể ngập.

| | Ô tô (5 mức) | Xe máy (3 mức) |
|---|---|---|
| Đoán đúng trên tập test | 78,8% của 505 ảnh | 42/48 xe, cả 6 lỗi đều báo thấp một mức |
| Tập val | | 123/148 xe, macro-F1 0,727 (khoảng tin cậy 95%: 0,59–0,81) |
| Nguồn nhãn | Bộ STURM-FloodDepth | Do Claude gán, chưa có người duyệt |

- **Xe máy yếu nhất ở mức 1.** Khi nước chỉ ngập lốp, mô hình nhận ra 12/24 xe trên val và 7/11 xe trên test.
- **Ít ảnh Việt Nam.** Trên 31 xe đã được người duyệt, bản demo đưa ra 16 kết luận, đúng 15. [Xem kết quả theo loại xe](#kiểm-tra-trên-ảnh-việt-nam).
- Xe buýt và xe tải chỉ được vẽ khung, không có kết luận.

[Chi tiết đánh giá và giới hạn của phần xe máy](docs/TIEU_CHI_XE_MAY.md).

## Chạy web demo

Cần Python 3.12. Trên máy mới, tạo môi trường và tải mô hình (không cần PyTorch):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-serve.txt
.\.venv\Scripts\python.exe -m floodlevel.download
```

Lệnh cuối tải bộ phát hiện xe, mô hình ô tô và [mô hình xe máy từ GitHub Releases](https://github.com/hoanghamhok/flood-level-vn/releases/tag/motorbike-v1)
(tổng khoảng 816 MB). Nếu đã có hai file đầu, lệnh chỉ tải thêm 668 MB cho xe máy. Muốn dùng riêng ô tô,
thêm `--car-only` để chỉ tải khoảng 150 MB.

Nếu mất kết nối, chạy lại lệnh để tải tiếp. Lệnh kiểm tra SHA-256 và giữ nguyên các file đã có, kể cả
mô hình bạn tự huấn luyện. Sau khi tải xong, khởi động hoặc khởi động lại web:

```powershell
.\.venv\Scripts\python.exe -m uvicorn floodlevel.server:app --port 8000
```

Mở <http://localhost:8000>. Tài liệu API ở <http://localhost:8000/docs>.

Mã xe trên ảnh (ví dụ `#3`) trùng với mã trong bảng kết quả của ảnh đó. Với từng loại xe được hỗ trợ,
phần tóm tắt cho biết xe nào có mức cao nhất trong số xe có kết luận. Ở ảnh mẫu thứ hai, mức 0
chỉ áp dụng cho xe máy sát lề. Xe tải giữa đường nằm trong số xe chưa có kết luận.

Kiểm tra trường `supported` ở [GET /health](http://localhost:8000/health). Nếu chỉ thấy ô tô, kiểm tra
`models/motorbike_fp32.onnx` và mã SHA-256 trong `models/motorbike.json`. Nếu file ONNX khác bản phát hành,
hãy đổi tên file đó để giữ bản cũ rồi chạy lại lệnh tải và khởi động lại web.

`POST /predict` trả về `levels` với mức cao nhất được chấp nhận **riêng theo từng loại xe**. Ví dụ
`{"ô tô": 1, "xe máy": 2}`. Loại xe không có kết luận sẽ vắng mặt trong `levels`. Trường `level` ở gốc chỉ
dành cho ô tô và có thể là `null` ngay cả khi `status` là `ok` nếu chỉ xe máy có kết luận. Với từng xe, chỉ
hiển thị mức khi `accepted` là `true`. Loại chưa hỗ trợ có `level` và `confidence` bằng `null`, `probs` rỗng.

Bằng Docker:

```powershell
docker build -t flood-level .
docker run --rm -p 8000:8000 flood-level
```

## Kiểm tra trên ảnh Việt Nam

Bản demo xử lý 15 ảnh gốc ở Hà Nội và TP.HCM qua `POST /predict`. Có 12 ảnh nhận được ít nhất một
kết luận. Trong 61 xe phát hiện được, có 31 xe đã được người duyệt nhãn để đối chiếu.

| Loại xe | Đã duyệt | Có kết luận | Đúng | Sai | Điểm thấp | Bị che hoặc cắt |
|---|---:|---:|---:|---:|---:|---:|
| Ô tô | 13 | 7 | 7 | 0 | 4 | 2 |
| Xe máy | 18 | 9 | 8 | 1 | 8 | 1 |
| Tổng | 31 | 16 | 15 | 1 | 12 | 3 |

Xe máy bị báo sai ở mức 2 trong khi người duyệt chọn mức 1. Một kết luận khác thuộc về xe chưa có
nhãn duyệt nên được tính riêng. Mẫu nhỏ và chỉ một phần xe có nhãn, chưa đủ để suy ra độ chính xác
trên đường phố Việt Nam.

Để tạo lại [báo cáo](reports/external.json) và [kết quả từng xe](reports/external_predictions.csv),
cài `requirements.txt`, chạy `python -m floodlevel.download` rồi `python -m floodlevel.external`.
Lệnh tự khởi động API trong tiến trình đánh giá. Nếu thiếu mô hình xe máy, báo cáo ghi nhận
xe máy phát hiện được là chưa hỗ trợ. Xem [cách ghép khung và tính kết quả](docs/HUONG_DAN_GAN_NHAN.md#ảnh-việt-nam-đang-có).

## Huấn luyện lại mô hình ô tô

Cần Python 3.12 và nên có GPU NVIDIA.

1. `pip install -r requirements.txt`
2. `python -m floodlevel.download --train --car-only` để tải dữ liệu từ [Zenodo](https://zenodo.org/records/14833532) và các mô hình ô tô (khoảng 430 MB). Bỏ `--car-only` nếu muốn tải cả mô hình xe máy (tổng khoảng 1,1 GB).
3. Chạy lần lượt:

```powershell
python -m floodlevel.prepare
python -m floodlevel.baseline
python -m floodlevel.sweep
python -m floodlevel.report
python -m floodlevel.evaluate TEN_MO_HINH
python -m floodlevel.export TEN_MO_HINH
python -m floodlevel.external
pytest -q
```

Xem các lần train bằng MLflow: `pip install mlflow`, rồi `mlflow ui --backend-store-uri sqlite:///mlflow.db`.

## Xuất lại mô hình xe máy

Lần huấn luyện thứ hai đã chấm test một lần. Không chấm lại tập này. Trên máy có dữ liệu huấn luyện,
`models/motorbike.pt` và [báo cáo tương ứng](reports/motorbike.json), chạy `python -m floodlevel.export_motorbike`
để xuất lại ONNX. Lệnh kiểm tra mã SHA-256, kết quả val và test rồi đối chiếu PyTorch với ONNX bằng ảnh train.
Xem [quy trình và tiêu chí](docs/TIEU_CHI_XE_MAY.md) trước khi chuẩn bị một đợt huấn luyện mới.

## Cấu trúc

| File | Việc |
|---|---|
| `floodlevel/download.py` | Tải mô hình và dữ liệu, có kiểm tra file hỏng |
| `floodlevel/prepare.py` | Kiểm tra ảnh, tìm ảnh trùng, chia tập không rò rỉ |
| `floodlevel/augment.py`, `models.py`, `train.py`, `sweep.py` | Tăng cường dữ liệu, mô hình, train, loạt thí nghiệm |
| `floodlevel/baseline.py` | Mốc so sánh HOG + SVM bằng OpenCV |
| `floodlevel/evaluate.py`, `metrics.py`, `report.py` | Chấm điểm, hiệu chỉnh độ tin cậy, Grad-CAM, biểu đồ |
| `floodlevel/export.py` | ONNX, INT8, đo tốc độ |
| `floodlevel/pipeline.py`, `server.py`, `web/` | YOLOX + phân mức ngập, API, giao diện |
| `floodlevel/video.py` | Theo dõi ô tô trong video |
| `floodlevel/external.py`, `data/external/` | Ảnh ngập ở Việt Nam |
| `floodlevel/review.py`, `web/review.html` | Trang duyệt nhãn: `python -m floodlevel.review`, mở <http://localhost:8001> |
| `floodlevel/collect.py` | Gom ảnh xe máy ngập từ Wikimedia Commons: `python -m floodlevel.collect` |
| `floodlevel/openverse.py` | Gom ảnh xe máy ngập từ Flickr qua Openverse, tự dừng khi hết lượt hoặc đủ 100 MB |
| `floodlevel/commons.py` | Rà các thể loại lũ lụt trên Wikimedia, dò xe máy trên ảnh nhỏ trước khi tải ảnh lớn |
| `floodlevel/mehr.py` | Gom ảnh lũ của hãng tin Mehr (Iran), tối đa 100 MB mỗi đợt |
| `floodlevel/events.py` | Xếp ảnh cùng một trận ngập vào cùng một tập |
| `floodlevel/motorbike.py` | Train và chấm mô hình xe máy 3 mức |
| `floodlevel/export_motorbike.py` | Xuất 6 mạng thành một mô hình ONNX nhận ảnh cả xe và phần bánh |
| `floodlevel/label_curve.py` | Đo xem thêm nhãn thì điểm tăng bao nhiêu |
| `docs/HOI_THOAI.md` | Ghi lại quá trình làm và cách làm tiếp ở máy khác |
| `docs/HUONG_DAN_GAN_NHAN.md` | Cách gán nhãn ảnh xe máy |
| `docs/TIEU_CHI_XE_MAY.md` | Tiêu chí, dữ liệu và kết quả của mô hình xe máy |

## Nguồn và giấy phép

- Dữ liệu: Notarangelo, N. (2025), [STURM-FloodDepth Flooded Cars](https://doi.org/10.5281/zenodo.14833532), CC BY 4.0.
- Phát hiện xe: [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX), Apache-2.0.
- Ảnh train xe máy: Wikimedia Commons (CC0, CC BY, CC BY-SA, phạm vi công cộng) và [Mehr News](https://en.mehrnews.com) (CC BY 4.0). Ảnh, nhãn và nguồn từng
  ảnh nằm trong `data/motorbike/` trên máy huấn luyện, không đưa lên repo.
- Ảnh Việt Nam: Wikimedia Commons, giấy phép từng ảnh trong `data/external/sources.csv`, xem [CREDITS](data/external/CREDITS.md).
