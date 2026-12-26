# Mức ngập đường phố

Web tìm xe trong ảnh và ước lượng mực nước tại từng xe. Ô tô có 5 mức (0–4). Xe máy có 3 mức (0 không ngập,
1 chỉ ngập lốp, 2 từ vành trở lên). Cùng một số mức có thể ứng với hai độ sâu khác nhau ở hai loại xe.
App từ chối kết luận khi điểm thấp, xe bị cắt khung hoặc phần dưới xe bị che.

**Bản thử nghiệm.** Không dùng kết quả để quyết định đường có an toàn hay không. Trên 48 xe máy test do AI
gán nhãn, mô hình đúng 42 xe, cả 6 lỗi đều báo thấp một mức. Với 18 xe máy đã được người duyệt ở Việt Nam,
bản demo đưa ra kết luận cho 9 xe và đúng 8 xe. [Chi tiết đánh giá và giới hạn](docs/TIEU_CHI_XE_MAY.md).

## Chạy web demo

```powershell
.\.venv\Scripts\python.exe -m uvicorn floodlevel.server:app --port 8000
```

Mở <http://localhost:8000>. Tài liệu API ở <http://localhost:8000/docs>.

Trên máy mới, chỉ để chạy demo: `pip install -r requirements-serve.txt` (không cần PyTorch).

File mô hình không nằm trong repo. Lệnh sau tải bộ phát hiện xe và phân mức ô tô (khoảng 150 MB).

```powershell
python -m floodlevel.download
```

Để dùng thêm xe máy trên máy mới, chép `models/motorbike_fp32.onnx` (668 MB) từ máy đã huấn luyện,
giữ đúng file `models/motorbike.json` đi kèm rồi khởi động lại web. File ONNX xe máy chưa có trong lệnh tải.
Nếu thiếu file hoặc sai mã SHA-256, web chỉ đánh giá ô tô. Kiểm tra các loại xe đang hỗ trợ ở
[GET /health](http://localhost:8000/health).

`POST /predict` trả về `levels` với mức cao nhất được chấp nhận **riêng theo từng loại xe**. Ví dụ
`{"ô tô": 1, "xe máy": 2}`. Loại xe không có kết luận sẽ vắng mặt trong `levels`. Trường `level` ở gốc chỉ
dành cho ô tô và có thể là `null` ngay cả khi `status` là `ok` nếu chỉ xe máy có kết luận. Với từng xe, chỉ
hiển thị mức khi `accepted` là `true`. Loại chưa hỗ trợ có `level` và `confidence` bằng `null`, `probs` rỗng.

Bằng Docker:

```powershell
docker build -t flood-level .
docker run --rm -p 8000:8000 flood-level
```

## Huấn luyện lại mô hình ô tô

Cần Python 3.12 và nên có GPU NVIDIA.

1. `pip install -r requirements.txt`
2. `python -m floodlevel.download --train` để tải dữ liệu từ [Zenodo](https://zenodo.org/records/14833532) và các mô hình (khoảng 430 MB).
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
| `floodlevel/events.py` | Xếp ảnh cùng một trận ngập vào cùng một tập |
| `floodlevel/motorbike.py` | Train và chấm mô hình xe máy 3 mức |
| `floodlevel/export_motorbike.py` | Xuất 6 mạng thành một mô hình ONNX nhận ảnh cả xe và phần bánh |
| `floodlevel/label_curve.py` | Đo xem thêm nhãn thì điểm tăng bao nhiêu |
| `docs/HOI_THOAI.md` | Ghi lại quá trình làm và cách làm tiếp ở máy khác |
| `docs/HUONG_DAN_GAN_NHAN.md` | Cách gán nhãn ảnh xe máy |

## Nguồn và giấy phép

- Dữ liệu: Notarangelo, N. (2025), [STURM-FloodDepth Flooded Cars](https://doi.org/10.5281/zenodo.14833532), CC BY 4.0.
- Phát hiện xe: [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX), Apache-2.0.
- Ảnh Việt Nam: Wikimedia Commons, giấy phép từng ảnh trong `data/external/sources.csv`, xem [CREDITS](data/external/CREDITS.md).
