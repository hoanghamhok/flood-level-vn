# Mức ngập đường phố

Chụp một đoạn đường ngập có xe, app tìm từng chiếc xe, ước lượng nước dâng tới đâu trên thân xe và đưa ra lời khuyên.
Khi không đủ chắc chắn, app từ chối trả lời.

**Trạng thái: đang phát triển.** App hiện chỉ đánh giá được ô tô, chưa dùng được cho xe máy. Đừng dùng kết quả để quyết
định một đoạn đường có an toàn hay không.

## Chạy web demo

```powershell
.\.venv\Scripts\python.exe -m uvicorn floodlevel.server:app --port 8000
```

Mở <http://localhost:8000>. Tài liệu API ở <http://localhost:8000/docs>.

Trên máy mới, chỉ để chạy demo: `pip install -r requirements-serve.txt` (không cần PyTorch).

File mô hình không nằm trong repo. Tải về một lần trước khi chạy web hoặc build Docker (khoảng 150 MB):

```powershell
python -m floodlevel.download
```

Bằng Docker:

```powershell
docker build -t flood-level .
docker run --rm -p 8000:8000 flood-level
```

## Làm lại từ đầu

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
| `floodlevel/video.py` | Theo dõi xe trong video |
| `floodlevel/external.py`, `data/external/` | Ảnh ngập ở Việt Nam |
| `floodlevel/review.py`, `web/review.html` | Trang duyệt nhãn: `python -m floodlevel.review`, mở <http://localhost:8001> |
| `floodlevel/collect.py` | Gom ảnh xe máy ngập từ Wikimedia Commons: `python -m floodlevel.collect` |
| `floodlevel/openverse.py` | Gom ảnh xe máy ngập từ Flickr qua Openverse, tự dừng khi hết lượt hoặc đủ 100 MB |
| `floodlevel/commons.py` | Rà các thể loại lũ lụt trên Wikimedia, dò xe máy trên ảnh nhỏ trước khi tải ảnh lớn |
| `floodlevel/events.py` | Xếp ảnh cùng một trận ngập vào cùng một tập |
| `floodlevel/motorbike.py` | Train và chấm mô hình xe máy 3 mức |
| `floodlevel/label_curve.py` | Đo xem thêm nhãn thì điểm tăng bao nhiêu |
| `docs/HOI_THOAI.md` | Ghi lại quá trình làm và cách làm tiếp ở máy khác |
| `docs/HUONG_DAN_GAN_NHAN.md` | Cách gán nhãn ảnh xe máy |

## Nguồn và giấy phép

- Dữ liệu: Notarangelo, N. (2025), [STURM-FloodDepth Flooded Cars](https://doi.org/10.5281/zenodo.14833532), CC BY 4.0.
- Phát hiện xe: [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX), Apache-2.0.
- Ảnh Việt Nam: Wikimedia Commons, giấy phép từng ảnh trong `data/external/sources.csv`, xem [CREDITS](data/external/CREDITS.md).
