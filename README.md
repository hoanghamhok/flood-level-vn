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

**Lưu ý:** repo không chứa hai file mô hình `models/flood_fp32.onnx` (111 MB, quá giới hạn của GitHub) và
`models/yolox_s.onnx`. Nếu vừa clone về, hãy làm các bước ở mục "Làm lại từ đầu" trước khi chạy web hoặc Docker.

Bằng Docker:

```powershell
docker build -t flood-level .
docker run --rm -p 8000:8000 flood-level
```

## Làm lại từ đầu

Cần Python 3.12 và nên có GPU NVIDIA.

1. `pip install -r requirements.txt`
2. Tải `flooded_cars.zip`, `train.txt`, `val.txt`, `test.txt` từ [Zenodo](https://zenodo.org/records/14833532) vào `data/raw/`.
3. Tải [yolox_s.onnx](https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx) vào `models/`.
4. Chạy lần lượt:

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
| `floodlevel/prepare.py` | Kiểm tra ảnh, tìm ảnh trùng, chia tập không rò rỉ |
| `floodlevel/augment.py`, `models.py`, `train.py`, `sweep.py` | Tăng cường dữ liệu, mô hình, train, loạt thí nghiệm |
| `floodlevel/baseline.py` | Mốc so sánh HOG + SVM bằng OpenCV |
| `floodlevel/evaluate.py`, `metrics.py`, `report.py` | Chấm điểm, hiệu chỉnh độ tin cậy, Grad-CAM, biểu đồ |
| `floodlevel/export.py` | ONNX, INT8, đo tốc độ |
| `floodlevel/pipeline.py`, `server.py`, `web/` | YOLOX + phân mức ngập, API, giao diện |
| `floodlevel/video.py` | Theo dõi xe trong video |
| `floodlevel/external.py`, `data/external/` | Ảnh ngập ở Việt Nam |
| `floodlevel/review.py`, `web/review.html` | Trang duyệt nhãn: `python -m floodlevel.review`, mở <http://localhost:8001> |
| `floodlevel/label_curve.py` | Đo xem thêm nhãn thì điểm tăng bao nhiêu |
| `docs/HOI_THOAI.md` | Ghi lại quá trình làm và cách làm tiếp ở máy khác |
| `docs/HUONG_DAN_GAN_NHAN.md` | Cách gán nhãn ảnh xe máy |

## Nguồn và giấy phép

- Dữ liệu: Notarangelo, N. (2025), [STURM-FloodDepth Flooded Cars](https://doi.org/10.5281/zenodo.14833532), CC BY 4.0.
- Phát hiện xe: [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX), Apache-2.0.
- Ảnh Việt Nam: Wikimedia Commons, giấy phép từng ảnh trong `data/external/sources.csv`.
