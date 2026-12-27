# Phát triển Flood Level VN

[Quay lại dự án](../README.md) · [Hướng dẫn duyệt nhãn](HUONG_DAN_GAN_NHAN.md) · [Quy trình xe máy](TIEU_CHI_XE_MAY.md)

## Kiểm tra bản FastAPI

Kích hoạt môi trường Python 3.12 và cài thư viện từ `requirements.txt`. Chạy từ thư mục gốc của repo.

```powershell
python -m floodlevel.download
python -m pytest -q
python -m ruff check .
python -m floodlevel.external
```

Lệnh cuối dùng `TestClient` để đưa 15 ảnh gốc vào `POST /predict` trong cùng tiến trình. Kết quả ghi vào
[báo cáo JSON](../reports/external.json) và [CSV theo xe](../reports/external_predictions.csv).
Nếu chỉ tải mô hình ô tô, xe máy phát hiện được sẽ được tính là chưa hỗ trợ.

## Dựng và kiểm thử bản web

Bản web dùng chung [giao diện](../web/index.html) với FastAPI. Khi đóng gói, trang chuyển sang chế độ
trình duyệt. [Web Worker](../web/inference.mjs) tải trọng số theo loại xe, kiểm tra SHA-256 rồi chạy
ONNX Runtime Web. Ảnh người dùng chỉ nằm trên thiết bị. Các nút ảnh mẫu đọc kết quả tính sẵn.

Để chỉ dựng bản web, cần Python 3.12, Node.js và Google Chrome. Chạy từ thư mục gốc trong môi trường Python đã kích hoạt.

```powershell
python -m pip install -r requirements-serve.txt onnx==1.24.0 playwright==1.66.1
python -m floodlevel.download
node --test tests/vision.test.mjs
python -m scripts.build_pages
python -m scripts.check_pages
python -m http.server 8080 --bind 127.0.0.1 --directory _site
```

Mở <http://127.0.0.1:8080/>. Dùng localhost hoặc HTTPS để trình duyệt kiểm tra mã file.
Bước `build_pages` lấy các mức tham chiếu từ mô hình FP32. Bước `check_pages` chạy Chrome, kiểm tra mức
tóm tắt của ba ảnh mẫu so với tham chiếu, lưu kết quả trình duyệt vào `samples/results.json`, kiểm tra
chọn ảnh riêng và tạo ảnh chụp giao diện. Thư mục `_site` không đưa vào Git.

## Phát hành demo

[Workflow Demo](../.github/workflows/pages.yml) chạy khi mã web, cấu hình mô hình hoặc quy trình đóng gói
thay đổi trên `main`. Có thể chạy thủ công từ GitHub Actions. Chỉ thư mục `_site` được phát hành lên GitHub Pages.
Nếu tên miền dùng chung của tài khoản phục vụ trang qua HTTP, trình duyệt chuyển sang bản HTTPS để có thể kiểm tra SHA-256.

[Demo HTTPS trên Sites](https://flood-level-vn.kh-ng-gian-l-9545.chatgpt.site/) dùng một Cloudflare Worker
được triển khai riêng. Đẩy lên `main` không tự cập nhật bản này. Để phát hành lại sau khi chạy `check_pages`, làm như sau.

1. Đối chiếu tên tệp và SHA-256 trong `_site/models.json` với [GitHub Release web-v1](https://github.com/hoanghamhok/flood-level-vn/releases/tag/web-v1). Nếu đổi mô hình hoặc ONNX Runtime Web, tạo tag mới dạng `web-v2` và tải lên tám tệp ONNX tương ứng, `ort-wasm-simd-threaded.wasm`, `onnxruntime-LICENSE` và `onnxruntime-ThirdPartyNotices.txt`.
2. Chạy `node scripts/pack_worker.mjs web-v1 /path/to/worker/index.js` với tag tương ứng và đường dẫn tới tệp đầu vào của Worker. [Mã đóng gói](../scripts/pack_worker.mjs) nhúng giao diện, mã JavaScript, cấu hình và ảnh mẫu. Worker chỉ nhận GET và HEAD, lấy các tệp lớn theo danh sách cố định từ GitHub Releases.
3. Triển khai bản Worker mới trên Sites. Mở URL HTTPS và thử cả nút ảnh mẫu lẫn việc chọn ảnh từ máy. Với `web/samples/saigon-3.jpg`, hai cách đều phải cho xe máy số 1 ở mức 2.

Khi đổi giao diện, dùng ảnh chụp mới từ `_site/preview.png` để cập nhật [ảnh minh họa trong README](assets/demo.png).

## Huấn luyện lại mô hình ô tô

Cần Python 3.12 và nên có GPU NVIDIA.

1. `pip install -r requirements.txt`
2. `python -m floodlevel.download --train --car-only` để tải dữ liệu từ [Zenodo](https://zenodo.org/records/14833532) và các mô hình ô tô (khoảng 430 MB). Bỏ `--car-only` nếu muốn tải cả mô hình xe máy (tổng khoảng 1,1 GB).
3. Chạy lần lượt các lệnh sau.

```powershell
python -m floodlevel.prepare
python -m floodlevel.baseline
python -m floodlevel.sweep
python -m floodlevel.report
python -m floodlevel.evaluate convnext_tiny-softmax-split-s0
python -m floodlevel.export convnext_tiny-softmax-split-s0
pytest -q
```

Xem các lần train bằng MLflow: `pip install mlflow`, rồi `mlflow ui --backend-store-uri sqlite:///mlflow.db`.

## Xuất lại mô hình xe máy

Lần huấn luyện thứ hai đã chấm test một lần. Không chấm lại tập này. Trên máy có dữ liệu huấn luyện,
`models/motorbike.pt` và [báo cáo tương ứng](../reports/motorbike.json), chạy `python -m floodlevel.export_motorbike`
để xuất lại ONNX. Lệnh kiểm tra mã SHA-256, kết quả val và test rồi đối chiếu PyTorch với ONNX bằng ảnh train.
Xem [quy trình và tiêu chí](TIEU_CHI_XE_MAY.md) trước khi chuẩn bị một đợt huấn luyện mới.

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
