# Flood Level VN

[![Kiểm thử](https://github.com/hoanghamhok/flood-level-vn/actions/workflows/ci.yml/badge.svg)](https://github.com/hoanghamhok/flood-level-vn/actions/workflows/ci.yml)
[![Triển khai](https://github.com/hoanghamhok/flood-level-vn/actions/workflows/pages.yml/badge.svg)](https://github.com/hoanghamhok/flood-level-vn/actions/workflows/pages.yml)

**[Mở demo trực tuyến](https://flood-level-vn.kh-ng-gian-l-9545.chatgpt.site/)** · [Kết quả trên ảnh Việt Nam](#kiểm-tra-trên-ảnh-việt-nam) · [Chạy trên máy](#chạy-trên-máy) · [Huấn luyện và xuất ONNX](docs/PHAT_TRIEN.md)

Từ một ảnh đường phố, Flood Level VN tìm ô tô và xe máy, đánh số từng xe rồi ước lượng nước ngập đến đâu trên bánh và thân xe. Khi bánh xe bị che, khung hình bị cắt hoặc điểm mô hình thấp, ứng dụng có thể từ chối kết luận.

[![Bản demo với xe máy đi qua đoạn ngập ở TP.HCM, mức 2 tại xe số 1](docs/assets/demo.png)](https://flood-level-vn.kh-ng-gian-l-9545.chatgpt.site/)

*Ảnh mẫu “Street flood in Saigon” của Bem photography, [CC BY 2.0](web/samples/CREDITS.md).*

> **Thử ảnh “Xe máy sát lề”.** Xe máy ở mép đường được xếp mức 0 trong khi xe tải giữa đường đang đi qua nước ngập. Mỗi mức chỉ mô tả vị trí của một xe. Không dùng kết quả để quyết định đi qua vùng ngập.

## Dùng thử

- **Ba ảnh mẫu** có kết quả tính sẵn bằng mô hình của bản web. Bạn có thể chuyển ảnh ngay mà không cần tải trọng số.
- **Ảnh của bạn** được xử lý ngay trong trình duyệt bằng ONNX Runtime Web và WebAssembly. Ứng dụng không gửi ảnh tới máy chủ. Lần đầu có thể tải tới khoảng 425 MB nếu ảnh có cả ô tô và xe máy. Nên dùng máy tính và Wi-Fi.
- **Bản FastAPI** chạy các mô hình FP32 trên CPU, có API cho ứng dụng khác và là bản dùng để lập báo cáo đánh giá. Cả hai bản nhận ảnh tối đa 10 MB và 40 triệu điểm ảnh.

## Từ ảnh đến kết quả

```mermaid
flowchart TD
    A["Ảnh đường phố"] --> B["YOLOX-s phát hiện xe và loại khung trùng"]
    B --> C["Ô tô · ConvNeXt-Tiny"]
    B --> D["Xe máy · 3 mạng xem cả xe, 3 mạng xem phần bánh"]
    B --> E["Xe tải, xe buýt · Chỉ vẽ khung"]
    C --> F["Hiệu chỉnh xác suất · Thang 0–4"]
    D --> G["Trung bình xác suất · Thang 0–2"]
    F --> H{"Thấy phần dưới xe và điểm ≥ 0,80?"}
    G --> H
    H -->|Có| I["Hiển thị mức tại từng xe"]
    H -->|Không| J["Ghi lý do chưa kết luận"]
```

Ô tô có 5 mức, từ chưa thấy nước ngập lốp đến nước chạm cửa kính. Xe máy có 3 mức, từ chưa ngập lốp (0), ngập lốp nhưng chưa tới vành (1), đến nước chạm vành hoặc cao hơn (2). [Hai thang đo](docs/HUONG_DAN_GAN_NHAN.md) không quy đổi trực tiếp sang centimet.

Mã số trên ảnh khớp với từng dòng trong bảng. Khi nhiều xe cùng loại có kết luận, phần tóm tắt ghi rõ xe có mức cao nhất. [Quy trình Python](floodlevel/pipeline.py) và [xử lý ảnh trên trình duyệt](web/vision.mjs) dùng cùng quy tắc từ chối.

## Kiểm tra trên ảnh Việt Nam

Trong 15 ảnh gốc chụp tại Hà Nội và TP.HCM, API trả về ít nhất một kết luận ở **12 ảnh**. Trong 61 xe phát hiện được, 31 xe có nhãn người duyệt để đối chiếu.

| Loại xe | Đã duyệt | Có kết luận | Đúng | Sai | Điểm thấp | Bị che hoặc cắt |
|---|---:|---:|---:|---:|---:|---:|
| Ô tô | 13 | 7 | 7 | 0 | 4 | 2 |
| Xe máy | 18 | 9 | 8 | 1 | 8 | 1 |
| **Tổng** | **31** | **16** | **15** | **1** | **12** | **3** |

Hệ thống đưa ra kết luận cho **16/31 xe đã duyệt**. Trong số đó, 15 kết luận đúng. Xe máy bị báo sai ở mức 2 trong khi người duyệt chọn mức 1. Một kết luận khác thuộc về xe chưa có nhãn duyệt nên được tính riêng. Mẫu nhỏ và chỉ một phần xe có nhãn, chưa đủ để suy ra độ chính xác trên đường phố Việt Nam.

[Báo cáo API](reports/external.json) · [Kết quả từng xe](reports/external_predictions.csv) · [Cách ghép khung và tính điểm](docs/HUONG_DAN_GAN_NHAN.md#ảnh-việt-nam-đang-có)

## Thí nghiệm và lựa chọn mô hình

Các số dưới đây đo **bộ phân loại trên ảnh đã cắt theo xe** trước khi áp dụng điều kiện từ chối của web.

| Mô hình | Tập kiểm tra | Độ chính xác | Macro-F1 |
|---|---|---:|---:|
| [Ô tô · HOG + SVM](reports/baseline.json) | 505 ảnh STURM-FloodDepth | 54,9% | 0,537 |
| [Ô tô · ConvNeXt-Tiny](reports/evaluation.json) | Cùng 505 ảnh, chọn lớp có xác suất cao nhất | 78,8% | 0,788 |
| [Xe máy · 6 mạng ConvNeXt-Tiny](reports/motorbike.json) | 48 xe trong 37 ảnh, nhãn do AI gán | 87,5% | 0,848 |

- **Tách dữ liệu theo nguồn.** Với cách chia ban đầu, 65% ảnh test ô tô có cùng nguồn với ảnh train. Dự án gom ảnh cùng nguồn và ảnh gần trùng trước khi chia lại 3.367 ảnh thành 2.358 ảnh train, 504 ảnh validation và 505 ảnh test. [Kiểm tra dữ liệu](reports/data_summary.json).
- **So sánh mô hình ô tô.** Sau [12 lần huấn luyện](reports/runs.csv), ConvNeXt-Tiny với softmax đạt Macro-F1 trung bình cao nhất trên tập validation của cách chia mới. Bản CPU giữ FP32 vì [thử nghiệm INT8](reports/export.json) không giảm thời gian xử lý và làm giảm Macro-F1.
- **Kiểm tra sai số xe máy.** Mô hình nhận ra 12/24 xe chỉ ngập lốp trên validation và 7/11 trên test. Cả 6 lỗi trên test đều báo thấp một mức. Nhãn test do Claude gán, chưa có người duyệt. [Tiêu chí và giới hạn](docs/TIEU_CHI_XE_MAY.md).

<details>
<summary>Xem biểu đồ so sánh và các trường hợp dự đoán sai</summary>

![So sánh Macro-F1 trên tập validation ô tô](reports/figures/model_comparison.png)

[Ma trận nhầm lẫn](reports/figures/confusion_matrix.png) · [Ví dụ dự đoán sai](reports/figures/errors.png) · [Ảnh hưởng của lượng dữ liệu](reports/figures/label_curve.png)

</details>

## Chạy trên máy

Cần Python 3.12. Bản demo dùng CPU, không cần cài PyTorch. Chạy các lệnh sau trong PowerShell.

```powershell
git clone https://github.com/hoanghamhok/flood-level-vn.git
cd flood-level-vn
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-serve.txt
.\.venv\Scripts\python.exe -m floodlevel.download
.\.venv\Scripts\python.exe -m uvicorn floodlevel.server:app --port 8000
```

Mở [web demo](http://localhost:8000), [trạng thái mô hình](http://localhost:8000/health) hoặc [tài liệu API](http://localhost:8000/docs). Trên Linux và macOS, tạo môi trường với `python3.12 -m venv .venv` và dùng `.venv/bin/python`.

Lần đầu tải khoảng 816 MB, gồm YOLOX-s, mô hình ô tô và [mô hình xe máy](https://github.com/hoanghamhok/flood-level-vn/releases/tag/motorbike-v1). Dùng `--car-only` nếu chỉ cần ô tô (khoảng 150 MB). Lệnh hỗ trợ tải tiếp, kiểm tra SHA-256 và giữ nguyên file đã có.

<details>
<summary>Gọi API, chạy Docker và kiểm tra khi thiếu mô hình</summary>

```powershell
curl.exe -F "file=@web/samples/saigon-3.jpg" http://localhost:8000/predict
```

Với đầy đủ mô hình, phản hồi rút gọn cho ảnh này là

```json
{"status": "ok", "level": null, "levels": {"xe máy": 2}}
```

`levels` chứa mức cao nhất được chấp nhận riêng cho mỗi loại xe. Trường `level` ở gốc dành cho ô tô. Trong `vehicles`, chỉ hiển thị mức khi `accepted` là `true`. Xe chưa hỗ trợ có `level` và `confidence` bằng `null`.

Nếu `supported` tại `/health` chỉ có ô tô, đối chiếu file `models/motorbike_fp32.onnx` với mã SHA-256 trong `models/motorbike.json`. Đổi tên bản cũ nếu cần giữ lại, chạy lại lệnh tải rồi khởi động lại web.

Docker dùng các file mô hình trên máy. Sau khi tải mô hình, chạy

```powershell
docker build -t flood-level .
docker run --rm -p 8000:8000 flood-level
```

</details>

## Kiểm thử và triển khai

- [CI](.github/workflows/ci.yml) chạy Ruff và pytest. Các test cần trọng số sẽ tự bỏ qua khi chưa tải mô hình.
- [GitHub Actions](.github/workflows/pages.yml) đóng gói bản web, chạy thử trong Chrome rồi phát hành lên GitHub Pages. Trước khi phát hành, mức tóm tắt của từng loại xe trên cả ba ảnh mẫu phải khớp với bản Python.
- [Demo HTTPS](https://flood-level-vn.kh-ng-gian-l-9545.chatgpt.site/) được triển khai riêng trên Sites từ cùng bản dựng. Trình duyệt tải mô hình từ [bản phát hành web-v1](https://github.com/hoanghamhok/flood-level-vn/releases/tag/web-v1) qua máy chủ demo và kiểm tra SHA-256 trước khi chạy.
- Bản web lưu trọng số lớn ở FP16, chuyển về FP32 khi tính và chạy lần lượt sáu mạng xe máy. Giải mã ảnh, nội suy và làm tròn có thể làm thay đổi số khung xe và điểm từng xe. Kết quả trên ba ảnh mẫu không thay thế đánh giá trên dữ liệu độc lập.

[Xem cách huấn luyện, chạy lại đánh giá và cấu trúc mã nguồn](docs/PHAT_TRIEN.md).

## Nguồn và giấy phép

- Dữ liệu ô tô lấy từ [STURM-FloodDepth Flooded Cars](https://doi.org/10.5281/zenodo.14833532) của Notarangelo, N. (2025), CC BY 4.0.
- Bộ phát hiện xe dùng [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX), Apache-2.0.
- Ảnh huấn luyện xe máy lấy từ Wikimedia Commons (CC0, CC BY, CC BY-SA, phạm vi công cộng) và [Mehr News](https://en.mehrnews.com) (CC BY 4.0). Ảnh, nhãn và nguồn từng ảnh nằm trong `data/motorbike/` trên máy huấn luyện, không đưa lên repo.
- Ảnh Việt Nam lấy từ Wikimedia Commons. Xem [tác giả và giấy phép](data/external/CREDITS.md) hoặc [danh sách nguồn](data/external/sources.csv).
