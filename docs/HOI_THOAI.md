# Ghi lại hội thoại và cách làm tiếp

Cập nhật ngày 25/12/2026. Đây là bản tóm tắt có cấu trúc, không phải chép nguyên văn.

**Làm tiếp ở máy khác:** clone repo, mở Claude Code trong thư mục dự án rồi nhắn:

> Đọc docs/HOI_THOAI.md rồi làm tiếp từ mục "Việc tiếp theo".

## 1. Đang ở đâu

- App tìm xe trong ảnh, ước lượng nước dâng tới đâu trên thân **ô tô** (mức 0–4), và từ chối trả lời khi không chắc.
- **Chưa dùng được cho xe máy.** App vẽ khung xe máy nhưng không dùng để kết luận.
- Dự án chưa xong. Đang chuẩn bị mở rộng sang xe máy.

## 2. Hội thoại đã đi qua những gì

1. **Chọn đề tài.** Người dùng muốn một dự án computer vision ứng dụng thực tế, phân loại ảnh, tự train lần đầu. Nhận diện tiền Việt bị bỏ vì trùng ứng dụng Cash Reader. Chốt đề tài mức ngập đường phố vì hợp Việt Nam và ít trùng.
2. **Làm từ đầu đến cuối.** Yêu cầu là làm trọn dự án, báo cáo lại, và phủ phần lớn kỹ năng trong tin tuyển dụng computer vision.
3. **Dữ liệu.** Dùng 3.367 ảnh ô tô ngập từ Zenodo. Cách chia có sẵn để 65% ảnh test trùng nguồn với train, nên đã chia lại theo nguồn ảnh.
4. **Train.** 12 lần chạy với 3 mạng. ConvNeXt-Tiny với softmax tốt nhất trên val.
5. **Đưa vào sử dụng.** ONNX, YOLOX-s có sẵn để tìm xe, API và web tiếng Việt, theo dõi xe trong video.
6. **Sửa lỗi quan trọng.** Xe bị cắt ở mép ảnh hoặc bị che phần gầm từng làm app báo nhầm mức 4. Giờ các xe đó không được dùng để kết luận.
7. **Đưa lên GitHub.** Repo công khai, commit theo từng phần, lời nhắn tiếng Anh. Báo cáo tổng kết được gỡ khỏi repo vì dự án chưa xong.
8. **Duyệt nhãn.** Làm trang duyệt chạy trên máy. Người dùng đã duyệt đủ 31 xe trong 15 ảnh Hà Nội và TP.HCM.
9. **Hỏi "ít nhãn thế thì sao đảm bảo mô hình đúng".** Đã đo bằng cách train lại với ít ảnh hơn, xem mục 3.

## 3. Kết quả chính

| Trên 505 ảnh test | HOG + SVM | ConvNeXt-Tiny |
|---|---|---|
| Macro-F1 | 0,537 | **0,788** |
| Độ chính xác | 54,9% | **78,8%** |

Khi đủ chắc để trả lời (64% số ảnh test), mô hình đúng khoảng 90%.

**Ảnh Việt Nam, theo nhãn đã duyệt.** Số lượng quá nhỏ để kết luận chắc chắn.

| | Mô hình đúng | Nếu luôn đoán "mức 1" |
|---|---|---|
| Ô tô | 11/13 | 9/13 |
| Xe máy | 9/18 | 11/18 |

**Cần bao nhiêu nhãn** (đo trên ô tô, tập val, trung bình 3 lần):

| Số ảnh train | Macro-F1 | Đúng, 5 mức | Đúng, gộp 3 mức |
|---|---|---|---|
| 120 | 0,42 | 48% | 65% |
| 238 | 0,52 | 55% | 69% |
| 591 | 0,64 | 66% | 78% |
| 1.179 | 0,72 | 73% | 83% |
| 2.358 | 0,77 | 78% | chưa đo |

![Số nhãn và điểm](../reports/figures/label_curve.png)

## 4. Việc tiếp theo

1. **Cần người dùng chọn:** xe máy dùng 3 mức hay 5 mức. Đề xuất 3 mức: không ngập, chỉ ngập lốp, từ vành trở lên. Nhãn 5 mức đã duyệt tự chuyển được (mức 2, 3, 4 gộp thành một). Ô tô vẫn giữ 5 mức.
2. Gom ảnh xe máy ngập, chỉ dùng ảnh được phép và ghi nguồn. Mục tiêu khoảng 800 xe: 600 để train, 200 để kiểm tra. Có thể cần khoảng 650 ảnh, hơn 200 MB. Chưa biết có đủ ảnh hay không.
3. Gán nhãn nháp, người dùng duyệt trên trang duyệt, theo đợt khoảng 200 xe. Sau mỗi đợt đo lại, điểm ngừng tăng thì dừng.
4. Train đầu ra riêng cho xe máy, bắt đầu từ mô hình ô tô. Ảnh cùng nơi, cùng trận ngập phải nằm trong cùng một tập.
5. Sau đó: tự train phần tìm xe, segmentation vùng nước, thử video ngập thật, build Docker, đăng file mô hình lên Releases.

## 5. Quy ước đã thống nhất

- Trả lời người dùng bằng tiếng Việt, giải thích dễ hiểu cho người mới. Lời nhắn commit bằng tiếng Anh.
- Người dùng có lúc dùng mạng di động: báo dung lượng và hỏi trước khi tải gì nặng.
- Chưa đưa báo cáo tổng kết `reports/BAO_CAO.md` lên GitHub.
- App không bao giờ nói đường an toàn. Không chắc thì phải nói không chắc.
- Không tự sửa nhãn người dùng đã duyệt. Thấy lạ thì hỏi.
- Chọn mô hình bằng val, không dùng tập test để chọn.

## 6. Chuẩn bị máy mới

```powershell
git clone https://github.com/hoanghamhok/flood-level-vn.git
cd flood-level-vn
py -3.12 -m venv .venv
```

Rồi cài thư viện, chọn **một** trong hai:

| Muốn làm | Lệnh | Dung lượng tải |
|---|---|---|
| Chỉ chạy web và trang duyệt | `.\.venv\Scripts\python.exe -m pip install -r requirements-serve.txt` | Ước chừng 100–200 MB |
| Train, chấm điểm (cần GPU NVIDIA) | `.\.venv\Scripts\python.exe -m pip install -r requirements.txt` | Vài GB, nên dùng Wi-Fi |

**Những file không có trong repo.** Nên chép từ máy cũ bằng USB, đặt đúng đường dẫn:

| File | Dung lượng | Cần cho |
|---|---|---|
| `models/flood_fp32.onnx` | 111 MB | Web demo |
| `models/yolox_s.onnx` | 36 MB | Web demo |
| `data/external/images/` | 5 MB | Trang duyệt nhãn, chấm ảnh Việt Nam |
| `models/convnext_tiny-softmax-split-s0.pt` | 111 MB | Train tiếp cho xe máy |
| `data/raw/` | 168 MB | Train lại; sau đó chạy `python -m floodlevel.prepare` |
| `reports/BAO_CAO.md` | rất nhỏ | Báo cáo tổng kết |

Không chép `.venv`: nó nặng 4,9 GB và không dùng được ở máy khác.

Không có USB thì xem mục "Làm lại từ đầu" trong [README](../README.md). Riêng ảnh Việt Nam phải tải lại từng ảnh theo cột `page` trong `data/external/sources.csv`, ở bản rộng 1.280 điểm ảnh (riêng `Ha_Noi_flood_OctNov2008.jpg` là 768 × 1.024) để khớp tọa độ khung xe.

Kiểm tra máy mới đã ổn (cần bản cài đầy đủ):

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Đủ file mô hình thì 24 test qua. Thiếu thì nhóm test API tự bỏ qua.

## 7. Lệnh hay dùng

| Việc | Lệnh (sau `.\.venv\Scripts\python.exe -m`) |
|---|---|
| Web demo, cổng 8000 | `uvicorn floodlevel.server:app --port 8000` |
| Trang duyệt nhãn, cổng 8001 | `floodlevel.review` |
| Chấm lại ảnh Việt Nam | `floodlevel.external` |
| Đo số nhãn cần thiết | `floodlevel.label_curve` |
