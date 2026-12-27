# Ghi lại hội thoại và cách làm tiếp

Cập nhật ngày 27/12/2026. Đây là bản tóm tắt quá trình phát triển.

**Làm tiếp ở máy khác:** clone repo, mở Claude Code trong thư mục dự án rồi nhắn:

> Đọc docs/HOI_THOAI.md rồi làm tiếp từ mục "Việc tiếp theo".

## 1. Đang ở đâu

- App tìm xe trong ảnh, ước lượng nước dâng tới đâu trên thân **ô tô** (mức 0–4), và từ chối trả lời khi không chắc.
- Web đã hỗ trợ xe máy (mức 0–2) khi có `models/motorbike_fp32.onnx` và `models/motorbike.json` đúng phiên bản.
- Mô hình xe máy lần hai đạt val và test. Video vẫn chỉ theo dõi ô tô. Xem [kết quả](TIEU_CHI_XE_MAY.md).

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

**Ảnh Việt Nam qua web hiện tại.** Trên 31 xe đã duyệt, web kết luận cho 7/13 ô tô và 9/18 xe máy,
đúng 15 trong 16 kết luận. Xem [báo cáo trên ảnh gốc](../README.md#kiểm-tra-trên-ảnh-việt-nam).

**Kết quả cũ trên ảnh cắt sẵn với mô hình ô tô.** Số lượng quá nhỏ để kết luận chắc chắn.

| | Mô hình đúng | Nếu luôn đoán "mức 1" |
|---|---|---|
| Ô tô, 5 mức | 11/13 | 9/13 |
| Xe máy, 5 mức | 13/18 (trước khi sửa lỗi: 9/18) | 11/18 |
| Xe máy, gộp 3 mức | 14/18 | 11/18 |

Lỗi đã sửa: app thu nhỏ ảnh khác với lúc train (thẳng về 224 thay vì về 256 rồi 224), làm mô hình đoán khác đi, rõ nhất ở
xe nhỏ trong ảnh. Điểm trên 505 ảnh test không đổi vì phần chấm đó vốn đã dùng đúng cách.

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

**Cập nhật 27/12/2026.** Đã hoàn tất huấn luyện lần hai, chấm test một lần, xuất ONNX và tích hợp web.
Ưu tiên thu thập thêm ảnh ngập ở Việt Nam, nhất là xe chỉ ngập lốp. Cần có người duyệt nhãn và giữ riêng
các trận ngập mới để đánh giá. Không dùng lại val hoặc test đã chấm để chọn mô hình tiếp theo.

### Lịch sử các đợt đầu

**Đã chốt (25/12/2026):** xe máy dùng 3 mức: 0 không ngập, 1 chỉ ngập lốp, 2 từ vành trở lên. Ô tô giữ 5 mức.

1. Gom ảnh: `python -m floodlevel.collect --limit 200`. Chỉ lấy ảnh giấy phép mở trên Wikimedia Commons, có ghi nguồn.
   Mục tiêu khoảng 800 xe: 600 để train, 200 để kiểm tra. **Có thể không đủ:** mỗi từ khóa về Đông Nam Á chỉ có vài chục
   đến hơn một trăm ảnh, chưa lọc. Thiếu thì phải tự chụp hoặc tìm nguồn khác.
2. Người dùng duyệt nhãn: `python -m floodlevel.review --folder data/motorbike`.
3. Train và chấm trên val: `python -m floodlevel.motorbike`. Sau mỗi đợt đo lại, điểm ngừng tăng thì dừng gom.
4. Chốt mô hình rồi mới chạy `python -m floodlevel.motorbike --test`, một lần.
5. Nếu tốt hơn hẳn mô hình ô tô: xuất ONNX và nối vào app. Hai loại xe khác thang mức nên phải kết luận riêng.
6. Sau đó: tự train phần tìm xe, segmentation vùng nước, thử video ngập thật, build Docker.

Tập train, val, test chia theo tác giả ảnh. Tác giả có trong `data/external` bị loại khi gom, nên 18 xe máy Việt Nam vẫn là
tập kiểm tra độc lập.

**Đợt gom đầu (25/12/2026), dữ liệu chỉ nằm trên máy, không có trong repo:**

- 129 xe, tải khoảng 310 MB. Claude gán nhãn thay người dùng: mức 0 có 58 xe, mức 1 có 21, mức 2 có 25, bỏ 25. Nhãn nằm
  trong `data/motorbike/claude_labels.csv`, có 19 ca khó (`hard` = 1). **Chưa có người duyệt**; nhãn ở cột `review` luôn
  được ưu tiên hơn.
- Tập chia đã cố định trong `data/motorbike/splits.csv`, gộp các tác giả chụp cùng một trận ngập. Train 51 xe, val 15, test
  38; val không có xe mức 2. **Chưa đủ để chốt mô hình**, nên chưa train chính thức và chưa chạy `--test`. Gom thêm ảnh thì
  phải thêm dòng cho ảnh mới, và đừng chuyển ảnh test sang tập khác.
- Đo thử bằng kiểm tra chéo 5 phần theo nhóm trên 66 xe của train và val, 20 epoch, batch 16, 3 lần:

  | | Đúng | Macro-F1 |
  |---|---|---|
  | Luôn đoán mức 0 | 58% | 0,24 |
  | Mô hình ô tô gộp 3 mức | 65% | 0,50 |
  | Mô hình xe máy, trung bình | 70% | 0,61 |

  Chênh 3 xe trên 66 nên chưa kết luận được. Có dấu hiệu là train riêng có ích, nhất là để bớt đoán mức 1 thành mức 0.
- Wikimedia gần cạn với các từ khóa hiện có: khoảng 100 MB cuối chỉ thêm 2 xe. Thiếu nhất là xe mức 1 và mức 2.

**Đợt hai (26/12/2026): đã train, chưa đạt.** Tiêu chí, số liệu và kết quả nằm trong `docs/TIEU_CHI_XE_MAY.md`.

- Thêm 243 xe từ Wikimedia (131 xe Philippines), tổng 372 xe. Dùng được: train 197, val 46, test 48. Chưa có người duyệt.
- macro-F1 val 0,642 (cần 0,65), chỉ nhận ra 4 trong 11 xe mức 1. App vẫn từ chối kết luận về xe máy. Chưa chạy `--test`.
- Rà theo cây danh mục (`generator=categorymembers`) ra nhiều xe hơn tìm bằng từ khóa. Wikimedia chỉ cho 10 lượt gọi API mỗi
  phút khi User-Agent không có thông tin liên hệ.
- Việc nên làm trước: người dùng duyệt các xe mức 1 và các ca `hard`, rồi thêm ảnh mức 1 từ trận ngập mới.

## 5. Quy ước đã thống nhất

- Trả lời người dùng bằng tiếng Việt, giải thích dễ hiểu cho người mới. Lời nhắn commit bằng tiếng Anh.
- Người dùng có lúc dùng mạng di động: báo dung lượng và hỏi trước khi tải gì nặng.
- Chưa đưa báo cáo tổng kết `reports/BAO_CAO.md` lên GitHub.
- App không bao giờ nói đường an toàn. Không chắc thì phải nói không chắc.
- Không tự sửa nhãn người dùng đã duyệt. Thấy lạ thì hỏi.
- Từ lần hai, chọn cấu hình bằng kiểm tra chéo trong train. Chỉ chấm val và test một lần theo tiêu chí đã chốt.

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

**Tải file mô hình và dữ liệu**, không cần USB:

| Muốn làm | Lệnh | Dung lượng tải |
|---|---|---|
| Chạy web demo ô tô và xe máy | `.\.venv\Scripts\python.exe -m floodlevel.download` | Khoảng 816 MB |
| Chỉ chạy demo ô tô | `.\.venv\Scripts\python.exe -m floodlevel.download --car-only` | Khoảng 150 MB |
| Train ô tô | `.\.venv\Scripts\python.exe -m floodlevel.download --train --car-only`, rồi `.\.venv\Scripts\python.exe -m floodlevel.prepare` | Khoảng 430 MB |

Lệnh mặc định tải `models/motorbike_fp32.onnx` (668 MB) từ [GitHub Releases](https://github.com/hoanghamhok/flood-level-vn/releases/tag/motorbike-v1).
File cấu hình `models/motorbike.json` đã có trong repo. Chạy lại lệnh tải rồi khởi động lại web nếu nâng cấp từ bản chỉ có ô tô.
Ảnh Việt Nam đã nằm trong repo nên trang duyệt nhãn chạy được ngay. Riêng `reports/BAO_CAO.md` không công khai, cần thì
tự chép từ máy cũ.

Kiểm tra máy mới đã ổn (cần bản cài đầy đủ):

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Nếu thiếu mô hình ô tô hoặc bộ phát hiện xe, nhóm test API tự bỏ qua.

## 7. Lệnh hay dùng

| Việc | Lệnh (sau `.\.venv\Scripts\python.exe -m`) |
|---|---|
| Web demo, cổng 8000 | `uvicorn floodlevel.server:app --port 8000` |
| Trang duyệt nhãn, cổng 8001 | `floodlevel.review` |
| Gom ảnh xe máy | `floodlevel.collect --limit 200` |
| Gom thêm từ Flickr qua Openverse, tối đa 100 MB cộng dồn | `floodlevel.openverse` |
| Duyệt nhãn xe máy | `floodlevel.review --folder data/motorbike` |
| Xuất lại mô hình xe máy đã chốt | `floodlevel.export_motorbike` |
| Chấm lại ảnh Việt Nam | `floodlevel.external` |
| Đo số nhãn cần thiết | `floodlevel.label_curve` |
