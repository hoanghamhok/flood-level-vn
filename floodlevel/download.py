"""Tải các file không nằm trong repo, chỉ dùng thư viện có sẵn của Python.

python -m floodlevel.download             web demo ô tô và xe máy (khoảng 816 MB)
python -m floodlevel.download --car-only  chỉ tải cho ô tô (khoảng 150 MB)
python -m floodlevel.download --train     thêm mô hình và dữ liệu để train ô tô (tổng khoảng 1,1 GB)

File đã có và đúng thì bỏ qua. Mạng đứt giữa chừng thì chạy lại, phần đã tải được giữ nguyên.
"""
import argparse
import hashlib
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Nhánh model-files chứa file lớn bằng Git LFS, tách khỏi main để clone vẫn nhẹ.
MODEL_FILES = "https://media.githubusercontent.com/media/hoanghamhok/flood-level-vn/model-files"
MOTORBIKE_RELEASE = "https://github.com/hoanghamhok/flood-level-vn/releases/download/motorbike-v1"
YOLOX = "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0"
ZENODO = "https://zenodo.org/records/14833532/files"
# (đường dẫn trong dự án, địa chỉ tải, SHA-256)
CAR_DEMO = [
    ("models/flood_fp32.onnx", f"{MODEL_FILES}/flood_fp32.onnx",
     "792294813f1bad201d1331d371f9796355fa94fec2076dad8c72fb8ef43d4494"),
    ("models/yolox_s.onnx", f"{YOLOX}/yolox_s.onnx",
     "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063"),
]
MOTORBIKE = (
    "models/motorbike_fp32.onnx", f"{MOTORBIKE_RELEASE}/motorbike_fp32.onnx",
    "7a88976d688ed3c3ed016019f451bbecbb2d78dae7323f1b4cf732249cc942c4",
)
TRAIN = [
    ("models/convnext_tiny-softmax-split-s0.pt", f"{MODEL_FILES}/convnext_tiny-softmax-split-s0.pt",
     "10d201e03365c37069f2f6582906993927fd4e8d7854b924e8ad84dd9c4684b9"),
    ("data/raw/flooded_cars.zip", f"{ZENODO}/flooded_cars.zip?download=1",
     "83bd37c7716db701d17a0a6484ff6c628768911906f34f181a39d59221bc3de7"),
    ("data/raw/train.txt", f"{ZENODO}/train.txt?download=1",
     "2a70d37e040276f10cc0118df48460a238ac3c8bcc7e132ee13abfb31d346759"),
    ("data/raw/val.txt", f"{ZENODO}/val.txt?download=1",
     "efefd2c08f7c654f58075c6812a6a02744106d680199474c2a0687e3cd917e4d"),
    ("data/raw/test.txt", f"{ZENODO}/test.txt?download=1",
     "d82789142106b31482c98f271b9b2fdb87e6761f7fc358a6647f7c496b299772"),
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def fetch(url: str, path: Path, digest: str, tries: int = 4) -> str:
    """Tải vào file .part, đúng mã SHA-256 mới đổi sang tên thật."""
    if path.exists():
        if sha256(path) == digest:
            return "đã có"
        # Có thể là file bạn tự train: không ghi đè.
        return "GIỮ NGUYÊN file đang có, khác bản trên mạng"
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    for attempt in range(tries):
        have = part.stat().st_size if part.exists() else 0
        req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                resumed = have and getattr(r, "status", 200) == 206
                with part.open("ab" if resumed else "wb") as f:
                    while block := r.read(1 << 18):
                        f.write(block)
        except urllib.error.HTTPError as e:
            if e.code == 416:  # phần đã tải không khớp với file trên máy chủ
                part.unlink()
            elif e.code == 404 or attempt == tries - 1:
                raise
        except OSError:
            if attempt == tries - 1:
                raise
        else:
            if sha256(part) == digest:
                part.replace(path)
                return "đã tải"
        time.sleep(2 * attempt)
    # Kết nối có thể đóng sớm mà không báo lỗi; hết lượt mà vẫn sai mã thì bỏ phần hỏng.
    part.unlink(missing_ok=True)
    raise ValueError("file tải về không đúng mã kiểm tra")


def main() -> int:
    p = argparse.ArgumentParser(description="Tải mô hình ô tô và xe máy cho web demo.")
    p.add_argument("--car-only", action="store_true", help="bỏ qua mô hình xe máy (668 MB)")
    p.add_argument("--train", action="store_true", help="tải thêm mô hình và dữ liệu để train ô tô")
    args = p.parse_args()
    files = CAR_DEMO.copy()
    if not args.car_only:
        files.append(MOTORBIKE)
    if args.train:
        files.extend(TRAIN)
    failed = 0
    for name, url, digest in files:
        print(f"{name} ... ", end="", flush=True)
        try:
            print(fetch(url, ROOT / name, digest))
        except (OSError, ValueError) as e:
            failed += 1
            print(f"LỖI: {e}")
    print("Có file chưa tải được, hãy chạy lại lệnh này." if failed else "Xong.")
    return failed


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
