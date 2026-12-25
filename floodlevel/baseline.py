"""Mốc so sánh không dùng deep learning: HOG + màu (OpenCV) + SVM."""
import json

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from .metrics import summarize
from .paths import INTERIM, REPORTS

HOG = cv2.HOGDescriptor((128, 128), (32, 32), (16, 16), (16, 16), 9)


def features(img: np.ndarray) -> np.ndarray:
    small = cv2.resize(img, (128, 128), interpolation=cv2.INTER_AREA)
    hog = HOG.compute(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)).ravel()
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    # Màu theo 4 dải ngang: nước thường nằm ở dải dưới.
    color = [cv2.calcHist([band], [c], None, [8], [0, 180 if c == 0 else 256]).ravel() / band[..., 0].size
             for band in np.array_split(hsv, 4) for c in range(3)]
    return np.concatenate([hog, *color]).astype(np.float32)


def main() -> None:
    df = pd.read_csv(INTERIM / "manifest.csv")
    images = np.load(INTERIM / "images_256.npy", mmap_mode="r")
    x = np.stack([features(np.asarray(im)) for im in images])
    tr = df.split == "train"
    search = GridSearchCV(make_pipeline(StandardScaler(), LinearSVC(class_weight="balanced", dual=True)),
                          {"linearsvc__C": [1e-4, 1e-3, 1e-2]}, scoring="f1_macro", cv=StratifiedGroupKFold(3))
    search.fit(x[tr], df.level[tr], groups=df.group[tr])
    result = {s: summarize(df.level[df.split == s], search.predict(x[df.split == s])) for s in ("val", "test")}
    result["params"] = search.best_params_
    (REPORTS / "baseline.json").write_text(json.dumps(result, indent=2), "utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
