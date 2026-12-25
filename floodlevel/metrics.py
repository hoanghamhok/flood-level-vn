"""Chỉ số cho bài toán phân mức có thứ tự, chú trọng lỗi báo THẤP hơn thực tế."""
import numpy as np
from sklearn.metrics import cohen_kappa_score, f1_score


def expected_calibration_error(conf, correct, bins: int = 10) -> float:
    conf, correct = np.asarray(conf), np.asarray(correct, dtype=float)
    which = np.clip((conf * bins).astype(int), 0, bins - 1)
    return float(sum(abs(correct[which == b].mean() - conf[which == b].mean()) * (which == b).mean()
                     for b in range(bins) if (which == b).any()))


def summarize(y, pred, prob=None, classes: int = 5) -> dict:
    y, pred = np.asarray(y), np.asarray(pred)
    out = dict(
        n=len(y),
        accuracy=float((y == pred).mean()),
        macro_f1=float(f1_score(y, pred, average="macro", labels=range(classes), zero_division=0)),
        mae=float(np.abs(y - pred).mean()),
        qwk=float(cohen_kappa_score(y, pred, weights="quadratic", labels=range(classes))),
        within_one=float((np.abs(y - pred) <= 1).mean()),
        under_rate=float((pred < y).mean()),
        severe_under_rate=float((pred <= y - 2).mean()),
        # Ngập nguy hiểm (mức >= 2) nhưng mô hình nói mức 0-1.
        missed_danger=float((pred[y >= 2] < 2).mean()) if (y >= 2).any() else 0.0,
    )
    if prob is not None:
        prob = np.asarray(prob)
        out["ece"] = expected_calibration_error(prob.max(1), prob.argmax(1) == y)
    return out


def group_bootstrap(y, pred, groups, metric, n: int = 1000, seed: int = 0) -> tuple[float, float]:
    """Khoảng tin cậy 95%, lấy mẫu lại theo ảnh gốc vì ảnh cắt chung gốc không độc lập."""
    y, pred, groups = map(np.asarray, (y, pred, groups))
    rng = np.random.default_rng(seed)
    members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    vals = []
    for _ in range(n):
        idx = np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])
        vals.append(metric(y[idx], pred[idx]))
    return tuple(float(v) for v in np.percentile(vals, [2.5, 97.5]))
