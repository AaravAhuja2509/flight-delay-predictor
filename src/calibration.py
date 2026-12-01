"""Probability calibration and evaluation helpers.

A model can rank flights well (high AUC) and still show the wrong numbers: if delays were more
common in the training years than now, a "30%" might really mean 22%. Calibration is a small
monotonic correction fitted on the most recent months, so a displayed 30% means about 30 in 100
such flights really arrive 15+ minutes late. It never changes the ranking, so AUC is unaffected.

Stored as plain numbers (no pickled classes) so the app can apply it with numpy alone.
"""
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, precision_recall_curve, roc_auc_score

EPS = 1e-6


def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def fit(p, y, method: str) -> dict:
    """method: 'none', 'platt' (2 numbers on the log-odds) or 'isotonic' (a step curve)."""
    if method == "none":
        return {"method": "none"}
    if method == "platt":
        lr = LogisticRegression(C=1e6).fit(_logit(p).reshape(-1, 1), y)
        return {"method": "platt", "a": float(lr.coef_[0, 0]), "b": float(lr.intercept_[0])}
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(p, y)
    return {"method": "isotonic", "x": iso.X_thresholds_.tolist(), "y": iso.y_thresholds_.tolist()}


def apply(p, cal: dict | None):
    p = np.asarray(p, dtype=float)
    if not cal or cal["method"] == "none":
        return p
    if cal["method"] == "platt":
        return 1 / (1 + np.exp(-(cal["a"] * _logit(p) + cal["b"])))
    return np.interp(p, cal["x"], cal["y"])


def ece(y, p, bins: int = 20) -> float:
    """Expected calibration error: average gap between predicted and actual delay rate (equal-count bins)."""
    y, p = np.asarray(y), np.asarray(p)
    order = np.argsort(p)
    gaps = [abs(p[i].mean() - y[i].mean()) * len(i) for i in np.array_split(order, bins) if len(i)]
    return float(sum(gaps) / len(p))


def reliability(y, p, bins: int = 10):
    """(mean predicted, actual rate, count) per equal-count bin, for plots."""
    y, p = np.asarray(y), np.asarray(p)
    order = np.argsort(p)
    return [(float(p[i].mean()), float(y[i].mean()), int(len(i))) for i in np.array_split(order, bins) if len(i)]


def best_threshold(y, p) -> float:
    """Threshold with the best F1 (balance of precision and recall) for the 'likely delayed' label."""
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-9, None)
    return float(thr[np.argmax(f1)])


def metrics(y, p, thr: float | None = None) -> dict:
    y, p = np.asarray(y), np.asarray(p)
    out = {"n": int(len(y)), "delay_rate": round(float(y.mean()), 4), "mean_predicted": round(float(p.mean()), 4),
           "roc_auc": round(float(roc_auc_score(y, p)), 4), "pr_auc": round(float(average_precision_score(y, p)), 4),
           "brier": round(float(brier_score_loss(y, p)), 4), "ece": round(ece(y, p), 4)}
    if thr is not None:
        pred = p >= thr
        tp = int((pred & (y == 1)).sum())
        out.update({"threshold": round(float(thr), 4),
                    "precision": round(tp / max(int(pred.sum()), 1), 4),
                    "recall": round(tp / max(int((y == 1).sum()), 1), 4),
                    "accuracy": round(float((pred == (y == 1)).mean()), 4),
                    "accuracy_if_always_on_time": round(float(1 - y.mean()), 4)})
    return out
