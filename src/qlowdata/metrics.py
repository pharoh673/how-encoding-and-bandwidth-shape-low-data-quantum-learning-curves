"""Performance metrics and the threshold rule."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def auc(y: np.ndarray, s: np.ndarray) -> float:
    """ROC AUC with labels in {-1,+1}; 0.5 for constant scores; NaN if scores are not finite."""
    y = np.asarray(y)
    s = np.asarray(s, float)
    if not np.all(np.isfinite(s)):
        return np.nan
    if np.unique(y).size < 2:
        return np.nan
    if np.ptp(s) == 0:
        return 0.5
    return float(roc_auc_score(y, s))


def balanced_accuracy(y: np.ndarray, pred: np.ndarray) -> float:
    y = np.asarray(y)
    pred = np.asarray(pred)
    pos, neg = y == 1, y == -1
    tpr = np.mean(pred[pos] == 1) if pos.any() else np.nan
    tnr = np.mean(pred[neg] == -1) if neg.any() else np.nan
    return float(0.5 * (tpr + tnr))


def best_ba_threshold(y: np.ndarray, s: np.ndarray) -> float:
    """Threshold t maximizing balanced accuracy of pred = sign(s > t) on (pooled out-of-fold) scores.

    Candidates: midpoints between consecutive distinct scores plus one point below/above the range.
    Ties are broken by the candidate closest to 0 (the natural threshold of every score used here:
    SVM decision values, KRR outputs on +-1 targets, logits).
    """
    y = np.asarray(y)
    s = np.asarray(s, float)
    if not np.all(np.isfinite(s)):
        return 0.0
    u = np.unique(s)
    if u.size == 1:
        cands = np.array([u[0] - 1.0, u[0] + 1.0])
    else:
        cands = np.concatenate([[u[0] - 1.0], 0.5 * (u[1:] + u[:-1]), [u[-1] + 1.0]])
    n_pos = max(1, int((y == 1).sum()))
    n_neg = max(1, int((y == -1).sum()))
    # vectorised: for each candidate t, TPR = #(s>t & pos)/n_pos, TNR = #(s<=t & neg)/n_neg
    s_pos = np.sort(s[y == 1])
    s_neg = np.sort(s[y == -1])
    tpr = 1.0 - np.searchsorted(s_pos, cands, side="right") / n_pos
    tnr = np.searchsorted(s_neg, cands, side="right") / n_neg
    ba = 0.5 * (tpr + tnr)
    best = np.flatnonzero(np.isclose(ba, ba.max(), rtol=0, atol=1e-12))
    return float(cands[best[np.argmin(np.abs(cands[best]))]])


def predict_at(s: np.ndarray, t: float) -> np.ndarray:
    return np.where(np.asarray(s, float) > t, 1, -1)


def log_loss_pm(y: np.ndarray, p_pos: np.ndarray, eps: float = 1e-15) -> float:
    y01 = (np.asarray(y) == 1).astype(float)
    p = np.clip(np.asarray(p_pos, float), eps, 1 - eps)
    return float(-np.mean(y01 * np.log(p) + (1 - y01) * np.log(1 - p)))


def mse_pm(y: np.ndarray, f: np.ndarray) -> float:
    return float(np.mean((np.asarray(f, float) - np.asarray(y, float)) ** 2))


def performance(y_tr, s_tr, y_te, s_te, threshold: float, prob_tr=None, prob_te=None, reg_tr=None, reg_te=None) -> dict:
    """All performance numbers for one run at the OOF-chosen threshold."""
    p_tr, p_te = predict_at(s_tr, threshold), predict_at(s_te, threshold)
    out = {
        "threshold": float(threshold),
        "train_auc": auc(y_tr, s_tr), "test_auc": auc(y_te, s_te),
        "train_acc": float(np.mean(p_tr == y_tr)), "test_acc": float(np.mean(p_te == y_te)),
        "train_bacc": balanced_accuracy(y_tr, p_tr), "test_bacc": balanced_accuracy(y_te, p_te),
    }
    # secondary: accuracy at the natural threshold 0 of every score (not used for selection or the main tables)
    out["train_acc_t0"] = float(np.mean(predict_at(s_tr, 0.0) == y_tr))
    out["test_acc_t0"] = float(np.mean(predict_at(s_te, 0.0) == y_te))
    out["gap_auc"] = out["train_auc"] - out["test_auc"]
    out["gap_acc"] = out["train_acc"] - out["test_acc"]
    out["gap_bacc"] = out["train_bacc"] - out["test_bacc"]
    out["train_logloss"] = log_loss_pm(y_tr, prob_tr) if prob_tr is not None else np.nan
    out["test_logloss"] = log_loss_pm(y_te, prob_te) if prob_te is not None else np.nan
    out["train_mse"] = mse_pm(y_tr, reg_tr) if reg_tr is not None else np.nan
    out["test_mse"] = mse_pm(y_te, reg_te) if reg_te is not None else np.nan
    return out
