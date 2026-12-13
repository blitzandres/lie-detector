"""Scoring helpers: plain numpy, no sklearn, so CI can test them."""
from __future__ import annotations

from collections import Counter

import numpy as np


def roc_auc(y_true, scores) -> float:
    """Rank-based AUC (Mann–Whitney U). y_true in {0,1}. Ties count half. NaN if one class."""
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=float)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=float)
    sorted_s = s[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    r_pos = ranks[y == 1].sum()
    return float((r_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def binary_report(y_true, y_pred) -> dict:
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(y_pred, dtype=int)
    tp = int(((y == 1) & (p == 1)).sum())
    tn = int(((y == 0) & (p == 0)).sum())
    fp = int(((y == 0) & (p == 1)).sum())
    fn = int(((y == 1) & (p == 0)).sum())
    tpr = tp / (tp + fn) if tp + fn else float("nan")
    tnr = tn / (tn + fp) if tn + fp else float("nan")
    return {
        "n": int(len(y)), "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "accuracy": (tp + tn) / len(y) if len(y) else float("nan"),
        "balanced_accuracy": np.nanmean([tpr, tnr]) if len(y) else float("nan"),
        "sensitivity": tpr, "specificity": tnr,
        "false_positive_rate": (fp / (fp + tn)) if fp + tn else float("nan"),
    }


def confusion(y_true: list[str], y_pred: list[str], labels: list[str]) -> np.ndarray:
    idx = {lab: i for i, lab in enumerate(labels)}
    m = np.zeros((len(labels), len(labels)), dtype=int)
    for t, p in zip(y_true, y_pred, strict=True):
        if t in idx and p in idx:
            m[idx[t], idx[p]] += 1
    return m


def multiclass_report(y_true: list[str], y_pred: list[str], labels: list[str]) -> dict:
    m = confusion(y_true, y_pred, labels)
    # A prediction outside ``labels`` (e.g. "surprise" from an 8-class model) is a miss, not
    # something to drop: it stays in the support and in n.
    true_counts = Counter(t for t in y_true if t in labels)
    outside = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t in labels and p not in labels)
    recalls, f1s = [], []
    per_class = {}
    for i, lab in enumerate(labels):
        tp = m[i, i]
        support = true_counts[lab]
        pred = m[:, i].sum()
        rec = tp / support if support else float("nan")
        prec = tp / pred if pred else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) and not np.isnan(rec) else 0.0
        recalls.append(rec)
        f1s.append(f1)
        per_class[lab] = {"support": int(support), "recall": rec, "precision": prec, "f1": f1}
    n = int(sum(true_counts.values()))
    return {
        "n": n,
        "predicted_outside_labels": int(outside),
        "accuracy": float(np.trace(m) / n) if n else float("nan"),
        "balanced_accuracy": float(np.nanmean(recalls)),
        "macro_f1": float(np.mean(f1s)),
        "chance": 1.0 / len(labels),
        "majority_class_rate": (max(Counter(y_true).values()) / len(y_true)) if y_true else 0.0,
        "per_class": per_class,
        "labels": labels,
        "confusion": m.tolist(),
    }


def bootstrap_ci(fn, *arrays, groups=None, n_boot: int = 1000, seed: int = 0,
                 alpha: float = 0.05) -> tuple[float, float]:
    """Percentile CI for ``fn(*arrays)``. With ``groups``, resample whole groups (subjects),
    which is the honest choice when one person contributes many clips."""
    rng = np.random.default_rng(seed)
    arrays = [np.asarray(a) for a in arrays]
    n = len(arrays[0])
    stats = []
    if groups is None:
        for _ in range(n_boot):
            idx = rng.integers(0, n, n)
            stats.append(fn(*[a[idx] for a in arrays]))
    else:
        g = np.asarray(groups)
        uniq = np.unique(g)
        members = {u: np.flatnonzero(g == u) for u in uniq}
        for _ in range(n_boot):
            pick = rng.choice(uniq, size=len(uniq), replace=True)
            idx = np.concatenate([members[u] for u in pick])
            stats.append(fn(*[a[idx] for a in arrays]))
    stats = np.asarray([s for s in stats if not np.isnan(s)])
    if len(stats) == 0:
        return float("nan"), float("nan")
    return (float(np.quantile(stats, alpha / 2)), float(np.quantile(stats, 1 - alpha / 2)))
