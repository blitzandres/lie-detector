import math

import numpy as np

from backtest import metrics


def test_auc_perfect_and_chance():
    assert metrics.roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert metrics.roc_auc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]) == 0.5
    assert math.isnan(metrics.roc_auc([1, 1], [0.1, 0.2]))


def test_binary_report_counts():
    r = metrics.binary_report([1, 1, 0, 0], [1, 0, 1, 0])
    assert (r["tp"], r["fn"], r["fp"], r["tn"]) == (1, 1, 1, 1)
    assert r["accuracy"] == 0.5 and r["false_positive_rate"] == 0.5


def test_multiclass_report():
    r = metrics.multiclass_report(["a", "a", "b", "c"], ["a", "b", "b", "a"], ["a", "b", "c"])
    assert r["accuracy"] == 0.5
    assert r["confusion"][0] == [1, 1, 0]
    assert r["per_class"]["c"]["recall"] == 0.0


def test_bootstrap_by_group_is_finite():
    y = np.array([1, 0] * 20)
    s = np.linspace(0, 1, 40)
    lo, hi = metrics.bootstrap_ci(metrics.roc_auc, y, s, groups=np.repeat(np.arange(10), 4), n_boot=50)
    assert 0.0 <= lo <= hi <= 1.0
