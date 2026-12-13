import numpy as np

from backtest import diplomacy


def _rows(n=40):
    rows = []
    for i in range(n):
        lie = i % 10 == 9
        text = ("we will move our fleet to the sea and support you this turn " if not lie else
                "honestly maybe i would never ever betray you basically i guess ")
        rows.append({"game": 1, "speaker": "italy", "index": i, "text": text * 2, "lie": lie,
                     "split": "train"})
    return rows


def test_robust_z_matches_engine_rule():
    assert diplomacy._robust_z(5.0, [1, 1, 1, 1, 1]) == 4.0          # flat history
    h = [1.0, 2.0, 3.0, 4.0, 5.0]
    assert abs(diplomacy._robust_z(6.0, h) - 3 / 1.4826) < 1e-9


def test_scores_use_only_earlier_messages():
    rows = _rows()
    ids, raw, z, events = diplomacy.score_messages(rows)
    assert len(ids) == 7
    assert np.isnan(z[:5]).all()                    # no personal baseline yet
    assert not np.isnan(z[6]).all()
    # the first lie (index 9) stands out from the truthful history before it
    assert np.nanmax(np.abs(z[9])) > np.nanmax(np.abs(z[8])) == 0.0
    assert len(events) == len(rows)


def test_logistic_separates():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 2))
    y = (X[:, 0] > 0).astype(int)
    w = diplomacy._logistic_fit(X, y)
    assert w[0] > 1 and abs(w[1]) < 0.5
