import numpy as np

from backtest.affect import FRESH_MS, attach_affect, clip_probs, decode_output, face_crop_box
from backtest.metrics import multiclass_report


def test_face_crop_box_matches_browser_math():
    lm = np.array([[0.4, 0.3], [0.6, 0.7]])
    x, y, size = face_crop_box(lm, 640, 480)
    # w = 128, h = 192 -> side = 192 * 1.24 = 238.08, centred on (320, 240)
    assert abs(size - 238.08) < 1e-6
    assert abs(x - (320 - size / 2)) < 1e-6
    assert abs(y - (240 - size / 2)) < 1e-6


def test_face_crop_box_clamps_and_rejects_tiny():
    lm = np.array([[0.0, 0.0], [0.2, 0.9]])
    x, y, size = face_crop_box(lm, 640, 480)
    assert x >= 0 and y >= 0 and x + size <= 640 + 1e-9 and y + size <= 480 + 1e-9
    assert face_crop_box(np.array([[0.5, 0.5], [0.501, 0.501]]), 640, 480) is None


def test_decode_output_softmax_and_va():
    out = [0, 0, 0, 0, 5, 0, 0, 0, 2.0, -0.3]
    d = decode_output(out)
    assert max(d["probs"], key=d["probs"].get) == "happiness"
    assert abs(sum(d["probs"].values()) - 1) < 1e-9
    assert d["valence"] == 1.0 and d["arousal"] == -0.3


def test_attach_affect_freshness_and_face_only():
    readings = [{"ts": 0, "probs": {"neutral": 1.0}, "valence": 0, "arousal": 0}]
    frames = [{"ts": 0, "face_present": True}, {"ts": FRESH_MS, "face_present": True},
              {"ts": FRESH_MS + 1, "face_present": True}, {"ts": 10, "face_present": False}]
    attach_affect(sorted(frames, key=lambda f: f["ts"]), readings)
    by_ts = {f["ts"]: f for f in frames}
    assert "affect" in by_ts[0] and "affect" in by_ts[FRESH_MS]
    assert "affect" not in by_ts[FRESH_MS + 1] and "affect" not in by_ts[10]


def test_clip_probs_mean():
    labels = ("anger", "contempt", "disgust", "fear", "happiness", "neutral", "sadness", "surprise")
    a = {k: 0.0 for k in labels} | {"happiness": 1.0}
    b = {k: 0.0 for k in labels} | {"neutral": 1.0}
    p = clip_probs([{"probs": a}, {"probs": b}])
    assert p["happiness"] == 0.5 and p["neutral"] == 0.5


def test_prediction_outside_labels_counts_as_miss():
    rep = multiclass_report(["happy", "sad"], ["happy", "surprise"], ["happy", "sad"])
    assert rep["n"] == 2 and rep["accuracy"] == 0.5
    assert rep["predicted_outside_labels"] == 1
    assert rep["per_class"]["sad"]["recall"] == 0.0
