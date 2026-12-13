"""Personal emotion calibration: a resting face the model misreads is corrected after calibration."""
from blitz_overlay.affect import FACE_LABELS, PERSONAL_MIN_READINGS, AffectTracker
from blitz_overlay.pipeline import OverlaySession


def _probs(**kw):
    base = {k: 0.02 for k in FACE_LABELS}
    base.update(kw)
    total = sum(base.values())
    return {k: v / total for k, v in base.items()}


RESTING_SAD = _probs(neutral=0.40, sadness=0.45)   # a face the model reads as sad at rest


def _feed(tr, probs, n, start=0, calibrating=False):
    tr.calibrating = calibrating
    for i in range(n):
        tr.update_face(start + i * 200, {"probs": probs})
    return start + n * 200


def test_no_correction_before_enough_resting_readings():
    tr = AffectTracker()
    ts = _feed(tr, RESTING_SAD, PERSONAL_MIN_READINGS - 1, calibrating=True)
    snap = tr.snapshot(ts - 200)["face"]
    assert snap["personalized"] is False
    assert snap["dominant"] == "sadness"


def test_resting_bias_is_flattened_after_calibration():
    tr = AffectTracker()
    ts = _feed(tr, RESTING_SAD, 40, calibrating=True)
    ts = _feed(tr, RESTING_SAD, 20, start=ts)
    face = tr.snapshot(ts - 200)["face"]
    assert face["personalized"] is True
    # Their usual face no longer reads as a confident "sad": the classes it always
    # over-reports are divided down toward everything else.
    assert face["probs"]["sadness"] < face["raw_probs"]["sadness"] - 0.1
    assert face["confidence"] < 0.40
    assert abs(sum(face["probs"].values()) - 1.0) < 0.01


def test_a_shift_away_from_the_resting_bias_wins():
    tr = AffectTracker()
    ts = _feed(tr, RESTING_SAD, 40, calibrating=True)
    # Raw model still says "sad" first, but neutral rose a lot for this person.
    ts = _feed(tr, _probs(neutral=0.40, sadness=0.42), 30, start=ts)
    face = tr.snapshot(ts - 200)["face"]
    assert face["raw_probs"]["sadness"] > face["raw_probs"]["neutral"]
    assert face["dominant"] == "neutral"


def test_a_real_change_still_shows_after_calibration():
    tr = AffectTracker()
    ts = _feed(tr, RESTING_SAD, 40, calibrating=True)
    ts = _feed(tr, _probs(happiness=0.7, neutral=0.15, sadness=0.1), 30, start=ts)
    assert tr.snapshot(ts - 200)["face"]["dominant"] == "happiness"


def test_v2_session_learns_rest_profile_only_while_calibrating(tmp_path):
    sess = OverlaySession(baseline_seconds=2, log_dir=tmp_path, engine="v2")
    for i in range(120):
        ts = i * 33
        sess.process({"ts": ts, "face_present": True, "confidence": 0.9,
                      "blendshapes": {"eyeBlinkLeft": 0.05}, "geometry": {}, "head_pose": {},
                      "affect": {"probs": RESTING_SAD}})
    n_after_calibration = sess.affect._rest_n
    assert 0 < n_after_calibration < 120
