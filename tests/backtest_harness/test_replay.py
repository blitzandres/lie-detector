"""Replay synthetic frames through the real engine: no MediaPipe needed."""
from backtest.emotion import rule_reader
from backtest.replay import Segment, run_session


def _frames(n, smile=0.0, start=0):
    return [{"ts": start + int(i * 1000 / 30), "face_present": True, "confidence": 0.9,
             "blendshapes": {"mouthSmileLeft": smile, "mouthSmileRight": smile, "eyeBlinkLeft": 0.1},
             "head_pose": {"yaw": 0.0, "pitch": 0.0, "roll": 0.0},
             "geometry": {"jaw_width_ratio": 1.2, "gaze_x": 0.0, "gaze_y": 0.0}} for i in range(n)]


def test_short_session_never_leaves_calibration(tmp_path):
    res, info = run_session([Segment("a", _frames(90), "truth")], baseline_seconds=90)
    assert res[0].n_scored == 0 and res[0].calibrating_frac == 1.0 and not res[0].any_flag
    assert info["calibrated_at_ms"] is None


def test_calibration_segment_then_scored_segment():
    calib = Segment("calib", _frames(30 * 6), None)
    test = Segment("test", _frames(60), "truth")
    res, info = run_session([calib, test], baseline_seconds=5, score_segments={"test"})
    assert [r.key for r in res] == ["test"]
    assert res[0].n_scored > 0 and info["calibrated_at_ms"] is not None
    assert 0.0 <= res[0].mean_risk <= 1.0


def test_rule_reader_smile_is_happy():
    labels = ["neutral", "happy", "sad"]
    assert rule_reader({"mouthSmileLeft": 0.8, "mouthSmileRight": 0.8}, labels) == "happy"
    assert rule_reader({}, labels) == "neutral"


def test_fast_baseline_matches_engine():
    import random

    from backtest import ablations
    from core.calibration.rolling import RollingBaseline

    rng = random.Random(1)
    ref, fast = RollingBaseline(baseline_seconds=1), RollingBaseline(baseline_seconds=1)
    original = RollingBaseline.normalize
    try:
        for i in range(400):
            feats = {"a": rng.random(), "b": round(rng.random(), 1), "c": 0.0}
            ref.update(feats, ts_ms=i * 33)
            fast.update(feats, ts_ms=i * 33)
            if i > 40:
                for cue in feats:
                    probe = rng.random() * 2
                    RollingBaseline.normalize = original
                    want = ref.normalize(cue, probe)
                    ablations.install_fast_baseline()
                    got = fast.normalize(cue, probe)
                    assert abs(want - got) < 1e-9, (cue, want, got)
    finally:
        RollingBaseline.normalize = original
