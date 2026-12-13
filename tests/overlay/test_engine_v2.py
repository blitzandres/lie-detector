"""Engine v2 end to end on synthetic sessions.

An expressive but truthful speaker (big whole-face expressions with a matching emotion) must not
reach FLAG; a sustained deviation across face and pulse still must.
"""
import math

import pytest

from blitz_overlay.pipeline import OverlaySession
from tests.overlay.fixtures.replay_session import replay_frames

FPS = 30


def _frame(ts, *, expr=0.05, gaze=0.02, bpm=72, happy=0.05, noise=0.03):
    t = ts / 1000.0
    g = 120 + 8 * math.sin(2 * math.pi * (bpm / 60.0) * t)
    wob = noise * math.sin(t * 7.3)
    bs = {
        "eyeBlinkLeft": 0.05, "eyeBlinkRight": 0.05,
        "browInnerUp": expr + wob, "browOuterUpLeft": expr, "browOuterUpRight": expr,
        "mouthSmileLeft": expr * 1.2, "mouthSmileRight": expr,
        "mouthPressLeft": 0.05, "mouthPressRight": 0.05,
        "mouthStretchLeft": expr, "mouthStretchRight": expr,
        "mouthFrownLeft": expr * 0.6, "mouthFrownRight": expr * 0.6,
        "cheekSquintLeft": expr, "cheekSquintRight": expr,
        "jawOpen": expr, "eyeWideLeft": expr, "eyeWideRight": expr,
    }
    # Every muscle wobbles a little, as real blendshapes do, so baselines have a spread.
    bs = {k: max(0.0, v + noise * math.sin(t * (3.1 + 0.7 * i))) for i, (k, v) in enumerate(bs.items())}
    probs = {"happiness": happy, "neutral": max(0.0, 0.9 - happy), "sadness": 0.03,
             "surprise": 0.02, "anger": 0.0, "fear": 0.0, "disgust": 0.0, "contempt": 0.0}
    return {
        "ts": ts, "face_present": True, "confidence": 0.95,
        "blendshapes": bs,
        "geometry": {"gaze_x": gaze, "gaze_y": 0.0, "jaw_width_ratio": 0.8},
        "head_pose": {"yaw": 0.0, "pitch": 0.0, "roll": 0.0},
        "rppg": {"forehead_rgb": [180.0, g, 110.0], "cheek_rgb": [185.0, g, 112.0]},
        "affect": {"probs": probs, "valence": 0.0, "arousal": 0.0, "model": "synthetic"},
    }


def _session(tmp_path, engine="v2", baseline=10):
    return OverlaySession(gate_threshold=0.65, baseline_seconds=baseline, log_dir=tmp_path,
                          engine=engine)


def _run(sess, segments):
    """segments: list of (seconds, kwargs). Returns consensus objects after calibration."""
    outs, ts = [], 0
    for seconds, kw in segments:
        for _ in range(int(seconds * FPS)):
            outs.append(sess.process(_frame(ts, **kw)))
            ts += int(1000 / FPS)
    return outs


def test_engine_must_be_known(tmp_path):
    with pytest.raises(ValueError):
        OverlaySession(log_dir=tmp_path, engine="v9")


def test_v2_payload_carries_assessment_and_engine(tmp_path):
    outs = _run(_session(tmp_path), [(12, {}), (3, {})])
    d = outs[-1].to_dict()
    assert d["engine"] == "v2"
    a = d["assessment"]
    assert a["level"] in ("baseline", "elevated", "strong")
    assert a["validity"]["rating"] == "low"
    lo, hi = a["risk_interval"]
    assert lo <= a["risk"] <= hi


def test_v2_expressive_truthful_speaker_never_flags(tmp_path):
    sess = _session(tmp_path)
    outs = _run(sess, [
        (12, {}),                       # calm calibration
        (6, {"expr": 0.7, "happy": 0.92}),           # big laugh: whole face + happiness
        (4, {}),
        (6, {"expr": 0.6, "happy": 0.85}),
    ])
    assert not any(o.flag for o in outs)
    explained = [e for o in outs for e in o.to_dict()["assessment"].get("explained", [])]
    assert explained, "the shaper should say which cues the emotion explains"


def test_v1_still_selectable(tmp_path):
    sess = _session(tmp_path, engine="v1")
    outs = _run(sess, [(12, {}), (2, {})])
    assert outs[-1].to_dict()["engine"] == "v1"


def test_v2_sustained_multi_family_deviation_still_flags(tmp_path):
    sess = OverlaySession(gate_threshold=0.65, baseline_seconds=30, log_dir=tmp_path, engine="v2")
    statuses = [sess.process(f).status for f in replay_frames()]
    assert "FLAG" in statuses


def test_v2_raises_far_fewer_alerts_than_v1_on_a_laughing_truthful_speaker(tmp_path):
    def alert_share(engine):
        sess = _session(tmp_path / engine, engine=engine)
        outs = _run(sess, [(12, {}), (6, {"expr": 0.7, "happy": 0.92}), (4, {}),
                           (6, {"expr": 0.6, "happy": 0.85})])
        post = outs[12 * FPS:]
        return sum(o.status in ("WATCH", "FLAG") for o in post) / len(post)
    v1, v2 = alert_share("v1"), alert_share("v2")
    assert v2 <= 0.25 * v1, (v1, v2)
