import base64
import io
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from blitz_overlay import models
from blitz_overlay.affect import (
    FACE_LABELS,
    VOICE_LABELS,
    AffectTracker,
    map_emotion2vec,
    negative_share,
    normalize_probs,
    polarity,
)
from blitz_overlay.config import OverlayConfig
from blitz_overlay.cues.affect import AFFECT_DETECTORS, MaskedAffect, VocalNegativeAffect
from blitz_overlay.pipeline import OverlaySession
from blitz_overlay.schemas import FeatureFrame
from blitz_overlay.server import create_app
from blitz_overlay.voice_emotion import (
    SAMPLE_RATE,
    VoiceEmotionAnalyzer,
    decode_pcm16,
    make_voice_emotion_from_env,
)
from blitz_overlay.weights import CUE_WEIGHTS


def _probs(**kw):
    return {k: kw.get(k, 0.0) for k in FACE_LABELS}


def _pcm_b64(seconds=1.5, amp=0.2, rate=SAMPLE_RATE):
    t = np.arange(int(seconds * rate)) / rate
    wave = (amp * np.sin(2 * np.pi * 220 * t) * 32767).astype("<i2")
    return base64.b64encode(wave.tobytes()).decode()


class FakeModel:
    name = "fake-ser"

    def __init__(self, probs=None):
        self.calls = 0
        self.probs = probs or {"anger": 0.7, "neutral": 0.3}

    def predict(self, pcm):
        self.calls += 1
        return normalize_probs(self.probs, VOICE_LABELS)


# ── label maths ─────────────────────────────────────────────────────────────
def test_normalize_probs_drops_junk_and_renormalizes():
    p = normalize_probs({"happiness": 2.0, "sadness": 2.0, "bogus": 9.0, "fear": -1, "anger": "x"},
                        FACE_LABELS)
    assert set(p) == set(FACE_LABELS)
    assert abs(sum(p.values()) - 1.0) < 1e-9
    assert p["happiness"] == 0.5 and p["fear"] == 0.0 and p["anger"] == 0.0


def test_normalize_probs_rejects_empty_and_non_dict():
    assert normalize_probs({}, FACE_LABELS) is None
    assert normalize_probs(None, FACE_LABELS) is None
    assert normalize_probs({"happiness": float("nan")}, FACE_LABELS) is None


def test_polarity_and_negative_share():
    assert polarity("happiness") == 1
    assert polarity("sadness") == -1
    assert polarity("surprise") == 0 and polarity("neutral") == 0
    assert negative_share(_probs(anger=0.25, sadness=0.25, happiness=0.5)) == 0.5
    assert negative_share(None) is None


def test_map_emotion2vec_labels():
    labels = ["生气/angry", "厌恶/disgusted", "恐惧/fearful", "开心/happy", "中立/neutral",
              "其他/other", "难过/sad", "吃惊/surprised", "<unk>"]
    scores = [0.1, 0.0, 0.0, 0.6, 0.1, 0.1, 0.1, 0.0, 0.0]
    p = map_emotion2vec(labels, scores)
    assert set(p) == set(VOICE_LABELS)
    assert "contempt" not in p
    assert abs(sum(p.values()) - 1.0) < 1e-9
    assert max(p, key=p.get) == "happiness"
    assert map_emotion2vec([], []) is None


# ── tracker ─────────────────────────────────────────────────────────────────
def test_tracker_smooths_and_goes_stale():
    tr = AffectTracker(tau_ms=450)
    tr.update_face(0, {"probs": _probs(happiness=1.0), "valence": 0.8, "arousal": 0.2})
    s = tr.snapshot(0)
    assert s["face"]["available"] and s["face"]["dominant"] == "happiness"
    tr.update_face(100, {"probs": _probs(sadness=1.0), "valence": -0.8, "arousal": -0.2})
    s = tr.snapshot(100)
    # one 100 ms step only moves part of the way — the readout stays calm
    assert s["face"]["dominant"] == "happiness"
    assert 0 < s["face"]["probs"]["sadness"] < 0.5
    assert -0.8 < s["face"]["valence"] < 0.8
    assert tr.snapshot(100 + 5000)["face"] == {"available": False}


def test_tracker_clamps_valence_and_ignores_bad_input():
    tr = AffectTracker()
    tr.update_face(0, "nope")
    tr.update_face(0, {"probs": {}})
    assert tr.snapshot(0)["face"]["available"] is False
    tr.update_face(0, {"probs": _probs(neutral=1), "valence": 7, "arousal": "x"})
    f = tr.snapshot(0)["face"]
    assert f["valence"] == 1.0 and f["arousal"] is None


def test_congruence_needs_both_channels_and_confidence():
    tr = AffectTracker()
    tr.update_face(0, {"probs": _probs(happiness=0.9, neutral=0.1)})
    assert tr.snapshot(0, voice_enabled=True)["congruent"] is None
    tr.update_voice(0, {"happiness": 0.8, "neutral": 0.2}, "m")
    assert tr.snapshot(0, True)["congruent"] is True
    tr.update_voice(10, {"anger": 0.9, "neutral": 0.1}, "m")
    s = tr.snapshot(10, True)
    assert s["congruent"] is False
    assert s["voice"]["dominant"] == "anger" and s["voice"]["enabled"] is True
    assert "not a sign of deception" in s["note"]


# ── cues ────────────────────────────────────────────────────────────────────
def test_masked_affect_measures_smile_times_negative():
    det = MaskedAffect()
    f = FeatureFrame.from_dict({"ts": 0, "face_present": True, "confidence": 0.9,
                                "blendshapes": {"mouthSmileLeft": 0.6, "mouthSmileRight": 0.4},
                                "affect": {"probs": _probs(anger=0.5, happiness=0.5)}})
    assert abs(det.measure(f) - 0.3) < 1e-9
    no_affect = FeatureFrame.from_dict({"ts": 0, "face_present": True, "blendshapes": {}})
    assert det.measure(no_affect) is None


def test_vocal_negative_affect_abstains_without_voice():
    det = VocalNegativeAffect()
    f = FeatureFrame.from_dict({"ts": 0, "face_present": True})
    assert det.measure(f) is None
    f.voice_affect = {"probs": {"sadness": 0.6, "neutral": 0.4}, "confidence": 0.6}
    assert abs(det.measure(f) - 0.6) < 1e-9
    assert det.quality(f) == 0.6


def test_affect_cues_have_weights():
    for cls in AFFECT_DETECTORS:
        spec = CUE_WEIGHTS[cls.cue_id]
        assert spec["citation"] and spec["reliability_tier"] == 4 and spec["effect_size_d"] > 0


def test_voice_affect_is_never_read_from_the_wire():
    f = FeatureFrame.from_dict({"ts": 0, "face_present": True, "voice_affect": {"probs": {"anger": 1}}})
    assert f.voice_affect is None


# ── voice analyzer ──────────────────────────────────────────────────────────
def test_decode_pcm16_validates():
    assert decode_pcm16("", 100) is None
    assert decode_pcm16("not base64!!", 100) is None
    assert decode_pcm16(base64.b64encode(b"\x01").decode(), 100) is None
    assert decode_pcm16(_pcm_b64(seconds=1.0), max_samples=100) is None   # too long
    pcm = decode_pcm16(base64.b64encode(np.array([0, 16384, -32768], "<i2").tobytes()).decode(), 100)
    assert pcm.tolist() == [0.0, 0.5, -1.0]


def test_analyzer_gates_rate_length_and_silence():
    model = FakeModel()
    an = VoiceEmotionAnalyzer(model)
    assert an.analyze(_pcm_b64(), 44100) is None
    assert an.analyze(_pcm_b64(seconds=0.3), SAMPLE_RATE) is None
    assert an.analyze(_pcm_b64(amp=0.0), SAMPLE_RATE) is None
    assert model.calls == 0
    r = an.analyze(_pcm_b64(), SAMPLE_RATE)
    assert r["dominant"] == "anger" and r["model"] == "fake-ser" and model.calls == 1


def test_voice_emotion_is_off_by_default(monkeypatch):
    monkeypatch.delenv("BLITZ_OVERLAY_VOICE_EMOTION", raising=False)
    assert make_voice_emotion_from_env() is None


# ── pipeline ────────────────────────────────────────────────────────────────
def _frame(ts, **extra):
    d = {"ts": ts, "face_present": True, "confidence": 0.9,
         "blendshapes": {"mouthSmileLeft": 0.2}, "geometry": {"gaze_x": 0.0, "jaw_width_ratio": 0.8}}
    d.update(extra)
    return d


def test_pipeline_attaches_affect_to_consensus(tmp_path):
    s = OverlaySession(baseline_seconds=0, log_dir=str(tmp_path))
    c = s.process(_frame(0, affect={"probs": _probs(surprise=0.9, neutral=0.1), "valence": 0.1,
                                    "arousal": 0.7, "model": "m"})).to_dict()
    assert c["affect"]["face"]["dominant"] == "surprise"
    assert c["affect"]["voice"] == {"available": False, "enabled": False}
    c = s.process(_frame(50)).to_dict()
    assert c["affect"]["face"]["available"] is True     # still fresh


def test_pipeline_voice_result_consumed_by_one_frame(tmp_path):
    model = FakeModel({"sadness": 0.8, "neutral": 0.2})
    s = OverlaySession(baseline_seconds=0, log_dir=str(tmp_path),
                       voice_emotion=VoiceEmotionAnalyzer(model))
    assert s.analyze_voice(_pcm_b64(), SAMPLE_RATE)["dominant"] == "sadness"
    s.process(_frame(0))
    assert s._take_voice_result() is None
    c = s.process(_frame(10)).to_dict()
    assert c["affect"]["voice"]["available"] and c["affect"]["voice"]["dominant"] == "sadness"


def test_pipeline_without_voice_model_ignores_audio(tmp_path):
    s = OverlaySession(baseline_seconds=0, log_dir=str(tmp_path))
    assert s.analyze_voice(_pcm_b64(), SAMPLE_RATE) is None


# ── server ──────────────────────────────────────────────────────────────────
def test_config_json_reports_models(tmp_path, monkeypatch):
    monkeypatch.delenv("BLITZ_OVERLAY_VOICE_EMOTION", raising=False)
    app = create_app(OverlayConfig(log_dir=str(tmp_path), models_dir=str(tmp_path / "m")))
    cfg = TestClient(app).get("/config.json").json()
    assert cfg["face_emotion"]["enabled"] is True
    assert cfg["face_emotion"]["model_url"].startswith("https://")
    assert cfg["voice_emotion"]["enabled"] is False
    assert cfg["voice_emotion"]["sample_rate"] == 16000


def test_face_emotion_can_be_turned_off(tmp_path, monkeypatch):
    monkeypatch.setenv("BLITZ_OVERLAY_FACE_EMOTION", "0")
    app = create_app(OverlayConfig.from_env())
    assert TestClient(app).get("/config.json").json()["face_emotion"]["enabled"] is False


def test_models_route_404_without_verified_file(tmp_path):
    (tmp_path / models.FACE_EMOTION_MODEL_FILE).write_bytes(b"not the model")
    app = create_app(OverlayConfig(log_dir=str(tmp_path), models_dir=str(tmp_path)))
    client = TestClient(app)
    assert client.get(f"/models/{models.FACE_EMOTION_MODEL_FILE}").status_code == 404
    assert client.get("/models/../pyproject.toml").status_code == 404
    assert client.get("/config.json").json()["face_emotion"]["model_url"].startswith("https://")


def test_models_route_serves_verified_file(tmp_path, monkeypatch):
    path = tmp_path / models.FACE_EMOTION_MODEL_FILE
    path.write_bytes(b"pretend onnx")
    monkeypatch.setattr(models, "FACE_EMOTION_MODEL_SHA256", models.sha256_of(path))
    app = create_app(OverlayConfig(log_dir=str(tmp_path), models_dir=str(tmp_path)))
    client = TestClient(app)
    assert client.get("/config.json").json()["face_emotion"]["model_url"] == \
        f"/models/{models.FACE_EMOTION_MODEL_FILE}"
    assert client.get(f"/models/{models.FACE_EMOTION_MODEL_FILE}").content == b"pretend onnx"


def test_ws_voice_message_ignored_when_disabled(tmp_path, monkeypatch):
    monkeypatch.delenv("BLITZ_OVERLAY_VOICE_EMOTION", raising=False)
    app = create_app(OverlayConfig(baseline_seconds=0, log_dir=str(tmp_path)))
    with TestClient(app).websocket_connect("/ws") as ws:
        ws.send_json({"type": "voice", "sample_rate": 16000, "pcm": _pcm_b64()})
        ws.send_json(_frame(0))
        msg = ws.receive_json()
        assert "affect" in msg and msg["affect"]["voice"]["enabled"] is False


def test_ws_voice_message_reaches_model(tmp_path):
    model = FakeModel()
    app = create_app(OverlayConfig(baseline_seconds=0, log_dir=str(tmp_path)),
                     voice_emotion=VoiceEmotionAnalyzer(model))
    with TestClient(app).websocket_connect("/ws") as ws:
        ws.send_json({"type": "voice", "sample_rate": 16000, "pcm": _pcm_b64()})
        seen = False
        for i in range(40):
            time.sleep(0.02)                    # let the off-loop model call finish
            ws.send_json(_frame(i * 200))       # 200 ms apart so every frame is emitted
            msg = ws.receive_json()
            assert msg["affect"]["voice"]["enabled"] is True
            if msg["affect"]["voice"]["available"]:
                seen = True
                break
        assert seen and model.calls == 1


def test_fetch_face_model_rejects_bad_checksum(tmp_path, monkeypatch):
    monkeypatch.setattr(models.urllib.request, "urlopen", lambda url, timeout=60: io.BytesIO(b"tampered"))
    with pytest.raises(RuntimeError, match="checksum"):
        models.fetch_face_model(tmp_path, url="https://example.invalid/model.onnx")
    assert models.local_face_model(tmp_path) is None
    assert not list(tmp_path.glob("*.part"))


def test_fetch_face_model_installs_verified_file(tmp_path, monkeypatch):
    payload = b"pretend onnx weights"
    monkeypatch.setattr(models, "FACE_EMOTION_MODEL_SHA256", __import__("hashlib").sha256(payload).hexdigest())
    monkeypatch.setattr(models.urllib.request, "urlopen", lambda url, timeout=60: io.BytesIO(payload))
    path = models.fetch_face_model(tmp_path, url="https://example.invalid/model.onnx")
    assert path.read_bytes() == payload
    assert models.local_face_model(tmp_path) == path
