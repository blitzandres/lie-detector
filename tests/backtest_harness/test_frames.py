import math

import numpy as np

from backtest.extract import attach_audio
from backtest.frames import (
    AudioScalarTracker,
    TranscriptWindow,
    autocorr_f0,
    geometry_from_landmarks,
    head_pose_from_matrix,
    rppg_sample,
    timed_words,
)


def test_head_pose_identity_is_zero():
    hp = head_pose_from_matrix(np.eye(4))
    assert all(abs(v) < 1e-9 for v in hp.values())


def test_head_pose_reads_column_major_like_the_browser():
    # Rotation of 30 degrees about Y: yaw should come out as +/-30.
    a = math.radians(30)
    m = np.eye(4)
    m[0, 0], m[0, 2], m[2, 0], m[2, 2] = math.cos(a), math.sin(a), -math.sin(a), math.cos(a)
    hp = head_pose_from_matrix(m)
    assert abs(abs(hp["yaw"]) - 30) < 1e-6
    assert abs(hp["pitch"]) < 1e-6 and abs(hp["roll"]) < 1e-6


def test_geometry_gaze_and_jaw():
    lm = np.zeros((478, 2))
    lm[33], lm[263] = (0.4, 0.5), (0.6, 0.5)      # eye span 0.2
    lm[172], lm[397] = (0.35, 0.7), (0.65, 0.7)   # jaw width 0.3
    bs = {"eyeLookOutLeft": 0.4, "eyeLookInRight": 0.4, "eyeLookUpLeft": 0.2, "eyeLookUpRight": 0.2}
    g = geometry_from_landmarks(lm, bs)
    assert abs(g["jaw_width_ratio"] - 1.5) < 1e-9
    assert abs(g["gaze_x"] - 0.4) < 1e-9 and abs(g["gaze_y"] - 0.2) < 1e-9


def test_iris_ratio_absent_without_iris_landmarks():
    g = geometry_from_landmarks(np.zeros((468, 2)), {})
    assert g["iris_ratio"] is None


def test_rppg_skin_mask_uses_skin_pixels():
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    img[:, :] = (200, 140, 110)  # skin tone in YCbCr box
    lm = np.full((478, 2), 0.5)
    s = rppg_sample(img, lm)
    assert s["skin_fraction"] > 0.9
    assert abs(s["forehead_rgb"][0] - 200) < 1e-6


def test_autocorr_f0_finds_a_tone():
    sr = 16000
    t = np.arange(2048) / sr
    f0 = autocorr_f0(0.3 * np.sin(2 * np.pi * 200 * t), sr)
    assert abs(f0 - 200) < 5


def test_audio_tracker_silence_then_tone():
    sr = 16000
    t = np.arange(sr) / sr
    wav = np.concatenate([np.zeros(sr), 0.3 * np.sin(2 * np.pi * 150 * t)])
    ticks = AudioScalarTracker(wav, sr).ticks()
    assert ticks[0][0] == 50 and len(ticks) == 40
    first, last = ticks[5][1], ticks[-1][1]
    assert first["f0"] == 0 and first["pause_ratio"] == 1.0
    assert abs(last["f0"] - 150) < 5 and last["pause_ratio"] < 1.0


def test_attach_audio_uses_latest_tick_before_frame():
    frames = [{"ts": 0}, {"ts": 60}, {"ts": 120}]
    attach_audio(frames, [(50, {"f0": 1}), (100, {"f0": 2})])
    assert "audio" not in frames[0]
    assert frames[1]["audio"]["f0"] == 1 and frames[2]["audio"]["f0"] == 2


def test_transcript_window_seq_and_cap():
    w = TranscriptWindow()
    for word, ts in timed_words(" ".join(f"w{i}" for i in range(50)), 0, 5000):
        w.push(word, ts)
    snap = w.snapshot()
    assert len(snap["text"].split()) == 40 and snap["seq"] == 50
