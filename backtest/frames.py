"""Offline ports of the browser feature extractors (apps/overlay-web/js/*).

The live overlay computes every FeatureFrame in the browser. To backtest on recorded video we
must produce the *same* frames offline, so each function here mirrors one JS function line for
line. Keep them in sync when the browser side changes:

- ``head_pose_from_matrix``  <- mediapipe-extractor.js ``_headPose``
- ``geometry_from_landmarks`` <- mediapipe-extractor.js ``_geometry`` / ``_irisRatio``
- ``rppg_sample``            <- rppg-sampler.js ``sample`` / ``_roiMean``
- ``AudioScalarTracker``     <- audio-capture.js ``_tick`` / ``_autocorrF0`` / ``_f0Stddev``
- ``TranscriptWindow``       <- transcriber.js ``_onResult``

Pure numpy, no MediaPipe/OpenCV import, so it is unit-testable in CI.
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np

# Mirror of apps/overlay-web/js/schema.js USED_BLENDSHAPES.
USED_BLENDSHAPES = (
    "eyeBlinkLeft", "eyeBlinkRight", "eyeWideLeft", "eyeWideRight",
    "eyeLookInLeft", "eyeLookOutLeft", "eyeLookUpLeft", "eyeLookDownLeft",
    "eyeLookInRight", "eyeLookOutRight", "eyeLookUpRight", "eyeLookDownRight",
    "browInnerUp", "browDownLeft", "browDownRight",
    "mouthPressLeft", "mouthPressRight", "mouthPucker",
    "noseSneerLeft", "noseSneerRight",
    "mouthSmileLeft", "mouthSmileRight",
    "cheekSquintLeft", "cheekSquintRight",
    "eyeSquintLeft", "eyeSquintRight",
    "mouthStretchLeft", "mouthStretchRight",
    "mouthFrownLeft", "mouthFrownRight",
    "mouthShrugUpper", "mouthShrugLower",
    "mouthRollUpper", "mouthRollLower",
    "mouthDimpleLeft", "mouthDimpleRight",
    "browOuterUpLeft", "browOuterUpRight",
    "jawLeft", "jawRight", "jawForward", "jawOpen",
)

# Mirror of regions.js REGION_LANDMARKS.forehead and the cheek pair used by rppg-sampler.js.
FOREHEAD_LANDMARKS = (10, 67, 297)
CHEEK_LANDMARKS = (50, 280)


def head_pose_from_matrix(m4: np.ndarray | None) -> dict:
    """Yaw/pitch/roll in degrees from MediaPipe's 4x4 facial transformation matrix.

    The JS reads ``matrix.data`` column-major: data[k] == M[k % 4, k // 4].
    """
    if m4 is None:
        return {"yaw": 0.0, "pitch": 0.0, "roll": 0.0}
    m = np.asarray(m4, dtype=float).reshape(4, 4)

    def d(k: int) -> float:
        return float(m[k % 4, k // 4])

    yaw = math.degrees(math.atan2(d(8), d(10)))
    pitch = math.degrees(math.atan2(-d(9), math.hypot(d(8), d(10))))
    roll = math.degrees(math.atan2(d(1), d(5)))
    return {"yaw": yaw, "pitch": pitch, "roll": roll}


def _dist(lm: np.ndarray, a: int, b: int) -> float:
    return float(math.hypot(lm[a, 0] - lm[b, 0], lm[a, 1] - lm[b, 1]))


def iris_ratio(lm: np.ndarray) -> float | None:
    if lm.shape[0] < 478:
        return None

    def ring_mean(c: int, ring: tuple[int, ...]) -> float:
        return sum(_dist(lm, c, i) for i in ring) / len(ring)

    l_iris = ring_mean(468, (469, 470, 471, 472)) * 2
    r_iris = ring_mean(473, (474, 475, 476, 477)) * 2
    l_eye = _dist(lm, 33, 133) or 1e-6
    r_eye = _dist(lm, 362, 263) or 1e-6
    return ((l_iris / l_eye) + (r_iris / r_eye)) / 2


def geometry_from_landmarks(lm: np.ndarray, bs: dict) -> dict:
    """``lm`` is (N, >=2) normalized landmark x/y. Mirrors ``_geometry`` in the JS extractor."""
    eye_span = _dist(lm, 33, 263) or 1e-6
    jaw_width_ratio = _dist(lm, 172, 397) / eye_span
    gx = ((bs.get("eyeLookOutLeft", 0) or 0) + (bs.get("eyeLookInRight", 0) or 0)) - (
        (bs.get("eyeLookInLeft", 0) or 0) + (bs.get("eyeLookOutRight", 0) or 0))
    gy = ((bs.get("eyeLookUpLeft", 0) or 0) + (bs.get("eyeLookUpRight", 0) or 0)) - (
        (bs.get("eyeLookDownLeft", 0) or 0) + (bs.get("eyeLookDownRight", 0) or 0))
    return {
        "jaw_width_ratio": jaw_width_ratio,
        "gaze_x": gx / 2,
        "gaze_y": gy / 2,
        "iris_ratio": iris_ratio(lm),
    }


def _resize_nearest(img: np.ndarray, size: int = 64) -> np.ndarray:
    h, w = img.shape[:2]
    if h == 0 or w == 0:
        return np.zeros((size, size, 3), dtype=float)
    ys = (np.arange(size) * h / size).astype(int).clip(0, h - 1)
    xs = (np.arange(size) * w / size).astype(int).clip(0, w - 1)
    return img[ys][:, xs]


def _roi_mean(rgb: np.ndarray, lm: np.ndarray, idxs: tuple[int, ...]) -> tuple[list[float], float]:
    """Skin-masked ROI mean, mirroring rppg-sampler.js ``_roiMean`` (canvas draw -> 64x64)."""
    pts = [lm[i] for i in idxs if i < lm.shape[0]]
    if not pts:
        return [0.0, 0.0, 0.0], 0.0
    cx = sum(p[0] for p in pts) / len(pts)
    cy = sum(p[1] for p in pts) / len(pts)
    vh, vw = rgb.shape[:2]
    box_w, box_h = vw * 0.12, vh * 0.08
    sx = max(0.0, cx * vw - box_w / 2)
    sy = max(0.0, cy * vh - box_h / 2)
    x0, y0 = int(sx), int(sy)
    x1, y1 = int(min(vw, sx + box_w)), int(min(vh, sy + box_h))
    patch = _resize_nearest(rgb[y0:y1, x0:x1].astype(float))
    px = patch.reshape(-1, 3)
    r, g, b = px[:, 0], px[:, 1], px[:, 2]
    cb = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b
    mask = (cb >= 77) & (cb <= 127) & (cr >= 133) & (cr <= 173)
    n = px.shape[0]
    skin = int(mask.sum())
    frac = skin / n
    if skin >= n * 0.15:
        return px[mask].mean(axis=0).tolist(), frac
    return px.mean(axis=0).tolist(), frac


def rppg_sample(rgb: np.ndarray, lm: np.ndarray) -> dict:
    """``rgb`` is an HxWx3 uint8 RGB frame; ``lm`` normalized landmarks."""
    f_rgb, f_skin = _roi_mean(rgb, lm, FOREHEAD_LANDMARKS)
    c_rgb, c_skin = _roi_mean(rgb, lm, CHEEK_LANDMARKS)
    return {"forehead_rgb": f_rgb, "cheek_rgb": c_rgb, "skin_fraction": (f_skin + c_skin) / 2}


# ── Audio ────────────────────────────────────────────────────────────────────

FFT_SIZE = 2048
TICK_INTERVAL_MS = 50
SILENCE_THRESHOLD = 0.01
ENERGY_HISTORY_MS = 2000
F0_HISTORY_LEN = 20


def autocorr_f0(buf: np.ndarray, sample_rate: int) -> float:
    """Parabolic-interpolated autocorrelation pitch, 80–600 Hz. Mirrors ``_autocorrF0``."""
    n = len(buf)
    min_lag = int(math.floor(sample_rate / 600))
    max_lag = int(math.floor(sample_rate / 80))
    if n <= max_lag + 1:
        return 0.0
    full = np.correlate(buf, buf, mode="full")[n - 1:]  # full[lag] = sum buf[i]*buf[i+lag]
    seg = full[min_lag:max_lag + 1]
    best_lag = int(np.argmax(seg)) + min_lag
    best_corr = float(full[best_lag])
    y0 = float(full[best_lag - 1]) if best_lag > min_lag else best_corr
    y1 = best_corr
    y2 = float(full[best_lag + 1]) if best_lag < max_lag else best_corr
    denom = 2 * (2 * y1 - y0 - y2)
    refined = best_lag + (y0 - y2) / denom if denom != 0 else best_lag
    energy0 = float(full[0])
    if energy0 < 1e-8 or best_corr / energy0 < 0.2:
        return 0.0
    return sample_rate / refined


class AudioScalarTracker:
    """Replays a mono waveform through the browser's 50 ms analysis tick.

    ``ticks()`` returns [(ts_ms, {"f0","energy","pause_ratio","tremor"}), ...] so frames can
    attach the latest tick at or before their own timestamp, as the live loop does.
    """

    def __init__(self, samples: np.ndarray, sample_rate: int):
        self.samples = np.asarray(samples, dtype=np.float64)
        self.sample_rate = int(sample_rate)

    def ticks(self) -> list[tuple[int, dict]]:
        out: list[tuple[int, dict]] = []
        energy_hist: deque[tuple[int, float]] = deque()
        f0_hist: deque[float] = deque()
        dur_ms = int(len(self.samples) * 1000 / self.sample_rate)
        for ts in range(TICK_INTERVAL_MS, dur_ms + 1, TICK_INTERVAL_MS):
            end = int(ts * self.sample_rate / 1000)
            start = end - FFT_SIZE
            if start < 0:
                buf = np.concatenate([np.zeros(-start), self.samples[:end]])
            else:
                buf = self.samples[start:end]
            energy = float(np.sqrt(np.mean(buf * buf))) if len(buf) else 0.0
            energy_hist.append((ts, energy))
            while energy_hist and energy_hist[0][0] < ts - ENERGY_HISTORY_MS:
                energy_hist.popleft()
            silent = sum(1 for _, e in energy_hist if e < SILENCE_THRESHOLD)
            pause_ratio = silent / len(energy_hist) if energy_hist else 0.0
            f0 = autocorr_f0(buf, self.sample_rate) if energy >= SILENCE_THRESHOLD else 0.0
            if f0 > 0:
                f0_hist.append(f0)
                if len(f0_hist) > F0_HISTORY_LEN:
                    f0_hist.popleft()
            out.append((ts, {"f0": f0, "energy": energy, "pause_ratio": pause_ratio,
                             "tremor": f0_cv(list(f0_hist))}))
        return out


def f0_cv(hist: list[float]) -> float:
    if len(hist) < 3:
        return 0.0
    mean = sum(hist) / len(hist)
    if mean < 1:
        return 0.0
    var = sum((v - mean) ** 2 for v in hist) / len(hist)
    return math.sqrt(var) / mean


# ── Transcript ───────────────────────────────────────────────────────────────

WINDOW_WORDS = 40
WINDOW_MS = 12000


class TranscriptWindow:
    """Rolling word window with a seq that advances when the text changes (transcriber.js).

    Offline we have no word timings, so ``timed_words`` spreads a transcript's words evenly
    over the clip; the window then trims by age and count exactly as the browser does.
    """

    def __init__(self) -> None:
        self._words: list[tuple[str, int]] = []
        self.seq = 0
        self.text = ""

    def push(self, word: str, ts: int) -> None:
        self._words.append((word, ts))
        self._words = [w for w in self._words if w[1] >= ts - WINDOW_MS]
        if len(self._words) > WINDOW_WORDS:
            self._words = self._words[-WINDOW_WORDS:]
        text = " ".join(w for w, _ in self._words)
        if text != self.text:
            self.text = text
            self.seq += 1

    def snapshot(self) -> dict | None:
        return {"text": self.text, "seq": self.seq} if self.text else None


def timed_words(text: str, t0_ms: int, t1_ms: int) -> list[tuple[str, int]]:
    words = text.split()
    if not words:
        return []
    span = max(1, t1_ms - t0_ms)
    return [(w, t0_ms + int(span * (i + 1) / len(words))) for i, w in enumerate(words)]
