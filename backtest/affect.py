"""Offline port of the browser's face-emotion path (apps/overlay-web/js/emotion-*.js).

The live overlay crops the face from MediaPipe's 478 landmarks (padded square), resizes it to
224x224 RGB, ImageNet-normalizes it and runs HSEmotion ``enet_b0_8_va_mtl`` at ~5 Hz. Each
reading is attached to outgoing feature frames for up to 1 s. This module does the same from a
video file, so the upgraded engine's ``visual.masked_affect`` cue and its emotion readout can be
scored offline.

The model runs through OpenCV's DNN module (already a harness dependency) instead of
onnxruntime-web. Same ONNX file, same checksum as ``blitz_overlay.config``.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

FACE_LABELS = ("anger", "contempt", "disgust", "fear", "happiness", "neutral", "sadness", "surprise")
FACE_INPUT = 224
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
INFER_EVERY_MS = 200   # emotion-face.js
FRESH_MS = 1000        # emotion-face.js: older readings are not attached to frames
MODEL_NAME = "hsemotion-enet_b0_8_va_mtl"


def face_crop_box(lm_xy: np.ndarray, w: int, h: int, pad: float = 0.12):
    """Port of emotion-math.js faceCropBox. lm_xy: (N, 2) normalized landmarks."""
    if lm_xy is None or not len(lm_xy) or not w or not h:
        return None
    min_x, min_y = lm_xy.min(axis=0)
    max_x, max_y = lm_xy.max(axis=0)
    bw, bh = (max_x - min_x) * w, (max_y - min_y) * h
    if not (bw > 8 and bh > 8):
        return None
    side = max(bw, bh) * (1 + 2 * pad)
    cx, cy = (min_x + max_x) / 2 * w, (min_y + max_y) / 2 * h
    size = min(side, w, h)
    x = max(0.0, min(w - size, cx - size / 2))
    y = max(0.0, min(h - size, cy - size / 2))
    return x, y, size


def crop_tensor(rgb: np.ndarray, box) -> np.ndarray:
    """Crop + resize to 224 + ImageNet normalize -> NCHW float32 (rgbaToTensor)."""
    import cv2

    x, y, size = box
    x0, y0 = int(round(x)), int(round(y))
    s = max(1, int(round(size)))
    patch = rgb[y0:y0 + s, x0:x0 + s]
    patch = cv2.resize(patch, (FACE_INPUT, FACE_INPUT), interpolation=cv2.INTER_LINEAR)
    t = (patch.astype(np.float32) / 255.0 - MEAN) / STD
    return np.ascontiguousarray(t.transpose(2, 0, 1)[None])


def softmax(v: np.ndarray) -> np.ndarray:
    e = np.exp(v - v.max())
    return e / e.sum()


def decode_output(out) -> dict | None:
    """Port of emotion-math.js decodeFaceOutput."""
    arr = np.asarray(out, dtype=np.float64).ravel()
    if arr.size < len(FACE_LABELS):
        return None
    p = softmax(arr[:len(FACE_LABELS)])
    probs = {k: float(v) for k, v in zip(FACE_LABELS, p, strict=True)}
    has_va = arr.size >= len(FACE_LABELS) + 2

    def clamp(v: float) -> float:
        return float(max(-1.0, min(1.0, v))) if np.isfinite(v) else 0.0
    return {
        "probs": probs,
        "valence": clamp(arr[len(FACE_LABELS)]) if has_va else None,
        "arousal": clamp(arr[len(FACE_LABELS) + 1]) if has_va else None,
    }


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_emotion_model(cache_dir: Path) -> Path:
    """Download the face-emotion ONNX the overlay uses and check the pinned checksum."""
    from backtest.common import download
    from blitz_overlay.config import FACE_EMOTION_MODEL_SHA256, FACE_EMOTION_MODEL_URL

    path = Path(cache_dir) / "enet_b0_8_va_mtl.onnx"
    if not path.exists():
        download(FACE_EMOTION_MODEL_URL, path)
    digest = sha256(path)
    if digest != FACE_EMOTION_MODEL_SHA256:
        path.unlink()
        raise RuntimeError(f"face-emotion model checksum mismatch: {digest}")
    return path


class FaceEmotionModel:
    def __init__(self, onnx_path: Path):
        import cv2

        self._net = cv2.dnn.readNetFromONNX(str(onnx_path))

    def infer(self, tensor: np.ndarray) -> dict | None:
        self._net.setInput(tensor)
        return decode_output(self._net.forward())


class AffectExtractor:
    """Runs landmarks + the emotion model at the browser's ~5 Hz cadence over one video."""

    def __init__(self, landmarker_path: Path, emotion_path: Path):
        from mediapipe.tasks.python import BaseOptions, vision

        self._vision = vision
        self._opts = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(landmarker_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
        )
        self.model = FaceEmotionModel(emotion_path)

    def readings(self, video: Path) -> list[dict]:
        """[{ts, probs, valence, arousal}] — one per inference, like FaceEmotion.latest."""
        import cv2
        import mediapipe as mp

        cap = cv2.VideoCapture(str(video))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        if not (1.0 <= fps <= 240.0):
            fps = 30.0
        out: list[dict] = []
        last_run = -1e18
        with self._vision.FaceLandmarker.create_from_options(self._opts) as landmarker:
            idx = 0
            while True:
                ok, bgr = cap.read()
                if not ok:
                    break
                ts = int(round(idx * 1000.0 / fps))
                idx += 1
                if ts - last_run < INFER_EVERY_MS:
                    continue
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                res = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)
                if not res.face_landmarks:
                    continue
                lm = np.array([[p.x, p.y] for p in res.face_landmarks[0]], dtype=float)
                box = face_crop_box(lm, rgb.shape[1], rgb.shape[0])
                if box is None:
                    continue
                last_run = ts
                decoded = self.model.infer(crop_tensor(rgb, box))
                if decoded:
                    out.append({"ts": ts, **decoded})
        cap.release()
        return out


def attach_affect(frames: list[dict], readings: list[dict]) -> None:
    """Give each face frame the latest reading at or before it, if under FRESH_MS old."""
    j = -1
    for f in frames:
        while j + 1 < len(readings) and readings[j + 1]["ts"] <= f["ts"]:
            j += 1
        f.pop("affect", None)
        if j >= 0 and f.get("face_present") and f["ts"] - readings[j]["ts"] <= FRESH_MS:
            r = readings[j]
            f["affect"] = {"probs": r["probs"], "valence": r["valence"],
                           "arousal": r["arousal"], "model": MODEL_NAME}


def clip_probs(readings: list[dict]) -> dict[str, float] | None:
    """Mean face-model probabilities over a clip."""
    if not readings:
        return None
    return {k: float(np.mean([r["probs"][k] for r in readings])) for k in FACE_LABELS}


# ── batch extraction ────────────────────────────────────────────────────────────
_WORKER: AffectExtractor | None = None


def _init_worker(landmarker: str, emotion: str) -> None:
    import cv2

    cv2.setNumThreads(1)
    global _WORKER
    _WORKER = AffectExtractor(Path(landmarker), Path(emotion))


def _one(args: tuple[str, str]) -> tuple[str, str | None]:
    import gzip
    import json

    video, out = args
    try:
        readings = _WORKER.readings(Path(video))  # type: ignore[union-attr]
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(out + ".tmp")
        with gzip.open(tmp, "wt") as fh:
            json.dump({"video": video, "model": MODEL_NAME, "readings": readings}, fh,
                      separators=(",", ":"))
        tmp.replace(out)
        return video, None
    except Exception as exc:  # keep going
        return video, f"{type(exc).__name__}: {exc}"


def extract_affect_many(jobs, landmarker: Path, emotion: Path, workers: int = 4,
                        progress_every: int = 500) -> list[tuple[str, str]]:
    import multiprocessing as mpc

    todo = [(str(v), str(o)) for v, o in jobs if not Path(o).exists()]
    failures: list[tuple[str, str]] = []
    if not todo:
        return failures
    ctx = mpc.get_context("spawn")
    with ctx.Pool(workers, initializer=_init_worker, initargs=(str(landmarker), str(emotion))) as pool:
        for i, (video, err) in enumerate(pool.imap_unordered(_one, todo, chunksize=8), 1):
            if err:
                failures.append((video, err))
            if progress_every and i % progress_every == 0:
                print(f"  affect {i}/{len(todo)}", flush=True)
    return failures


def load_readings(path: Path) -> list[dict]:
    import gzip
    import json

    with gzip.open(path, "rt") as fh:
        return json.load(fh)["readings"]
