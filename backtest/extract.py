"""Recorded video -> the FeatureFrame dicts the browser would have sent.

Uses the same MediaPipe FaceLandmarker model as the browser (float16 face_landmarker.task,
blendshapes + transformation matrix) and the ports in ``backtest.frames``. Audio is decoded
with ffmpeg and replayed through the browser's 50 ms Web Audio tick.

Heavy deps (mediapipe, opencv-python-headless, an ffmpeg binary) are imported lazily so the
rest of the package and its tests run without them. Install with ``pip install -e ".[backtest]"``.

Raw video never leaves this function: the cache holds feature vectors only, the same privacy
contract as the live overlay.
"""
from __future__ import annotations

import gzip
import json
import shutil
import subprocess
import urllib.request
from pathlib import Path

import numpy as np

from backtest.frames import (
    USED_BLENDSHAPES,
    AudioScalarTracker,
    geometry_from_landmarks,
    head_pose_from_matrix,
    rppg_sample,
)

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/1/face_landmarker.task")
AUDIO_RATE = 16_000


def ensure_model(cache_dir: Path) -> Path:
    path = Path(cache_dir) / "face_landmarker.task"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(MODEL_URL, path)
    return path


def decode_audio(video: Path, rate: int = AUDIO_RATE) -> np.ndarray | None:
    """Mono float32 PCM in [-1, 1] via ffmpeg, or None if the file has no audio."""
    if shutil.which("ffmpeg") is None:
        return None
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-i", str(video), "-vn", "-ac", "1",
           "-ar", str(rate), "-f", "f32le", "-"]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0 or not proc.stdout:
        return None
    return np.frombuffer(proc.stdout, dtype=np.float32)


class VideoExtractor:
    """One instance per worker process; reuse across clips (model load is the slow part)."""

    def __init__(self, model_path: Path):
        from mediapipe.tasks.python import BaseOptions, vision

        self._vision = vision
        self._opts = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
        )

    def extract(self, video: Path, with_audio: bool = True, with_rppg: bool = True) -> dict:
        import cv2
        import mediapipe as mp

        cap = cv2.VideoCapture(str(video))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        if not (1.0 <= fps <= 240.0):
            fps = 30.0
        frames: list[dict] = []
        # A fresh landmarker per clip: VIDEO mode requires monotonically increasing timestamps.
        with self._vision.FaceLandmarker.create_from_options(self._opts) as landmarker:
            idx = 0
            while True:
                ok, bgr = cap.read()
                if not ok:
                    break
                ts = int(round(idx * 1000.0 / fps))
                idx += 1
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                res = landmarker.detect_for_video(image, ts)
                if not res.face_landmarks:
                    frames.append({"ts": ts, "face_present": False, "confidence": 0.0})
                    continue
                lm = np.array([[p.x, p.y] for p in res.face_landmarks[0]], dtype=float)
                bs = {}
                if res.face_blendshapes:
                    bs = {c.category_name: float(c.score) for c in res.face_blendshapes[0]
                          if c.category_name in USED_BLENDSHAPES}
                matrix = (res.facial_transformation_matrixes[0]
                          if res.facial_transformation_matrixes else None)
                frame = {
                    "ts": ts,
                    "face_present": True,
                    "confidence": 0.9,  # the browser hard-codes 0.9 for a detected face
                    "blendshapes": bs,
                    "head_pose": head_pose_from_matrix(matrix),
                    "geometry": geometry_from_landmarks(lm, bs),
                }
                if with_rppg:
                    frame["rppg"] = rppg_sample(rgb, lm)
                frames.append(frame)
        cap.release()

        if with_audio and frames:
            pcm = decode_audio(video)
            if pcm is not None and len(pcm):
                ticks = AudioScalarTracker(pcm, AUDIO_RATE).ticks()
                attach_audio(frames, ticks)
        dur = frames[-1]["ts"] if frames else 0
        return {"video": str(video), "fps": fps, "duration_ms": dur, "frames": frames}


def attach_audio(frames: list[dict], ticks: list[tuple[int, dict]]) -> None:
    """Give each frame the latest audio tick at or before it (the live loop's behaviour)."""
    j = -1
    for f in frames:
        while j + 1 < len(ticks) and ticks[j + 1][0] <= f["ts"]:
            j += 1
        if j >= 0:
            f["audio"] = dict(ticks[j][1])


def save_features(path: Path, feats: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with gzip.open(tmp, "wt") as fh:
        json.dump(feats, fh, separators=(",", ":"))
    tmp.replace(path)


def load_features(path: Path) -> dict:
    with gzip.open(path, "rt") as fh:
        return json.load(fh)


_WORKER: VideoExtractor | None = None


def _init_worker(model_path: str) -> None:
    global _WORKER
    _WORKER = VideoExtractor(Path(model_path))


def _extract_one(args: tuple[str, str]) -> tuple[str, str | None]:
    video, out = args
    try:
        feats = _WORKER.extract(Path(video))  # type: ignore[union-attr]
        save_features(Path(out), feats)
        return video, None
    except Exception as exc:  # keep going; report failures at the end
        return video, f"{type(exc).__name__}: {exc}"


def extract_many(jobs: list[tuple[Path, Path]], model_path: Path, workers: int = 4,
                 progress_every: int = 100) -> list[tuple[str, str]]:
    """Extract every (video, cache_path) pair not already cached. Returns failures."""
    import multiprocessing as mpc

    todo = [(str(v), str(o)) for v, o in jobs if not Path(o).exists()]
    failures: list[tuple[str, str]] = []
    if not todo:
        return failures
    ctx = mpc.get_context("spawn")
    with ctx.Pool(workers, initializer=_init_worker, initargs=(str(model_path),)) as pool:
        for i, (video, err) in enumerate(pool.imap_unordered(_extract_one, todo, chunksize=4), 1):
            if err:
                failures.append((video, err))
            if progress_every and i % progress_every == 0:
                print(f"  extracted {i}/{len(todo)}", flush=True)
    return failures
