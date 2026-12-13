"""Typed config loaded from environment / .env (READINESS #16). No secrets needed in Stage 1."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _load_dotenv(path: str = ".env") -> None:
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip())


# Face-emotion model (HSEmotion enet_b0_8_va_mtl, Apache-2.0 code). The browser downloads it at
# runtime; weights are never committed. `blitz-overlay --fetch-models` caches it locally instead.
FACE_EMOTION_MODEL_FILE = "enet_b0_8_va_mtl.onnx"
FACE_EMOTION_MODEL_URL = (
    "https://raw.githubusercontent.com/HSE-asavchenko/face-emotion-recognition/main/"
    "models/affectnet_emotions/onnx/enet_b0_8_va_mtl.onnx"
)
FACE_EMOTION_MODEL_SHA256 = "c43e056ad388d4a8dc911832b8291435b2af537f967e5870ebd731574ec7e812"


@dataclass
class OverlayConfig:
    host: str = "127.0.0.1"
    port: int = 8000
    gate: float = 0.65
    baseline_seconds: int = 90
    open_browser: bool = True
    log_dir: str = "logs"
    face_emotion: bool = True
    face_emotion_model_url: str = FACE_EMOTION_MODEL_URL
    models_dir: str = "models"
    engine: str = "v2"  # "v2" evidence-shaped engine (default) or "v1" for the original rules

    @classmethod
    def from_env(cls) -> OverlayConfig:
        _load_dotenv()
        return cls(
            host=os.environ.get("BLITZ_OVERLAY_HOST", "127.0.0.1"),
            port=int(os.environ.get("BLITZ_OVERLAY_PORT", "8000")),
            gate=float(os.environ.get("BLITZ_OVERLAY_GATE", "0.65")),
            baseline_seconds=int(os.environ.get("BLITZ_OVERLAY_BASELINE_SECONDS", "90")),
            open_browser=os.environ.get("BLITZ_OVERLAY_OPEN_BROWSER", "1") == "1",
            log_dir=os.environ.get("BLITZ_OVERLAY_LOG_DIR", "logs"),
            face_emotion=os.environ.get("BLITZ_OVERLAY_FACE_EMOTION", "1") == "1",
            face_emotion_model_url=os.environ.get("BLITZ_OVERLAY_FACE_EMOTION_MODEL_URL", FACE_EMOTION_MODEL_URL),
            models_dir=os.environ.get("BLITZ_OVERLAY_MODELS_DIR", "models"),
            engine=os.environ.get("BLITZ_OVERLAY_ENGINE", "v2"),
        )
