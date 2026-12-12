"""Local model cache for the overlay (``blitz-overlay --fetch-models``).

By default the browser fetches the face-emotion ONNX straight from its upstream host. Running
``blitz-overlay --fetch-models`` downloads it once into ``models/`` (gitignored), verifies its
SHA-256, and from then on the overlay serves it from localhost — fully offline after that.
"""
from __future__ import annotations

import hashlib
import shutil
import tempfile
import urllib.request
from pathlib import Path

from blitz_overlay.config import (
    FACE_EMOTION_MODEL_FILE,
    FACE_EMOTION_MODEL_SHA256,
    FACE_EMOTION_MODEL_URL,
)


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def local_face_model(models_dir: str | Path) -> Path | None:
    """The cached face model, only if present and intact."""
    path = Path(models_dir) / FACE_EMOTION_MODEL_FILE
    if path.is_file() and sha256_of(path) == FACE_EMOTION_MODEL_SHA256:
        return path
    return None


def fetch_face_model(models_dir: str | Path, url: str = FACE_EMOTION_MODEL_URL) -> Path:
    """Download + verify the face-emotion model into models_dir. Idempotent."""
    target_dir = Path(models_dir)
    existing = local_face_model(target_dir)
    if existing:
        return existing
    target_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target_dir, suffix=".part", delete=False) as tmp:
        tmp_path = Path(tmp.name)
        with urllib.request.urlopen(url, timeout=60) as resp:  # noqa: S310 - fixed https URL
            shutil.copyfileobj(resp, tmp)
    digest = sha256_of(tmp_path)
    if digest != FACE_EMOTION_MODEL_SHA256:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(f"Face-emotion model checksum mismatch ({digest}); not installed.")
    final = target_dir / FACE_EMOTION_MODEL_FILE
    tmp_path.replace(final)
    return final
