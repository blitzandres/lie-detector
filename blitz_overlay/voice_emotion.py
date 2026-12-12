"""Optional speech-emotion recognition with emotion2vec+ (off by default).

emotion2vec+ (Ma et al., ACL 2024 Findings; "plus" release) is the strongest openly
downloadable speech-emotion foundation model: one model, 9 classes, robust across
languages. We run it locally through FunASR. Weights are downloaded on first use into the
FunASR / ModelScope / Hugging Face cache — nothing is vendored into this repo.

Privacy: this is the one place where audio (not just scalars) reaches the engine. It only
happens when you opt in with ``BLITZ_OVERLAY_VOICE_EMOTION=emotion2vec``; the browser then
sends short 16 kHz mono chunks over the localhost WebSocket. Chunks are analyzed in memory
and dropped — never written to disk, never logged.

Install: ``pip install -e ".[emotion]"`` (pulls FunASR + PyTorch).
"""
from __future__ import annotations

import base64
import binascii
import os
from typing import Protocol

import numpy as np

from blitz_overlay.affect import map_emotion2vec

SAMPLE_RATE = 16_000
MAX_CHUNK_SECONDS = 8.0       # hard cap on one chunk (guards memory and latency)
MIN_CHUNK_SECONDS = 0.8       # shorter than this is too little speech to judge
MIN_SPEECH_RMS = 0.012        # below this the chunk is silence; skip the model

DEFAULT_MODEL = "iic/emotion2vec_plus_base"        # ModelScope id (FunASR default hub)
DEFAULT_HF_MODEL = "emotion2vec/emotion2vec_plus_base"


class SpeechEmotionModel(Protocol):
    name: str

    def predict(self, pcm: np.ndarray) -> dict[str, float] | None:
        """16 kHz mono float32 in [-1, 1] -> canonical emotion probabilities (or None)."""


class Emotion2VecModel:
    """Thin, lazily-loaded FunASR wrapper around emotion2vec+ (base / large / seed)."""

    def __init__(self, model_id: str | None = None, hub: str | None = None):
        self.hub = (hub or os.getenv("BLITZ_OVERLAY_VOICE_EMOTION_HUB", "ms")).lower()
        default = DEFAULT_HF_MODEL if self.hub == "hf" else DEFAULT_MODEL
        self.model_id = model_id or os.getenv("BLITZ_OVERLAY_VOICE_EMOTION_MODEL", default)
        self.name = self.model_id.split("/")[-1]
        self._model = None

    def _load(self):
        if self._model is None:
            try:
                from funasr import AutoModel  # heavy import, only when actually enabled
            except ImportError as exc:  # pragma: no cover - depends on optional extra
                raise RuntimeError(
                    'Voice emotion needs the optional extra: pip install -e ".[emotion]"') from exc
            self._model = AutoModel(model=self.model_id, hub=self.hub, disable_update=True)
        return self._model

    def predict(self, pcm: np.ndarray) -> dict[str, float] | None:
        res = self._load().generate(pcm, granularity="utterance", extract_embedding=False)
        if not res:
            return None
        first = res[0]
        return map_emotion2vec(list(first.get("labels", [])), [float(s) for s in first.get("scores", [])])


def decode_pcm16(b64: str, max_samples: int) -> np.ndarray | None:
    """Base64 little-endian int16 PCM -> float32 [-1, 1]. None on malformed or oversized input."""
    if not isinstance(b64, str) or not b64:
        return None
    if len(b64) > (max_samples * 2) * 4 // 3 + 8:
        return None
    try:
        raw = base64.b64decode(b64, validate=True)
    except (binascii.Error, ValueError):
        return None
    if len(raw) < 2 or len(raw) % 2:
        return None
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0


class VoiceEmotionAnalyzer:
    """Validates and gates incoming chunks, then asks the model for an emotion reading."""

    def __init__(self, model: SpeechEmotionModel, min_rms: float = MIN_SPEECH_RMS):
        self.model = model
        self.min_rms = min_rms

    @property
    def name(self) -> str:
        return getattr(self.model, "name", "speech-emotion")

    def analyze(self, pcm_b64: str, sample_rate: int) -> dict | None:
        """Return {"probs", "confidence", "dominant", "model"} or None (silence / bad input)."""
        try:
            if int(sample_rate or 0) != SAMPLE_RATE:
                return None
        except (TypeError, ValueError):
            return None
        pcm = decode_pcm16(pcm_b64, max_samples=int(SAMPLE_RATE * MAX_CHUNK_SECONDS))
        if pcm is None or pcm.size < SAMPLE_RATE * MIN_CHUNK_SECONDS:
            return None
        if float(np.sqrt(np.mean(pcm * pcm))) < self.min_rms:
            return None
        probs = self.model.predict(pcm)
        if not probs:
            return None
        dominant = max(probs, key=probs.get)
        return {"probs": probs, "confidence": probs[dominant], "dominant": dominant, "model": self.name}


def make_voice_emotion_from_env() -> VoiceEmotionAnalyzer | None:
    """Enabled only with BLITZ_OVERLAY_VOICE_EMOTION=emotion2vec (default: off)."""
    choice = os.getenv("BLITZ_OVERLAY_VOICE_EMOTION", "").strip().lower()
    if choice in ("emotion2vec", "emotion2vec_plus", "1", "on", "true"):
        return VoiceEmotionAnalyzer(Emotion2VecModel())
    return None
