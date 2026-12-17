"""Transcript with word timestamps (faster-whisper) and speaker labels (SpeechBrain ECAPA)."""

from __future__ import annotations

import numpy as np

# Whisper tends to drop "um" and "uh"; a prompt written with fillers is the documented way to keep them.
FILLER_PROMPT = "Umm, let me think, uh, like, hmm... Okay, so, um, here's what I, uh, think."
LOW_CONFIDENCE = 0.5


def transcribe(wav_path: str, model: str = "large-v3", language: str | None = None) -> dict:
    from faster_whisper import WhisperModel

    m = WhisperModel(model, device="cpu", compute_type="int8")
    segments, info = m.transcribe(str(wav_path), word_timestamps=True, language=language,
                                  initial_prompt=FILLER_PROMPT, condition_on_previous_text=False, beam_size=5)
    words = []
    for seg in segments:
        for w in seg.words or []:
            words.append({"w": w.word.strip(), "start": round(float(w.start), 2), "end": round(float(w.end), 2),
                          "p": round(float(w.probability), 3), "clear": bool(w.probability >= LOW_CONFIDENCE)})
    return {"model": model, "language": info.language, "words": words}


def speech_windows(words: list[dict], win: float = 1.5, hop: float = 0.75) -> list[tuple[float, float]]:
    out = []
    for w in words:
        a, b = w["start"], max(w["end"], w["start"] + 0.2)
        t = a
        while t < b:
            out.append((round(t, 2), round(t + win, 2)))
            t += hop
    return sorted(set(out))


def ecapa_embeddings(wav_path: str, windows: list[tuple[float, float]]) -> np.ndarray:
    import torch
    import torchaudio
    from speechbrain.inference.speaker import EncoderClassifier

    enc = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb", run_opts={"device": "cpu"})
    wav, sr = torchaudio.load(str(wav_path))
    if sr != 16000:
        wav = torchaudio.functional.resample(wav, sr, 16000)
    wav = wav.mean(0)
    embs = []
    with torch.no_grad():
        for a, b in windows:
            seg = wav[int(a * 16000): int(b * 16000)]
            if seg.numel() < 8000:
                seg = torch.nn.functional.pad(seg, (0, 8000 - seg.numel()))
            embs.append(enc.encode_batch(seg[None]).squeeze().numpy())
    e = np.stack(embs)
    return e / np.linalg.norm(e, axis=1, keepdims=True)


def cluster_two(embs: np.ndarray) -> np.ndarray:
    from sklearn.cluster import AgglomerativeClustering

    if len(embs) < 2:
        return np.zeros(len(embs), dtype=int)
    return AgglomerativeClustering(n_clusters=2, metric="cosine", linkage="average").fit_predict(embs)


def label_words(words: list[dict], windows: list[tuple[float, float]], labels: np.ndarray) -> list[dict]:
    """Each word takes the speaker whose windows overlap it most."""
    for w in words:
        score = {}
        for (a, b), lab in zip(windows, labels, strict=False):
            ov = min(b, w["end"]) - max(a, w["start"])
            if ov > 0:
                score[int(lab)] = score.get(int(lab), 0.0) + ov
        w["cluster"] = max(score, key=score.get) if score else None
    return words
