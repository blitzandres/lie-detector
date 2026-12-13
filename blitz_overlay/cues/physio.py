"""rPPG heart-rate cue — the physiological family voter (spec §11)."""
from __future__ import annotations

from collections import deque

from blitz_overlay.cues.base import CueDetector
from blitz_overlay.rppg import analyze_pulse, estimate_bpm
from blitz_overlay.schemas import FeatureFrame

WINDOW_SECONDS = 10
ESTIMATE_EVERY_MS = 1000  # recompute BPM at most once per second


class RppgHeartRate(CueDetector):
    cue_id = "physio.heart_rate"
    direction = 1  # elevated HR is the suspicious direction (autonomic arousal)

    def __init__(self, fps: float = 30.0, method: str = "pos") -> None:
        super().__init__()
        self.fps = fps
        self.method = method  # "pos" (v2: POS, multi-ROI, SNR-gated) or "chrom" (v1)
        self._buf: deque[tuple[int, list[float]]] = deque()  # (ts, [r,g,b]) forehead ROI
        self._cheek: deque[list[float] | None] = deque()      # cheek ROI, aligned with _buf
        self._last_estimate_ts = -ESTIMATE_EVERY_MS
        self._last_bpm: float | None = None
        self._last_appended_ts: int = -1  # deduplicates calls at the same timestamp
        self.last_pulse: dict | None = None  # v2 detail for the UI: bpm, snr_db, quality, wave

    def measure(self, frame: FeatureFrame) -> float | None:
        if not frame.rppg or "forehead_rgb" not in frame.rppg:
            return None
        now = frame.ts
        if now != self._last_appended_ts:
            self._buf.append((now, [float(c) for c in frame.rppg["forehead_rgb"]]))
            cheek = frame.rppg.get("cheek_rgb")
            self._cheek.append([float(c) for c in cheek] if cheek and len(cheek) == 3 else None)
            self._last_appended_ts = now
        cutoff = now - WINDOW_SECONDS * 1000
        while self._buf and self._buf[0][0] < cutoff:
            self._buf.popleft()
            self._cheek.popleft()
        if now - self._last_estimate_ts < ESTIMATE_EVERY_MS:
            return self._last_bpm
        self._last_estimate_ts = now
        samples = [rgb for _, rgb in self._buf]
        if self.method == "chrom":
            self._last_bpm = estimate_bpm(samples, fps=self.fps)
            return self._last_bpm
        ts = [t for t, _ in self._buf]
        rois = [samples]
        if all(c is not None for c in self._cheek):
            rois.append(list(self._cheek))
        self.last_pulse = analyze_pulse(rois, ts)
        self._last_bpm = self.last_pulse["bpm"] if self.last_pulse else None
        return self._last_bpm

    def quality(self, frame: FeatureFrame) -> float:
        base = super().quality(frame)
        fill = min(1.0, len(self._buf) / (WINDOW_SECONDS * self.fps))
        # Skin-aware: down-weight when little real skin was sampled in the ROI (hair/glasses/
        # shadow). skin_fraction comes from the browser's per-pixel skin mask; absent -> 1.0.
        skin = 1.0
        if frame.rppg:
            skin = max(0.0, min(1.0, float(frame.rppg.get("skin_fraction", 1.0))))
        snr_q = 1.0
        if self.method != "chrom":
            snr_q = 0.5 + 0.5 * (self.last_pulse or {}).get("quality", 0.0)
        return base * fill * skin * snr_q
