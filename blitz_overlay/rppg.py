"""rPPG heart-rate estimation from ROI mean-RGB time series (CHROM method).

The browser samples forehead/cheek ROI mean color each frame and streams it. The engine
buffers ~10s and estimates BPM by band-limited spectral peak-picking on the CHROM signal.
Pure DSP, CPU-only, numpy (EXECUTION_ARCHITECTURE B.2). This is the second independent
family — without it the two-gate can never FLAG (spec §11).
"""
from __future__ import annotations

import numpy as np

MIN_SAMPLES = 64
HR_LOW_HZ = 0.7   # 42 bpm
HR_HIGH_HZ = 4.0  # 240 bpm
# Honest gate: only report a BPM when the spectral peak genuinely dominates the band
# (a real periodic pulse). On noisy / motion-corrupted webcam input the peak is not
# dominant → return None (abstain) rather than dress up noise as a heart rate.
MIN_PEAK_SNR = 6.0  # peak magnitude ÷ band-median magnitude


def chrom_signal(rgb_samples: list[list[float]]) -> list[float]:
    """De Haan & Jeanne CHROM: combine normalized RGB into a pulse signal."""
    arr = np.asarray(rgb_samples, dtype=float)  # (N, 3)
    mean = arr.mean(axis=0)
    mean[mean == 0] = 1.0
    norm = arr / mean
    r, g, b = norm[:, 0], norm[:, 1], norm[:, 2]
    x = 3 * r - 2 * g
    y = 1.5 * r + g - 1.5 * b
    sx, sy = x.std(), y.std()
    alpha = (sx / sy) if sy > 1e-9 else 1.0
    signal = x - alpha * y
    return signal.tolist()


def estimate_bpm(rgb_samples: list[list[float]], fps: float) -> float | None:
    """Return dominant heart-rate (bpm) within the physiological band, or None."""
    if len(rgb_samples) < MIN_SAMPLES or fps <= 0:
        return None
    sig = np.asarray(chrom_signal(rgb_samples), dtype=float)
    sig = sig - sig.mean()
    if sig.std() < 1e-9:
        return None
    windowed = sig * np.hanning(len(sig))
    spectrum = np.abs(np.fft.rfft(windowed))
    freqs = np.fft.rfftfreq(len(sig), d=1.0 / fps)
    band = (freqs >= HR_LOW_HZ) & (freqs <= HR_HIGH_HZ)
    if not band.any():
        return None
    band_spectrum = spectrum[band]
    peak_idx = int(np.argmax(band_spectrum))
    peak = float(band_spectrum[peak_idx])
    median = float(np.median(band_spectrum))
    # Abstain unless the pulse peak clearly dominates — honest "no lock" on noisy webcam input.
    if median <= 1e-9 or peak / median < MIN_PEAK_SNR:
        return None
    peak_freq = freqs[band][peak_idx]
    return float(peak_freq * 60.0)


# ── Engine v2: POS + multi-ROI fusion + honest SNR ─────────────────────────────────────────
# Wang, den Brinker, Stuijk & de Haan (2017), "Algorithmic principles of remote PPG" (POS).
# POS projects normalized RGB onto the plane orthogonal to skin tone, which is more robust to
# motion and lighting than CHROM, and remains the strongest training-free method in recent
# benchmarks (rPPG-Toolbox, NeurIPS 2023; unsupervised baselines in 2025 rPPG surveys). It
# needs no model weights, so it runs anywhere.

POS_WINDOW_S = 1.6           # overlap-add window (Wang et al. 2017)
SNR_MIN_DB = 1.5             # abstain below this (de Haan & Jeanne 2013 SNR definition)
RESAMPLE_HZ = 30.0


def resample_uniform(ts_ms: list[float], values: np.ndarray, hz: float = RESAMPLE_HZ
                     ) -> tuple[np.ndarray, float]:
    """Linear-resample an irregular (ts, value) series onto a uniform grid.

    Browser frame times jitter (requestAnimationFrame, dropped frames); v1 assumed a fixed 30 fps,
    which skews the frequency axis whenever the real rate differs.
    """
    t = (np.asarray(ts_ms, dtype=float) - float(ts_ms[0])) / 1000.0
    if len(t) < 2 or t[-1] <= 0:
        return values, hz
    grid = np.arange(0.0, t[-1], 1.0 / hz)
    if values.ndim == 1:
        return np.interp(grid, t, values), hz
    cols = [np.interp(grid, t, values[:, k]) for k in range(values.shape[1])]
    return np.stack(cols, axis=1), hz


def pos_signal(rgb: np.ndarray, fps: float, window_s: float = POS_WINDOW_S) -> np.ndarray:
    """POS pulse signal from an (N, 3) RGB array, with overlap-add over short windows."""
    n = len(rgb)
    w = max(2, int(round(window_s * fps)))
    h = np.zeros(n)
    if n < w:
        return h
    proj = np.array([[0.0, 1.0, -1.0], [-2.0, 1.0, 1.0]])
    for start in range(0, n - w + 1):
        seg = rgb[start:start + w]
        mean = seg.mean(axis=0)
        if np.any(mean <= 1e-9):
            continue
        cn = (seg / mean).T                     # (3, w)
        s = proj @ cn                           # (2, w)
        s1, s2 = s[0], s[1]
        sd2 = s2.std()
        alpha = (s1.std() / sd2) if sd2 > 1e-12 else 0.0
        p = s1 + alpha * s2
        h[start:start + w] += p - p.mean()
    return h


def _spectrum(sig: np.ndarray, fps: float) -> tuple[np.ndarray, np.ndarray]:
    sig = sig - sig.mean()
    # Remove slow drift (lighting, breathing) with a 1 s moving-average detrend.
    k = max(1, int(fps))
    if len(sig) > 2 * k:
        trend = np.convolve(sig, np.ones(k) / k, mode="same")
        sig = sig - trend
    nfft = max(2048, 1 << int(np.ceil(np.log2(len(sig)))))
    spec = np.abs(np.fft.rfft(sig * np.hanning(len(sig)), n=nfft)) ** 2
    freqs = np.fft.rfftfreq(nfft, d=1.0 / fps)
    return freqs, spec


def snr_db(freqs: np.ndarray, power: np.ndarray, f0: float) -> float:
    """de Haan & Jeanne SNR: power near f0 and its first harmonic vs the rest of the band."""
    band = (freqs >= HR_LOW_HZ) & (freqs <= HR_HIGH_HZ * 2)
    near = (np.abs(freqs - f0) <= 0.1) | (np.abs(freqs - 2 * f0) <= 0.2)
    sig = float(power[band & near].sum())
    noise = float(power[band & ~near].sum())
    if sig <= 0 or noise <= 0:
        return -99.0
    return 10.0 * float(np.log10(sig / noise))


def analyze_pulse(rois: list[list[list[float]]], ts_ms: list[float],
                  weights: list[float] | None = None) -> dict | None:
    """Heart rate from one or more skin ROIs (forehead, cheeks), fused by signal quality.

    Returns {"bpm", "snr_db", "quality", "rois_used", "wave"} or None when there is no
    trustworthy pulse (too short, flat, or SNR below ``SNR_MIN_DB``). ``wave`` is the last
    ~4 s of the fused pulse signal, normalized to [-1, 1], for display.
    """
    if len(ts_ms) < MIN_SAMPLES:
        return None
    spectra = []
    waves = []
    fps = RESAMPLE_HZ
    for i, roi in enumerate(rois):
        arr = np.asarray(roi, dtype=float)
        if arr.ndim != 2 or arr.shape[1] != 3 or len(arr) != len(ts_ms):
            continue
        if arr.std(axis=0).max() < 1e-9:
            continue
        uni, fps = resample_uniform(ts_ms, arr)
        sig = pos_signal(uni, fps)
        if sig.std() < 1e-12:
            continue
        freqs, power = _spectrum(sig, fps)
        band = (freqs >= HR_LOW_HZ) & (freqs <= HR_HIGH_HZ)
        if not band.any():
            continue
        f0 = float(freqs[band][int(np.argmax(power[band]))])
        q = snr_db(freqs, power, f0)
        w = 1.0 if weights is None else float(weights[i])
        spectra.append((freqs, power / max(power[band].sum(), 1e-12), q, w))
        waves.append((q, sig))
    if not spectra:
        return None
    # Fuse ROIs: weight each normalized spectrum by its linear SNR (good ROIs dominate).
    freqs = spectra[0][0]
    fused = np.zeros_like(spectra[0][1])
    for _, p, q, w in spectra:
        fused += w * max(0.05, 10 ** (q / 10.0)) * p
    band = (freqs >= HR_LOW_HZ) & (freqs <= HR_HIGH_HZ)
    f0 = float(freqs[band][int(np.argmax(fused[band]))])
    q = snr_db(freqs, fused, f0)
    if q < SNR_MIN_DB:
        return None
    best = max(waves, key=lambda t: t[0])[1]
    tail = best[-int(4 * fps):]
    peak = float(np.max(np.abs(tail))) or 1.0
    return {
        "bpm": round(f0 * 60.0, 1),
        "snr_db": round(q, 2),
        "quality": round(float(min(1.0, max(0.0, (q - SNR_MIN_DB) / 8.0))), 3),
        "rois_used": len(spectra),
        "wave": [round(float(v) / peak, 3) for v in tail[:: max(1, len(tail) // 60)]],
    }
