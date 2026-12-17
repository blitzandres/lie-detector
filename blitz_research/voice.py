"""Voice acoustics: Praat pitch, jitter, shimmer and HNR through parselmouth; librosa loudness,
the 0 to 4 kHz spectrogram, and the pYIN cross-check."""

from __future__ import annotations

import numpy as np

from .core import rolling_median

F0_MIN, F0_MAX, STEP = 70.0, 400.0, 0.01


def correct_octaves(f0: np.ndarray, window: int = 51) -> tuple[np.ndarray, int]:
    """Fix single-frame and short octave jumps left after Praat's path search: a voiced value near
    2x or 0.5x the running median of its 0.5 s neighbourhood is halved or doubled. Returns the
    corrected track and how many frames were changed."""
    f = np.asarray(f0, dtype=float).copy()
    med = rolling_median(f, window)
    ratio = f / med
    up = (ratio > 1.8) & (ratio < 2.2)
    down = (ratio > 0.45) & (ratio < 0.55)
    f[up] /= 2.0
    f[down] *= 2.0
    f[(f < F0_MIN) | (f > F0_MAX)] = np.nan
    return f, int(up.sum() + down.sum())


def praat_pitch(wav_path: str) -> dict:
    import parselmouth

    snd = parselmouth.Sound(str(wav_path))
    pitch = snd.to_pitch_ac(time_step=STEP, pitch_floor=F0_MIN, pitch_ceiling=F0_MAX,
                            very_accurate=True, octave_jump_cost=0.5)
    f0 = pitch.selected_array["frequency"].astype(float)
    f0[f0 <= 0] = np.nan
    f0c, n_fixed = correct_octaves(f0)
    return {"t": pitch.xs().astype(float), "f0_raw": f0, "f0": f0c, "octave_fixes": n_fixed,
            "duration": float(snd.duration)}


def voice_quality(wav_path: str, spans: list[tuple[float, float]]) -> list[dict]:
    """Jitter (local, %), shimmer (local, %) and HNR (dB) for each span, straight from Praat.
    A span too short or unvoiced gets None, never a filled-in number."""
    import parselmouth
    from parselmouth.praat import call

    snd = parselmouth.Sound(str(wav_path))
    pp = call(snd, "To PointProcess (periodic, cc)", F0_MIN, F0_MAX)
    harm = snd.to_harmonicity_cc(time_step=STEP, minimum_pitch=F0_MIN)
    hx, hv = harm.xs(), harm.values[0]
    out = []
    for a, b in spans:
        rec = {"start": round(a, 2), "end": round(b, 2), "jitter_pct": None, "shimmer_pct": None, "hnr_db": None}
        if b - a >= 0.3:
            try:
                n = call(pp, "Get number of periods", a, b, 0.0001, 0.02, 1.3)
                if n >= 10:
                    j = call(pp, "Get jitter (local)", a, b, 0.0001, 0.02, 1.3)
                    s = call([snd, pp], "Get shimmer (local)", a, b, 0.0001, 0.02, 1.3, 1.6)
                    rec["jitter_pct"] = None if not np.isfinite(j) else round(100 * j, 3)
                    rec["shimmer_pct"] = None if not np.isfinite(s) else round(100 * s, 3)
            except Exception:  # Praat refuses spans without enough periods
                pass
            sel = hv[(hx >= a) & (hx < b)]
            sel = sel[sel > -199]
            if sel.size >= 10:
                rec["hnr_db"] = round(float(np.mean(sel)), 2)
        out.append(rec)
    return out


def loudness_and_spectrogram(wav_path: str, sr: int = 16000) -> dict:
    import librosa

    y, sr = librosa.load(str(wav_path), sr=sr, mono=True)
    hop = int(sr * STEP)
    rms = librosa.feature.rms(y=y, frame_length=int(0.025 * sr), hop_length=hop, center=True)[0]
    db = librosa.amplitude_to_db(rms, ref=1.0, top_db=None)  # dB relative to full scale
    t = librosa.frames_to_time(np.arange(rms.size), sr=sr, hop_length=hop)
    n_fft = 512
    spec = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop, center=True)) ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    keep = freqs <= 4000.0
    spec_db = librosa.power_to_db(spec[keep], ref=np.max, top_db=80.0)
    return {"t": t, "loudness_db": db, "spec_db": spec_db, "spec_freqs": freqs[keep], "y": y, "sr": sr}


def noise_floor(db: np.ndarray) -> float:
    """10th percentile of the loudness, ignoring digital silence (below -90 dBFS)."""
    d = np.asarray(db)
    d = d[np.isfinite(d) & (d > -90)]
    return float(np.percentile(d, 10)) if d.size else -90.0


def sound_mask(db: np.ndarray, floor: float, margin: float = 12.0) -> np.ndarray:
    return np.asarray(db) > floor + margin


def pyin_check(y: np.ndarray, sr: int, praat_t: np.ndarray, praat_f0: np.ndarray,
               candidates: list[tuple[float, float]], n: int = 3, length: float = 3.0, seed: int = 7) -> dict:
    """Cross-check Praat F0 against librosa pYIN on n random stretches drawn from the subject's
    speech. The gap is the median of |praat - pyin| / pyin over frames both call voiced."""
    import librosa

    rng = np.random.default_rng(seed)
    hop = int(sr * STEP)
    usable = [(a, b) for a, b in candidates if b - a >= 1.0]
    picks = []
    order = rng.permutation(len(usable))
    for k in order:
        a, b = usable[k]
        span = min(length, b - a)
        start = float(rng.uniform(a, b - span)) if b - a > span else a
        end = start + span
        seg = y[int(start * sr): int(end * sr)]
        f, voiced, _ = librosa.pyin(seg, fmin=F0_MIN, fmax=F0_MAX, sr=sr, frame_length=1024, hop_length=hop)
        tt = start + librosa.frames_to_time(np.arange(f.size), sr=sr, hop_length=hop)
        pr = np.interp(tt, praat_t, praat_f0, left=np.nan, right=np.nan)
        both = np.isfinite(pr) & np.isfinite(f) & voiced
        if both.sum() < 20:
            continue
        gap = np.abs(pr[both] - f[both]) / f[both]
        picks.append({"start": round(start, 2), "end": round(end, 2), "frames": int(both.sum()),
                      "praat_median_hz": round(float(np.median(pr[both])), 2),
                      "pyin_median_hz": round(float(np.median(f[both])), 2),
                      "median_gap_pct": round(100 * float(np.median(gap)), 2),
                      "p90_gap_pct": round(100 * float(np.percentile(gap, 90)), 2)})
        if len(picks) == n:
            break
    ok = len(picks) == n and all(p["median_gap_pct"] < 5.0 for p in picks)
    return {"stretches": picks, "seed": seed, "passed": ok, "rule": "median frame gap under 5% on each stretch"}
