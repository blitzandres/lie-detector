"""Fusion: both channels on one 0.1 s timeline, the stress index, convergence windows, word/face
mismatches, the neutral-versus-critical comparison, and which channel breaks first."""

from __future__ import annotations

import numpy as np

from .core import events_from_series, moving_mean, resample_to_grid, robust_baseline, zscore

GRID = 0.1
Z_CAP = 3.0
WEIGHTS = {"pitch": 0.30, "latency": 0.20, "disfluency": 0.20, "face": 0.30}
MIN_WEIGHT_FOR_INDEX = 0.5   # below this share of readable weight the index is "unclear"
SMOOTH_SECONDS = 1.0
CONVERGENCE_SPAN = 1.0
DISFLUENCY_WINDOW = 2.0

# threshold (z against the subject's own calm baseline) and minimum duration (s) for each face signal
FACE_SIGNALS = {
    "smile_AU12": ("AU12", 2.0, 0.5),
    "pressed_lips_AU24": ("AU24", 2.0, 0.4),
    "lowered_brows_AU4": ("AU04", 2.0, 0.4),
    "inner_brow_raise_AU1": ("AU01", 2.0, 0.4),
    "gaze_down": ("gaze_down", 2.0, 0.7),
    "head_turn": ("head_turn", 2.0, 0.5),
    "blink_AU45": ("blink_rate", 2.0, 1.0),
}
MICRO_MAX = 0.5
VOICE_TYPES = {"pitch", "loudness", "latency", "pause", "filler", "repeat", "self_correction", "cutoff", "pace"}
NO_WORDS = {"no", "nope", "nah", "never"}
YES_WORDS = {"yes", "yeah", "yep", "yup"}


def cap01(z: np.ndarray, two_sided: bool = False) -> np.ndarray:
    z = np.abs(z) if two_sided else np.clip(z, 0, None)
    return np.clip(z, 0, Z_CAP) / Z_CAP


def in_spans(t: np.ndarray, spans: list[tuple[float, float]]) -> np.ndarray:
    m = np.zeros(np.shape(t), dtype=bool)
    for a, b in spans:
        m |= (t >= a) & (t < b)
    return m


def stress_index(terms: dict[str, np.ndarray], weights: dict[str, float] = WEIGHTS,
                 smooth_bins: int = int(round(SMOOTH_SECONDS / GRID))) -> tuple[np.ndarray, np.ndarray]:
    """S = 100 * sum(w_i * term_i) / sum(w_i over readable terms), then a centered 1 s mean.
    Each term is already 0..1. Bins where less than half the weight is readable are NaN ("unclear").
    Returns (smoothed index, readable weight share)."""
    keys = list(weights)
    stack = np.stack([terms[k] for k in keys])
    w = np.array([weights[k] for k in keys])[:, None]
    ok = np.isfinite(stack)
    share = (w * ok).sum(0) / w.sum()
    with np.errstate(invalid="ignore", divide="ignore"):
        raw = 100 * (w * np.nan_to_num(stack)).sum(0) / (w * ok).sum(0)
    raw[share < MIN_WEIGHT_FOR_INDEX] = np.nan
    half = smooth_bins // 2
    out = np.full(raw.shape, np.nan)
    for i in range(raw.size):
        seg = raw[max(0, i - half): i + half + (smooth_bins % 2)]
        if np.isfinite(raw[i]) and np.isfinite(seg).any():
            out[i] = np.nanmean(seg)
    return out, share


def convergence_windows(events: list[dict], span: float = CONVERGENCE_SPAN) -> list[dict]:
    """Windows where 2 or more different voice signals and at least 1 face signal start within `span`
    seconds of each other. Overlapping windows are merged."""
    evs = sorted(events, key=lambda e: e["start"])
    found = []
    for i, e in enumerate(evs):
        group = [x for x in evs[i:] if x["start"] - e["start"] <= span]
        voice = {x["type"] for x in group if x["channel"] == "voice"}
        face = [x for x in group if x["channel"] == "face"]
        if len(voice) >= 2 and face:
            members = [x for x in group if x["channel"] == "face" or x["type"] in voice]
            found.append(members)
    merged: list[list[dict]] = []
    for g in found:
        if merged and g[0]["start"] <= max(x["start"] for x in merged[-1]) + 1e-9:
            ids = {id(x) for x in merged[-1]}
            merged[-1] += [x for x in g if id(x) not in ids]
        else:
            merged.append(list(g))
    out = []
    for g in merged:
        v0 = min(x["start"] for x in g if x["channel"] == "voice")
        f0 = min(x["start"] for x in g if x["channel"] == "face")
        first = "voice" if v0 < f0 else "face" if f0 < v0 else "same time"
        out.append({"start": round(min(x["start"] for x in g), 2), "end": round(max(x["end"] for x in g), 2),
                    "voice_signals": sorted({x["type"] for x in g if x["channel"] == "voice"}),
                    "face_signals": sorted({x["type"] for x in g if x["channel"] == "face"}),
                    "first_channel": first, "lead_seconds": round(abs(f0 - v0), 2)})
    return out


def oscillations(angle: np.ndarray, min_amp: float = 4.0) -> int:
    """Count direction reversals in a head angle where each swing is at least `min_amp` degrees.
    One reversal is a full down-and-up (nod) or side-to-side (shake)."""
    a = np.asarray(angle, dtype=float)
    a = a[np.isfinite(a)]
    if a.size < 5:
        return 0
    rev, direction, lo, hi, ext = 0, 0, a[0], a[0], a[0]
    for v in a[1:]:
        if direction == 0:
            lo, hi = min(lo, v), max(hi, v)
            if v - lo >= min_amp:
                direction, ext = 1, v
            elif hi - v >= min_amp:
                direction, ext = -1, v
        elif direction == 1:
            if v > ext:
                ext = v
            elif ext - v >= min_amp:
                rev, direction, ext = rev + 1, -1, v
        else:
            if v < ext:
                ext = v
            elif v - ext >= min_amp:
                rev, direction, ext = rev + 1, 1, v
    return rev


def mismatches(words: list[dict], frame_t: np.ndarray, pitch: np.ndarray, yaw: np.ndarray) -> list[dict]:
    """'no' with a nod, or 'yes' with a head shake, within -0.5..+1.0 s of the word."""
    from .speech import norm

    out = []
    for w in words:
        tok = norm(w["w"])
        if tok not in NO_WORDS | YES_WORDS:
            continue
        sel = (frame_t >= w["start"] - 0.5) & (frame_t <= w["end"] + 1.0)
        if sel.sum() < 5:
            continue
        nod = oscillations(pitch[sel]) >= 1
        shake = oscillations(yaw[sel]) >= 1
        if (tok in NO_WORDS and nod) or (tok in YES_WORDS and shake):
            out.append({"start": w["start"], "end": w["end"], "word": w["w"],
                        "head": "nod" if tok in NO_WORDS else "shake",
                        "clear": bool(w.get("clear", True))})
    return out


def cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    gt = sum((x > y) for x in a for y in b)
    lt = sum((x < y) for x in a for y in b)
    return (gt - lt) / (len(a) * len(b))


def compare(critical: list[float], neutral: list[float], n_perm: int = 5000, seed: int = 11) -> dict:
    """Is the measure higher on critical answers than on neutral ones? One-sided permutation test on the
    difference in means, plus Cliff's delta. Needs 3 answers of each kind."""
    c = np.array([x for x in critical if x is not None and np.isfinite(x)], dtype=float)
    n = np.array([x for x in neutral if x is not None and np.isfinite(x)], dtype=float)
    res = {"critical_n": int(c.size), "neutral_n": int(n.size)}
    if c.size < 3 or n.size < 3:
        return {**res, "verdict": "unclear", "why": "needs at least 3 critical and 3 neutral answers"}
    diff = c.mean() - n.mean()
    pool = np.concatenate([c, n])
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(n_perm):
        p = rng.permutation(pool)
        hits += (p[: c.size].mean() - p[c.size:].mean()) >= diff
    pval = (hits + 1) / (n_perm + 1)
    delta = cliffs_delta(c, n)
    verdict = "stronger on critical" if (pval < 0.05 and delta >= 0.33) else "no difference"
    return {**res, "critical_mean": round(float(c.mean()), 3), "neutral_mean": round(float(n.mean()), 3),
            "difference": round(float(diff), 3), "p_value": round(float(pval), 4), "cliffs_delta": round(float(delta), 3),
            "verdict": verdict}


def face_signal_events(face_z: dict[str, np.ndarray], frame_t: np.ndarray, spans: list[tuple[float, float]]):
    events, micro = [], []
    for name, (key, thr, dur) in FACE_SIGNALS.items():
        z = face_z.get(key)
        if z is None:
            continue
        zz = np.where(in_spans(frame_t, spans), z, np.nan)
        ev, mi = events_from_series(zz, frame_t, thr, dur, micro_max=MICRO_MAX if key != "blink_rate" else None)
        for e in ev:
            events.append({**e, "type": name, "channel": "face", "peak_z": e.pop("peak")})
        for e in mi:
            micro.append({**e, "type": name, "channel": "face", "peak_z": e.pop("peak")})
    return events, micro


def voice_series_events(z: np.ndarray, t: np.ndarray, name: str, spans, thr: float = 2.0, dur: float = 0.5):
    zz = np.where(in_spans(t, spans), np.abs(z), np.nan)
    ev, _ = events_from_series(zz, t, thr, dur)
    return [{**e, "type": name, "channel": "voice", "peak_z": e.pop("peak")} for e in ev]


def grid_face_term(face_z: dict[str, np.ndarray], frame_t: np.ndarray, face_events: list[dict],
                   found: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """F: per frame, the mean of the two strongest face signals that are currently active (passed their
    threshold for their duration), each z capped at 3 and scaled to 0..1. 0 when none is active and the
    face is visible; NaN when the face is lost."""
    per = np.zeros(frame_t.shape)
    vals = []
    for name, (key, _thr, _dur) in FACE_SIGNALS.items():
        z = face_z.get(key)
        if z is None:
            continue
        active = in_spans(frame_t, [(e["start"], e["end"]) for e in face_events if e["type"] == name])
        vals.append(np.where(active, cap01(np.nan_to_num(z)), 0.0))
    if vals:
        v = np.sort(np.stack(vals), axis=0)[::-1]
        per = v[:2].mean(0)
    per = np.where(found, per, np.nan)
    return resample_to_grid(frame_t, per, grid)


def grid_disfluency_term(disfl: list[dict], grid: np.ndarray, base_rate_per_window: float | None,
                         spans: list[tuple[float, float]]) -> np.ndarray:
    """D: count of disfluency events in the last 2 s against the subject's own neutral rate,
    z = (count - rate) / sqrt(max(rate, 0.25)), capped at 3, scaled to 0..1. Outside answers: NaN."""
    starts = np.array([e["start"] for e in disfl]) if disfl else np.array([])
    rate = base_rate_per_window if base_rate_per_window is not None else 0.0
    out = np.full(grid.shape, np.nan)
    inside = in_spans(grid, spans)
    for i, g in enumerate(grid):
        if not inside[i]:
            continue
        cnt = float(((starts > g - DISFLUENCY_WINDOW) & (starts <= g + GRID)).sum())
        z = (cnt - rate) / np.sqrt(max(rate, 0.25))
        out[i] = cap01(np.array(z))
    return out


def blink_rate_series(blinks: list[dict], frame_t: np.ndarray, window: float = 5.0) -> np.ndarray:
    starts = np.array([b["start"] for b in blinks]) if blinks else np.array([])
    return np.array([((starts > t - window) & (starts <= t)).sum() / window for t in frame_t])


__all__ = ["stress_index", "convergence_windows", "mismatches", "compare", "face_signal_events",
           "voice_series_events", "grid_face_term", "grid_disfluency_term", "blink_rate_series", "robust_baseline",
           "zscore", "moving_mean", "in_spans", "cap01", "WEIGHTS", "GRID"]


def latency_counter(grid: np.ndarray, questions: list[dict]) -> list:
    """Seconds before answering, on the 0.1 s grid. It counts up from the end of each question and then
    holds the measured latency until the answer ends. Outside those spans it is None."""
    out: list = [None] * len(grid)
    for q in questions:
        onset, lat = q.get("first_sound"), q.get("latency")
        if onset is None or lat is None:
            continue
        for i, t in enumerate(grid):
            if q["q_end"] <= t < onset:
                out[i] = round(float(t) - q["q_end"], 1)
            elif onset <= t < q["a_end"]:
                out[i] = lat
    return out
