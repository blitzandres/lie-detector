"""Pure numpy helpers shared by the voice, face and fusion modules."""

from __future__ import annotations

import numpy as np

MAD_TO_SD = 1.4826


def robust_baseline(values: np.ndarray, min_count: int = 5, spread_floor: float = 1e-6) -> dict | None:
    """Median and spread (1.4826 x MAD) of the finite values, or None when there are too few."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size < min_count:
        return None
    med = float(np.median(v))
    spread = float(MAD_TO_SD * np.median(np.abs(v - med)))
    if spread < spread_floor:
        spread = float(np.std(v)) if np.std(v) > spread_floor else spread_floor
    return {"median": med, "spread": spread, "n": int(v.size)}


def zscore(values: np.ndarray, baseline: dict | None) -> np.ndarray:
    """z against one person's own baseline; NaN where the value or the baseline is missing."""
    v = np.asarray(values, dtype=float)
    if baseline is None:
        return np.full(v.shape, np.nan)
    return (v - baseline["median"]) / baseline["spread"]


def rolling_median(x: np.ndarray, size: int) -> np.ndarray:
    """Centered running median along axis 0; edges use the window that fits. NaNs are ignored."""
    x = np.asarray(x, dtype=float)
    half = size // 2
    out = np.empty_like(x)
    n = x.shape[0]
    for i in range(n):
        lo, hi = max(0, i - half), min(n, i + half + 1)
        with np.errstate(all="ignore"):
            out[i] = np.nanmedian(x[lo:hi], axis=0)
    return out


def gaussian_kernel(sigma: float) -> np.ndarray:
    radius = max(1, int(round(3 * sigma)))
    k = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    return k / k.sum()


def gaussian_smooth(x: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian smoothing along axis 0 with edge-normalized weights; NaNs are skipped."""
    x = np.asarray(x, dtype=float)
    if sigma <= 0:
        return x.copy()
    k = gaussian_kernel(sigma)
    r = len(k) // 2
    flat = x.reshape(x.shape[0], -1)
    out = np.empty_like(flat)
    n = flat.shape[0]
    for i in range(n):
        lo, hi = max(0, i - r), min(n, i + r + 1)
        w = k[lo - i + r: hi - i + r][:, None] * np.isfinite(flat[lo:hi])
        num = np.nansum(np.nan_to_num(flat[lo:hi]) * w, axis=0)
        den = w.sum(axis=0)
        with np.errstate(all="ignore"):
            out[i] = np.where(den > 0, num / den, np.nan)
    return out.reshape(x.shape)


def moving_mean(x: np.ndarray, size: int) -> np.ndarray:
    """Trailing mean over the last `size` samples (the sample itself included); NaNs are skipped."""
    x = np.asarray(x, dtype=float)
    out = np.full(x.shape, np.nan)
    for i in range(x.shape[0]):
        seg = x[max(0, i - size + 1): i + 1]
        if np.isfinite(seg).any():
            out[i] = np.nanmean(seg)
    return out


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Start and end (exclusive) indices of each run of True."""
    m = np.concatenate([[False], np.asarray(mask, dtype=bool), [False]])
    d = np.diff(m.astype(int))
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist(), strict=False))


def events_from_series(values: np.ndarray, times: np.ndarray, threshold: float, min_duration: float,
                       micro_max: float | None = None, above: bool = True) -> tuple[list[dict], list[dict]]:
    """Split threshold crossings into signal events (held >= min_duration) and micro-expressions
    (shorter than micro_max, at least 2 samples). Returns (events, micro)."""
    v = np.asarray(values, dtype=float)
    t = np.asarray(times, dtype=float)
    mask = (v >= threshold) if above else (v <= threshold)
    mask &= np.isfinite(v)
    events, micro = [], []
    dt = float(np.median(np.diff(t))) if t.size > 1 else 0.0
    for a, b in runs(mask):
        start, end = float(t[a]), float(t[b - 1] + dt)
        seg = v[a:b]
        peak = float(np.nanmax(seg) if above else np.nanmin(seg))
        rec = {"start": round(start, 3), "end": round(end, 3), "duration": round(end - start, 3), "peak": round(peak, 4)}
        if end - start >= min_duration:
            events.append(rec)
        elif micro_max is not None and end - start < micro_max and (b - a) >= 2:
            micro.append(rec)
    return events, micro


def resample_to_grid(t_src: np.ndarray, v_src: np.ndarray, grid: np.ndarray, how: str = "mean") -> np.ndarray:
    """Average (or max) of the source samples that fall in each grid bin [g, g + step). NaN when empty."""
    t_src = np.asarray(t_src, dtype=float)
    v_src = np.asarray(v_src, dtype=float)
    step = float(grid[1] - grid[0]) if grid.size > 1 else 0.1
    idx = np.floor((t_src - grid[0]) / step).astype(int)
    out = np.full(grid.shape, np.nan)
    ok = (idx >= 0) & (idx < grid.size) & np.isfinite(v_src)
    for i in np.unique(idx[ok]):
        sel = v_src[ok][idx[ok] == i]
        out[i] = sel.mean() if how == "mean" else sel.max()
    return out


def rnd(x, nd: int = 3):
    """Round for JSON; NaN and None become None so nothing is filled in."""
    if x is None:
        return None
    if isinstance(x, (list, tuple, np.ndarray)):
        return [rnd(v, nd) for v in x]
    x = float(x)
    return None if not np.isfinite(x) else round(x, nd)
