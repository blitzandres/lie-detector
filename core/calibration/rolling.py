"""Rolling per-person baseline (calibration mode="rolling") — READINESS #7.

Builds an in-session baseline from a sliding time window of recent feature values
instead of a fixed enrollment clip, then scores incoming values as robust-Z (median/MAD)
deviations. Used by the live overlay where there is no enrollment step. No flags are
permitted until the fill window (default 90s, spec §8) has elapsed (status CALIBRATING).

Engine v2 additions (all opt-in; the defaults reproduce v1 exactly):

* ``gated=True`` — after calibration the baseline only learns from frames the caller marks as
  calm (``update(..., adapt=True)``). In v1 the window absorbed the very moments it was
  judging, so a sustained change faded into "normal" within minutes (and in a real interview
  it would absorb a lie).
* ``min_keep`` — never evict below this many values per cue, so a long tense stretch with no
  calm frames can't empty the baseline.
* ``refresh_ms`` — median/MAD are cached per cue and recomputed at most this often. v1 rebuilt
  them over ~5,400 values per cue on every frame (~25 ms of a 33 ms frame budget).
* ``spread_floor`` — per-cue minimum spread (in the cue's own units), so a near-motionless
  calibration can't turn a tiny movement into a huge z.
"""
from __future__ import annotations

from collections import defaultdict, deque

import numpy as np

from core.calibration.baseline import compute_robust_z

DEFAULT_BASELINE_SECONDS = 90
DEFAULT_WINDOW_SECONDS = 180
MAD_TO_SD = 1.4826


class RollingBaseline:
    mode = "rolling"

    def __init__(
        self,
        baseline_seconds: int = DEFAULT_BASELINE_SECONDS,
        window_seconds: int = DEFAULT_WINDOW_SECONDS,
        *,
        gated: bool = False,
        min_keep: int = 0,
        refresh_ms: int = 0,
        spread_floor: dict[str, float] | None = None,
    ):
        self.baseline_seconds = baseline_seconds
        self.window_seconds = window_seconds
        self.gated = gated
        self.min_keep = min_keep
        self.refresh_ms = refresh_ms
        self.spread_floor = dict(spread_floor or {})
        self._values: dict[str, deque] = defaultdict(deque)  # cue_id -> deque[(ts_ms, value)]
        self._first_ts: int | None = None
        self._last_ts: int = 0
        # cue_id -> (computed_at_ts, n_values, last_value_ts, median, mad)
        self._stats: dict[str, tuple[int, int, int, float, float]] = {}
        self.rejected_frames = 0  # frames withheld from the baseline by the calm gate

    def update(self, features: dict[str, float], ts_ms: int, adapt: bool = True) -> None:
        if self._first_ts is None:
            self._first_ts = ts_ms
        self._last_ts = ts_ms
        if self.gated and not adapt and not self.is_calibrating:
            self.rejected_frames += 1
            return
        cutoff = ts_ms - self.window_seconds * 1000
        for cue_id, value in features.items():
            dq = self._values[cue_id]
            dq.append((ts_ms, float(value)))
            while dq and dq[0][0] < cutoff and len(dq) > self.min_keep:
                dq.popleft()

    @property
    def elapsed_seconds(self) -> float:
        if self._first_ts is None:
            return 0.0
        return (self._last_ts - self._first_ts) / 1000.0

    @property
    def is_calibrating(self) -> bool:
        return self.elapsed_seconds < self.baseline_seconds

    @property
    def ready(self) -> bool:
        return not self.is_calibrating

    def observation_count(self, cue_id: str) -> int:
        return len(self._values.get(cue_id, ()))

    def stats(self, cue_id: str) -> tuple[float, float] | None:
        """(median, robust spread in SD units) for a cue, or None if underpowered."""
        dq = self._values.get(cue_id)
        if not dq or len(dq) < 5:
            return None
        med, mad = self._median_mad(cue_id, dq)
        return med, max(MAD_TO_SD * mad, self.spread_floor.get(cue_id, 0.0))

    def _median_mad(self, cue_id: str, dq: deque) -> tuple[float, float]:
        n, last = len(dq), dq[-1][0]
        cached = self._stats.get(cue_id)
        if cached is not None:
            at, cn, clast, med, mad = cached
            unchanged = cn == n and clast == last
            fresh = self.refresh_ms > 0 and self._last_ts - at < self.refresh_ms
            if unchanged or fresh:
                return med, mad
        vals = np.fromiter((v for _, v in dq), dtype=float, count=n)
        med = float(np.median(vals))
        mad = float(np.median(np.abs(vals - med)))
        self._stats[cue_id] = (self._last_ts, n, last, med, mad)
        return med, mad

    def normalize(self, cue_id: str, raw_value: float) -> float:
        """Robust-Z vs the rolling window. Returns 0.0 while calibrating or if underpowered.

        When the baseline has zero variance (MAD == 0), falls back to unit-spread so that
        genuine deviations from a flat baseline still produce a non-zero z-score, consistent
        with PersonalBaseline.normalize behaviour.
        """
        if self.is_calibrating:
            return 0.0
        dq = self._values.get(cue_id)
        if not dq or len(dq) < 5:
            return 0.0
        floor = self.spread_floor.get(cue_id, 0.0)
        if self.refresh_ms <= 0 and floor <= 0:
            return compute_robust_z(raw_value, [v for _, v in dq], flat_fallback=True)
        med, mad = self._median_mad(cue_id, dq)
        spread = max(MAD_TO_SD * mad, floor)
        if spread == 0:
            return raw_value - med
        return (raw_value - med) / spread
