"""Experimental engine variants, applied only inside a backtest process.

These answer "what would improve it?" by changing one engine rule at a time and re-running the
same clips. They never ship: the product keeps its own code until a change is made there on
purpose. Every result produced under a variant is labelled with its name.

``install_fast_baseline`` is not a variant: it is a result-identical speed-up of
``RollingBaseline.normalize`` (numpy median/MAD, cached once per cue per frame) so a full
dataset replays in reasonable time. ``tests/backtest_harness`` checks it matches the engine.
"""
from __future__ import annotations

import numpy as np

VARIANTS = ("engine", "z_cap", "spread_floor", "z_cap+spread_floor")
Z_CAP = 3.0


def engine_z(value: float, med: float, mad: float, flat_fallback: bool) -> float:
    """Exactly ``core.calibration.baseline.compute_robust_z`` given median and MAD."""
    if mad == 0:
        return 0.0 if not flat_fallback else value - med
    return (value - med) / (1.4826 * mad)


def variant_z(cap: float | None, floor: bool):
    def z_fn(value: float, med: float, mad: float, flat_fallback: bool) -> float:
        spread = 1.4826 * mad
        if floor:
            # A calm baseline leaves many cues near-constant; a tiny spread then turns any
            # movement into a huge z. Floor the spread at 5% of the level plus 0.02.
            spread = max(spread, 0.05 * abs(med) + 0.02)
        if spread == 0:
            z = 0.0 if not flat_fallback else value - med
        else:
            z = (value - med) / spread
        if cap is not None:
            z = max(-cap, min(cap, z))
        return z

    return z_fn


def install_fast_baseline(z_fn=engine_z) -> None:
    from core.calibration.rolling import RollingBaseline

    def normalize(self, cue_id: str, raw_value: float) -> float:
        if self.is_calibrating:
            return 0.0
        dq = self._values.get(cue_id)
        if not dq or len(dq) < 5:
            return 0.0
        cache = self.__dict__.setdefault("_bt_cache", {})
        key = (cue_id, self._last_ts, len(dq))
        stats = cache.get(cue_id)
        if stats is None or stats[0] != key:
            vals = np.fromiter((v for _, v in dq), dtype=float, count=len(dq))
            med = float(np.median(vals))
            mad = float(np.median(np.abs(vals - med)))
            stats = (key, med, mad)
            cache[cue_id] = stats
        return z_fn(raw_value, stats[1], stats[2], True)

    RollingBaseline.normalize = normalize


def apply(variant: str) -> None:
    """Install the fast baseline with this variant's z rule. Call before any OverlaySession."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; choose from {VARIANTS}")
    if variant == "engine":
        install_fast_baseline(engine_z)
    else:
        install_fast_baseline(variant_z(cap=Z_CAP if "z_cap" in variant else None,
                                        floor="spread_floor" in variant))
