"""Calm-gated rolling baseline: rejects non-calm frames, keeps a floor of history, caches stats."""
from core.calibration.rolling import RollingBaseline


def _fill(b, n, value=1.0, start=0, step=100, adapt=True):
    for i in range(n):
        b.update({"c": value + (i % 5) * 0.01}, start + i * step, adapt=adapt)


def test_ungated_baseline_behaves_like_before():
    b = RollingBaseline(baseline_seconds=1, window_seconds=10)
    _fill(b, 50)
    _fill(b, 10, value=50.0, start=5000, adapt=False)  # adapt is ignored when not gated
    assert b.observation_count("c") == 60
    assert b.rejected_frames == 0


def test_gated_baseline_rejects_non_calm_frames_after_calibration():
    b = RollingBaseline(baseline_seconds=1, window_seconds=60, gated=True)
    _fill(b, 30)                      # 3 s, calibration finished after 1 s
    before = b.observation_count("c")
    _fill(b, 20, value=50.0, start=3000, adapt=False)
    assert b.observation_count("c") == before
    assert b.rejected_frames == 20
    # A deviation the baseline never absorbed keeps scoring as a deviation.
    assert b.normalize("c", 50.0) > 5


def test_gated_baseline_always_learns_during_calibration():
    b = RollingBaseline(baseline_seconds=10, window_seconds=60, gated=True)
    _fill(b, 20, adapt=False)  # still calibrating: adapt flag must not drop frames
    assert b.observation_count("c") == 20
    assert b.rejected_frames == 0


def test_min_keep_survives_time_eviction():
    b = RollingBaseline(baseline_seconds=1, window_seconds=2, min_keep=40)
    _fill(b, 100)  # 10 s of data, window 2 s = 20 frames, but keep 40
    assert b.observation_count("c") == 40


def test_cached_stats_match_fresh_computation():
    cached = RollingBaseline(baseline_seconds=1, window_seconds=60, refresh_ms=250)
    fresh = RollingBaseline(baseline_seconds=1, window_seconds=60)
    for b in (cached, fresh):
        _fill(b, 100)
    assert abs(cached.normalize("c", 1.3) - fresh.normalize("c", 1.3)) < 0.05
    med, mad = cached.stats("c")
    assert 1.0 <= med <= 1.05 and mad > 0


def test_spread_floor_limits_z_on_near_flat_baselines():
    tiny = RollingBaseline(baseline_seconds=1, window_seconds=60, refresh_ms=1)
    floored = RollingBaseline(baseline_seconds=1, window_seconds=60, refresh_ms=1,
                              spread_floor={"c": 0.5})
    for b in (tiny, floored):
        for i in range(50):
            b.update({"c": 1.0 + (i % 3) * 0.001}, i * 100)
    # A tiny resting spread turns a small wobble into a huge z; the floor stops that.
    assert tiny.normalize("c", 1.2) > 50
    assert floored.normalize("c", 1.2) <= 0.2 / 0.5 + 1e-6
