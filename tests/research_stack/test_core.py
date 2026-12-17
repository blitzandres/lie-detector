import numpy as np

from blitz_research import core


def test_baseline_is_median_and_mad_and_needs_enough_values():
    assert core.robust_baseline(np.array([1.0, 2.0, np.nan])) is None
    b = core.robust_baseline(np.array([10.0, 11, 12, 13, 14, 100]))
    assert b["median"] == 12.5
    assert b["n"] == 6
    z = core.zscore(np.array([12.5, 100.0]), b)
    assert z[0] == 0 and z[1] > 10
    assert np.isnan(core.zscore(np.array([1.0]), None)).all()


def test_rolling_median_removes_a_one_frame_spike():
    x = np.zeros(21)
    x[10] = 50
    assert core.rolling_median(x, 7)[10] == 0


def test_gaussian_smooth_keeps_constants_and_skips_gaps():
    x = np.full(30, 4.0)
    x[5] = np.nan
    y = core.gaussian_smooth(x, 2.0)
    assert np.allclose(y[np.isfinite(y)], 4.0)


def test_events_need_the_minimum_duration_and_short_ones_are_micro():
    t = np.arange(0, 3, 0.1)
    v = np.zeros_like(t)
    v[2:4] = 5    # 0.2 s: micro
    v[10:20] = 5  # 1.0 s: event
    ev, micro = core.events_from_series(v, t, threshold=2, min_duration=0.5, micro_max=0.5)
    assert len(ev) == 1 and abs(ev[0]["start"] - 1.0) < 1e-9
    assert len(micro) == 1


def test_rnd_turns_nan_into_none():
    assert core.rnd([1.23456, float("nan")], 2) == [1.23, None]
