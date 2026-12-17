import numpy as np

from blitz_research import fusion


def test_weights_sum_to_one():
    assert abs(sum(fusion.WEIGHTS.values()) - 1) < 1e-9


def test_stress_index_formula_and_unclear_when_too_little_is_readable():
    n = 30
    terms = {k: np.full(n, np.nan) for k in fusion.WEIGHTS}
    terms["pitch"][:] = 1.0   # 0.30 of the weight
    terms["face"][:] = 0.5    # 0.30
    s, share = fusion.stress_index(terms)
    # (0.3*1 + 0.3*0.5) / 0.6 = 0.75
    assert np.allclose(s, 75.0)
    assert np.allclose(share, 0.6)
    terms["face"][:] = np.nan  # only 0.30 readable: unclear
    s, _ = fusion.stress_index(terms)
    assert np.isnan(s).all()


def test_cap01_caps_at_three_sigma():
    assert fusion.cap01(np.array([-2.0, 1.5, 9.0])).tolist() == [0.0, 0.5, 1.0]
    assert fusion.cap01(np.array([-3.0]), two_sided=True).tolist() == [1.0]


def ev(t, typ, ch):
    return {"start": t, "end": t + 0.3, "type": typ, "channel": ch}


def test_convergence_needs_two_voice_signals_and_one_face_signal_within_a_second():
    events = [ev(5.0, "pitch", "voice"), ev(5.4, "pause", "voice"), ev(5.8, "pressed_lips_AU24", "face")]
    w = fusion.convergence_windows(events)
    assert len(w) == 1
    assert w[0]["first_channel"] == "voice" and w[0]["lead_seconds"] == 0.8
    assert fusion.convergence_windows(events[:2]) == []
    far = [ev(5.0, "pitch", "voice"), ev(5.4, "pause", "voice"), ev(7.0, "pressed_lips_AU24", "face")]
    assert fusion.convergence_windows(far) == []


def test_compare_is_unclear_without_three_of_each_and_finds_a_clear_gap():
    assert fusion.compare([1, 2], [1, 2, 3])["verdict"] == "unclear"
    r = fusion.compare([10, 11, 12, 13, 12], [1, 2, 1, 2, 1])
    assert r["verdict"] == "stronger on critical"
    assert fusion.compare([1, 2, 1, 2], [2, 1, 2, 1])["verdict"] == "no difference"


def test_latency_counter_counts_up_then_holds():
    grid = np.round(np.arange(0, 3, 0.1), 2)
    q = {"q_end": 0.5, "first_sound": 1.3, "latency": 0.8, "a_end": 2.0}
    c = fusion.latency_counter(grid, [q])
    assert c[4] is None and c[5] == 0.0 and c[9] == 0.4
    assert c[13] == 0.8 and c[19] == 0.8 and c[20] is None
