import numpy as np

from blitz_research import face, replay, voice


def test_edit_list_rewinds_slows_and_forwards_each_window():
    answers = [{"q_end": 2.0, "a_end": 8.0}]
    segs = replay.edit_list(12.0, [{"start": 5.0, "end": 5.6}], answers)
    kinds = [s["kind"] for s in segs]
    assert kinds == ["play", "rewind", "slow", "forward", "play"]
    rw, slow, fw = segs[1:4]
    assert rw["src_start"] == 8.0 and rw["src_end"] == 4.0 and rw["speed"] == 6.0
    assert slow["src_start"] == 4.0 and abs(slow["src_end"] - 6.1) < 1e-9 and slow["speed"] == 0.4
    assert fw["src_end"] == 8.0 and fw["speed"] == 4.0
    assert abs((slow["out_end"] - slow["out_start"]) - 2.1 / 0.4) < 1e-3
    t, s = replay.source_time(segs, slow["out_start"] + 0.4)
    assert s["kind"] == "slow" and abs(t - 4.16) < 1e-6


def test_no_windows_means_the_video_plays_as_is():
    segs = replay.edit_list(30.0, [], [])
    assert len(segs) == 1 and segs[0]["out_end"] == 30.0


def test_atempo_chain_stays_in_range():
    for speed in (0.4, 4.0, 6.0):
        stages = [float(x.split("=")[1]) for x in replay.atempo_chain(speed).split(",")]
        assert all(0.5 <= x <= 2.0 for x in stages)
        assert abs(np.prod(stages) - speed) < 1e-6


def test_octave_errors_are_halved_or_doubled():
    f0 = np.full(200, 150.0)
    f0[100] = 300.0
    f0[120] = 75.5
    fixed, n = voice.correct_octaves(f0)
    assert n == 2 and np.allclose(fixed[[100, 120]], [150.0, 151.0])


def test_mesh_smoothing_keeps_jitter_under_three_pixels():
    rng = np.random.default_rng(0)
    t = np.arange(120)
    path = np.stack([200 + 30 * np.sin(t / 15), 150 + 10 * np.cos(t / 20)], -1)
    lm = np.repeat(path[:, None, :], face.N_LANDMARKS, axis=1) + rng.normal(0, 2.0, (120, face.N_LANDMARKS, 2))
    drawn = face.smooth_mesh(lm)
    rep = face.jitter_report(drawn, lm)
    assert rep["passed"] and rep["max_px"] < face.JITTER_LIMIT_PX


def test_subject_lock_does_not_jump_to_a_neighbour():
    lock = face.SubjectLock(face.parse_hint("right"))
    me, other = np.array([0.75, 0.4]), np.array([0.25, 0.4])
    assert lock.pick([me, other], [0.1, 0.1]) == 0
    assert lock.pick([other], [0.1]) is None
