from backtest import compare


def _run(flags, commit):
    clips = {f"c{i}": {"any_flag": f, "label": "neutral" if i % 2 else "happy",
                       "group": f"p{i % 4}", "mean_risk": 0.5} for i, f in enumerate(flags)}
    return {"engine_commit": commit,
            "cremad": {"clips": clips, "rankings": {"cue": {"x": {"false_flag_change": -0.1}}}}}


def test_diff_pairs_clips_and_marks_clear_changes():
    base = _run([True] * 40, "aaa")
    head = _run([False] * 40, "bbb")
    d = compare.diff(base, head)
    assert d["clips_compared"] == 40 and d["people"] == 4
    assert d["false_flags"]["paired"]["change"] == -1.0
    assert d["false_flags"]["paired"]["clear"]
    md = compare.render(d)
    assert "fewer false flags" in md and "aaa" in md


def test_diff_no_change():
    base = _run([True, False] * 20, "aaa")
    d = compare.diff(base, base)
    assert not d["false_flags"]["paired"]["clear"]
    assert "no clear change" in compare.render(d)
