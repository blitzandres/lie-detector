"""The specificity table only turns noisy cues down, and the fitting script is reproducible."""
import json

import pytest

from blitz_overlay.weights import CUE_WEIGHTS
from core.fusion.specificity import SPECIFICITY, specificity_of
from scripts.rank_cues import FLOOR, REFERENCE_RATE, specificity_table


def test_table_only_lowers_registered_cues_within_bounds():
    assert SPECIFICITY, "the v2 table should be fitted"
    for cue, m in SPECIFICITY.items():
        assert cue in CUE_WEIGHTS
        assert FLOOR <= m <= 1.0
    assert specificity_of("visual.not_a_cue") == 1.0


def _clips(rates, n=120, actor=1001):
    return {f"c{i}": {"group": str(actor), "n_scored": 50, "any_flag": False,
                      "cue_fire_frac": rates} for i in range(n)}


def test_rank_cues_demotes_by_square_root_and_floors():
    clips = _clips({"a.quiet": REFERENCE_RATE / 2, "a.twice": REFERENCE_RATE * 2,
                    "a.loud": REFERENCE_RATE * 100})
    table, info = specificity_table(clips)
    assert "a.quiet" not in table                     # behaves as modelled: untouched
    assert table["a.twice"] == pytest.approx(round(2 ** -0.5, 2))
    assert table["a.loud"] == FLOOR
    assert info["clips"] == 120


def test_rank_cues_respects_actor_split_and_minimum():
    clips = _clips({"a.loud": 0.5}, actor=1001)
    clips.update({f"x{k}": v for k, v in _clips({}, actor=1020).items()})
    table, _ = specificity_table(clips, actors=(1016, 1030))
    assert table == {}
    with pytest.raises(SystemExit):
        specificity_table(_clips({}, n=10))


def test_rank_cues_cli(tmp_path, capsys):
    from scripts.rank_cues import main
    p = tmp_path / "clips.json"
    p.write_text(json.dumps(_clips({"a.loud": 0.2})))
    assert main([str(p)]) == 0
    assert json.loads(capsys.readouterr().out) == {"a.loud": FLOOR}
