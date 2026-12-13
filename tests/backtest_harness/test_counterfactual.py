import random

from backtest import counterfactual as cf
from core.fusion.bayesian_fusion import fuse_by_family, two_gate
from core.schemas.cue_event import CueEvent, Modality, Phase

MODS = [Modality.VISUAL, Modality.AUDIO, Modality.PHYSIOLOGICAL, Modality.LINGUISTIC]


def _random_events(rng):
    evs = []
    for i in range(rng.randint(0, 7)):
        evs.append(CueEvent(
            cue_id=f"c{i}", modality=rng.choice(MODS), timestamp_ms=0, phase=Phase.RESPONSE,
            raw_value=0.0, z_score=rng.uniform(2, 12), llr=0.0, quality=rng.uniform(0.2, 1),
            question_id="q", effect_size_d=rng.choice([0.2, 0.3, 0.45, 0.6]),
            reliability_tier=rng.choice([1, 2, 3, 4])))
    return evs


def test_fuse_matches_engine():
    rng = random.Random(0)
    for _ in range(500):
        evs = _random_events(rng)
        eng = fuse_by_family(evs)
        flag, post, votes = cf.fuse(cf.to_cues(evs))
        assert abs(post - eng["posterior"]) < 1e-9
        assert votes == sum(eng["family_votes"].values())
        assert flag == two_gate(eng)["flag"]


def test_remove_one_cue_matches_engine():
    rng = random.Random(1)
    for _ in range(200):
        evs = _random_events(rng)
        rec = cf.score_frame(cf.to_cues(evs))
        for e in evs:
            without = two_gate(fuse_by_family([x for x in evs if x.cue_id != e.cue_id]))["flag"]
            assert (e.cue_id in rec.without_cue) == (without != rec.base)


def _cue(cid, fam, z=8.0):
    return cf.Cue(cid, fam, 0.5, z, 1.5, 2)


def test_segment_flags_and_rank():
    a = cf.score_frame((_cue("v1", "visual"), _cue("a1", "audio")))   # flags; either cue kills it
    quiet = cf.score_frame(())
    assert a.base and a.without_cue == {"v1", "a1"} and not quiet.base
    segs = []
    for person in ("p1", "p2"):
        segs.append({"counterfactual": cf.segment_flags([a, quiet]), "n_scored": 2,
                     "label": "neutral", "group": person, "flag_frac": 0.5})
        segs.append({"counterfactual": cf.segment_flags([quiet]), "n_scored": 1,
                     "label": "neutral", "group": person, "flag_frac": 0.0})
    r = cf.rank(segs, n_boot=50)
    assert r["false_flag_rate"]["rate"] == 0.5
    assert r["cue"]["v1"]["false_flag_change"] == -0.5
    assert r["family"]["audio"]["false_flag_rate"] == 0.0
    assert r["rule"]["three_families"]["false_flag_rate"] == 0.0
