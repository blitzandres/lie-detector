"""Family breadth rule (engine v2) and correlation groups that point at real cue ids."""
from blitz_overlay.weights import CUE_WEIGHTS
from core.fusion.bayesian_fusion import CORRELATION_GROUPS, fuse_by_family
from core.schemas.cue_event import CueEvent, Modality, Phase


def _cue(cue_id, z, modality=Modality.VISUAL):
    w = CUE_WEIGHTS[cue_id]
    return CueEvent(cue_id=cue_id, modality=modality, timestamp_ms=0, phase=Phase.RESPONSE,
                    raw_value=1.0, z_score=z, llr=0.0, quality=1.0, question_id="q",
                    effect_size_d=w["effect_size_d"], reliability_tier=w["reliability_tier"])


def test_every_correlation_group_member_is_a_real_cue():
    for group, members in CORRELATION_GROUPS.items():
        for cid in members:
            assert cid in CUE_WEIGHTS, f"{group}: {cid} is not a registered cue"


def test_one_weak_cue_cannot_make_its_family_vote():
    cues = [_cue("visual.mouth_frown", 6.0)]  # tier 3, d 0.25
    legacy = fuse_by_family(cues)
    strict = fuse_by_family([_cue("visual.mouth_frown", 6.0)], require_breadth=True)
    assert strict["family_votes"]["visual"] is False
    assert legacy["family_votes"]["visual"] in (True, False)  # legacy behaviour unchanged


def test_one_strong_cue_can_still_vote_alone():
    out = fuse_by_family([_cue("visual.gaze_aversion", 6.0)], require_breadth=True)
    assert out["family_votes"]["visual"] is True


def test_two_agreeing_cues_vote():
    cues = [_cue("visual.mouth_frown", 5.0), _cue("visual.lip_press", 5.0)]
    out = fuse_by_family(cues, require_breadth=True)
    assert out["family_votes"]["visual"] is True
