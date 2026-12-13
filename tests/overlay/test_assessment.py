"""The honest assessment payload: never a lie verdict, always an interval and the why."""
from blitz_overlay.assessment import (
    CAVEAT,
    CUE_LABELS,
    LEVELS,
    VALIDITY,
    assess,
    risk_interval,
)
from blitz_overlay.weights import CUE_WEIGHTS
from core.schemas.cue_event import CueEvent, Modality, Phase


def _cue(cue_id, z, modality):
    w = CUE_WEIGHTS[cue_id]
    return CueEvent(cue_id=cue_id, modality=modality, timestamp_ms=0, phase=Phase.RESPONSE,
                    raw_value=1.0, z_score=z, llr=0.0, quality=1.0, question_id="q",
                    effect_size_d=w["effect_size_d"], reliability_tier=w["reliability_tier"])


def test_no_level_or_headline_ever_says_lie():
    for level, headline in LEVELS.values():
        assert "lie" not in level.lower() and "lie" not in headline.lower()
        assert "deceiv" not in headline.lower()


def test_every_registered_cue_has_a_plain_label():
    assert set(CUE_WEIGHTS) <= set(CUE_LABELS)


def test_interval_contains_risk_and_shrinks_with_evidence_and_quality():
    lo, hi = risk_interval(0.6, n_cues=1, quality=0.2)
    lo2, hi2 = risk_interval(0.6, n_cues=8, quality=0.95)
    assert lo <= 0.6 <= hi and lo2 <= 0.6 <= hi2
    assert (hi2 - lo2) < (hi - lo)
    assert (hi2 - lo2) >= 0.2 - 1e-9  # never falsely precise
    assert 0.0 <= lo and hi <= 1.0


def test_assess_reports_drivers_caveat_and_validity():
    cues = [_cue("visual.gaze_aversion", 4.0, Modality.VISUAL),
            _cue("audio.tremor", 3.0, Modality.AUDIO)]
    a = assess(status="FLAG", risk=0.8, cues=cues, online_families={"visual", "audio", "physio"},
               face_confidence=0.9, pulse_quality=0.6, calibration_progress=1.0, n_agree=2)
    assert a["level"] == "strong"
    assert a["caveat"] == CAVEAT
    assert a["validity"]["rating"] == VALIDITY["rating"] == "low"
    assert [d["cue_id"] for d in a["drivers"]][0] == "visual.gaze_aversion"
    assert abs(sum(d["share"] for d in a["drivers"]) - 1.0) < 0.01
    assert a["risk_interval"][0] < 0.8 < a["risk_interval"][1]


def test_calibrating_assessment_claims_nothing():
    a = assess(status="CALIBRATING", risk=0.5, cues=[], online_families=set(),
               face_confidence=0.9, pulse_quality=None, calibration_progress=0.3)
    assert a["level"] == "calibrating"
    assert a["risk_interval"] == [0.0, 1.0]
    assert a["drivers"] == []
