"""Bayesian log-odds fusion for normalized cue streams."""

import math

from core.fusion.specificity import specificity_of
from core.schemas.cue_event import CueEvent

# Default prior: 30% base rate of deceptive responses (conservative)
DEFAULT_PRIOR = 0.30

# Phase multipliers for temporal weighting
PHASE_MULTIPLIERS = {
    "anticipation": 1.2,
    "response": 1.5,
    "recovery": 1.0
}

# Reliability tier weights
TIER_WEIGHTS = {1: 1.5, 2: 1.0, 3: 0.6, 4: 0.3}

# Correlated cue families (prevent double-counting)
CORRELATION_GROUPS = {
    # Ids must match the live cue registry (blitz_overlay.weights); a test pins this. v1 listed
    # ids such as "physiological.heart_rate" and "audio.pause_duration" that never matched.
    "laryngeal_stress": ["audio.pitch_f0", "audio.tremor"],
    "autonomic_arousal": ["physio.heart_rate", "visual.pupil_dilation"],
    "cognitive_load":    ["audio.pause_ratio", "linguistic.filler_ratio",
                          "linguistic.lexical_diversity_drop"],
    "social_distance":   ["linguistic.pronoun_avoidance", "linguistic.distancing_language",
                          "visual.gaze_aversion"],
}


def logit(p: float) -> float:
    """Convert probability to log-odds."""
    p = max(1e-6, min(1 - 1e-6, p))
    return math.log(p / (1 - p))


def sigmoid(x: float) -> float:
    """Convert log-odds to probability."""
    return 1 / (1 + math.exp(-x))


def compute_llr(cue: CueEvent) -> float:
    """
    Compute log-likelihood ratio for a single cue.
    LLR_i ≈ d_i × z_i - (d_i² / 2)
    """
    d = cue.effect_size_d
    z = cue.z_score
    return d * z - (d ** 2 / 2)


def cue_weight(cue: CueEvent) -> float:
    """Combine extraction quality, temporal phase, and literature tier."""
    phase_weight = PHASE_MULTIPLIERS.get(cue.phase.value, 1.0)
    tier_weight = TIER_WEIGHTS.get(cue.reliability_tier, 0.5)
    return max(0.0, cue.quality) * phase_weight * tier_weight


def group_penalty(cue: CueEvent) -> float:
    """Down-weight correlated cues that belong to the same evidence family."""
    for members in CORRELATION_GROUPS.values():
        if cue.cue_id in members:
            return 0.7
    return 1.0


def estimate_uncertainty(cues: list[CueEvent]) -> float:
    """Return a simple 90% CI half-width proxy from cue count and quality."""
    if not cues:
        return 0.45

    quality_sum = sum(max(cue.quality, 0.05) for cue in cues)
    active = max(1.0, quality_sum)
    return min(0.45, max(0.08, 0.32 / math.sqrt(active)))


def fuse(cues: list[CueEvent], prior: float = DEFAULT_PRIOR) -> dict:
    """Fuse cues into a posterior probability and explanation payload."""
    posterior_log_odds = logit(prior)
    channel_contributions: dict[str, float] = {}
    scored_cues: list[CueEvent] = []

    for cue in cues:
        cue.llr = compute_llr(cue)
        contribution = cue.llr * cue_weight(cue) * group_penalty(cue)
        posterior_log_odds += contribution
        channel_contributions.setdefault(cue.modality.value, 0.0)
        channel_contributions[cue.modality.value] += contribution
        scored_cues.append(cue)

    posterior = sigmoid(posterior_log_odds)
    uncertainty = estimate_uncertainty(scored_cues)
    confidence_interval = (
        max(0.0, posterior - uncertainty),
        min(1.0, posterior + uncertainty),
    )

    return {
        "posterior": posterior,
        "posterior_log_odds": posterior_log_odds,
        "channel_contributions": channel_contributions,
        "top_cues": sorted(scored_cues, key=lambda cue: abs(cue.llr), reverse=True)[:5],
        "uncertainty": uncertainty,
        "confidence_interval": confidence_interval,
    }


def convergence_gate_passed(cues: list[CueEvent], threshold: float = 0.65,
                             posterior: float = 0.0) -> bool:
    """
    Two-gate convergence check:
    Gate 1: Posterior probability > threshold
    Gate 2: At least 2 independent modality families active
    Both must pass.
    """
    if posterior < threshold:
        return False

    active_modalities = {cue.modality for cue in cues if cue.z_score > 1.0}
    return len(active_modalities) >= 2


# --- Family-grouped fusion + two-gate (READINESS #6, #11) -------------------

from core.schemas.cue_event import Modality  # noqa: E402

# Map each modality to a consensus family. Visual+Physio are wired in Stage 1.
_FAMILY_OF = {
    Modality.VISUAL: "visual",
    Modality.PHYSIOLOGICAL: "physio",
    Modality.AUDIO: "audio",
    Modality.LINGUISTIC: "linguistic",
    Modality.CBCA: "linguistic",
}

# Within a family, the k-th strongest cue is down-weighted by DECORRELATION**k.
# This stops correlated cues in one family from faking independent agreement.
DECORRELATION = 0.5

# A family "votes flag" when its own log-odds contribution implies P >= this.
FAMILY_THRESHOLD = 0.60

# Engine v2 breadth rule: one weak cue is not a family's verdict. A family votes only when at
# least two of its own cues agree, unless the lone cue is a strong, literature-backed one
# (tier <= 2 and effect size d >= LONE_CUE_MIN_D). Families with a single cue (physio) are
# exempt by construction because their only cue is strong.
LONE_CUE_MAX_TIER = 2
LONE_CUE_MIN_D = 0.40


def _can_vote_alone(cue: CueEvent, use_specificity: bool = False) -> bool:
    d = cue.effect_size_d * (specificity_of(cue.cue_id) if use_specificity else 1.0)
    return cue.reliability_tier <= LONE_CUE_MAX_TIER and d >= LONE_CUE_MIN_D


def family_of(modality: Modality) -> str:
    return _FAMILY_OF[modality]


def fuse_by_family(cues: list[CueEvent], prior: float = DEFAULT_PRIOR,
                   require_breadth: bool = False, use_specificity: bool = False) -> dict:
    """Group cues into families; decorrelate within family; sum family contributions.

    Returns combined posterior + per-family log-odds contributions + per-family vote.
    With ``require_breadth`` a family needs two agreeing cues (or one strong cue) to vote.
    With ``use_specificity`` each cue is scaled by its measured specificity (engine v2).
    """
    def w(c: CueEvent) -> float:
        return cue_weight(c) * (specificity_of(c.cue_id) if use_specificity else 1.0)

    grouped: dict[str, list[CueEvent]] = {}
    for cue in cues:
        cue.llr = compute_llr(cue)
        grouped.setdefault(family_of(cue.modality), []).append(cue)

    family_contrib: dict[str, float] = {}
    family_votes: dict[str, bool] = {}
    base_log_odds = logit(prior)
    combined_log_odds = base_log_odds

    for family, members in grouped.items():
        ranked = sorted(members, key=lambda c: abs(c.llr * w(c)), reverse=True)
        contribution = 0.0
        for rank, cue in enumerate(ranked):
            contribution += cue.llr * w(cue) * (DECORRELATION ** rank)
        family_contrib[family] = contribution
        combined_log_odds += contribution
        vote = sigmoid(base_log_odds + contribution) >= FAMILY_THRESHOLD
        if vote and require_breadth:
            positive = [c for c in members if c.z_score > 0]
            vote = len({c.cue_id for c in positive}) >= 2 or any(
                _can_vote_alone(c, use_specificity) for c in positive)
        family_votes[family] = vote

    return {
        "posterior": sigmoid(combined_log_odds),
        "posterior_log_odds": combined_log_odds,
        "families": family_contrib,
        "family_votes": family_votes,
    }


def two_gate(fused: dict, threshold: float = 0.65) -> dict:
    """Two-gate convergence: >=2 independent families vote flag AND combined risk >= threshold."""
    agreeing = [fam for fam, vote in fused.get("family_votes", {}).items() if vote]
    n_agree = len(agreeing)
    gate1 = fused["posterior"] >= threshold
    gate2 = n_agree >= 2
    return {
        "flag": bool(gate1 and gate2),
        "n_agree": n_agree,
        "n_required": 2,
        "agreeing_families": agreeing,
        "gate1_risk": gate1,
        "gate2_convergence": gate2,
    }
