"""Counterfactual scoring: what the overlay would have shown with one thing changed.

During a replay we record, for every frame the engine scores, the cue events that went into
the consensus (``ConsensusBuilder.build``). Each cue's robust z comes from its own rolling
baseline, so removing a cue from the fusion does not change any other cue's z. Re-running
the engine's family fusion and two-gate rule on the recorded cues, minus one cue (or one
family, or with one rule changed), therefore gives exactly the status the engine would have
shown, with no second replay.

That turns one replay into a ranking: for each cue, how many truthful clips would lose their
lie flag if that cue were switched off, and for each family and rule change the same. On a
labelled deception set the same numbers give each cue's effect on hits as well as false flags.

``fuse`` re-implements ``core.fusion.bayesian_fusion.fuse_by_family`` + ``two_gate`` on plain
tuples for speed; ``tests/backtest_harness/test_counterfactual.py`` checks it matches the
engine on random cue sets.
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

DEFAULT_PRIOR = 0.30
FAMILY_THRESHOLD = 0.60
DECORRELATION = 0.5
GATE = 0.65


@dataclass(frozen=True)
class Cue:
    cue_id: str
    family: str
    d: float      # effect size
    z: float      # directed robust z (>= the cue's firing threshold)
    w: float      # cue_weight: quality x phase x tier
    tier: int


def _logit(p: float) -> float:
    p = max(1e-6, min(1 - 1e-6, p))
    return math.log(p / (1 - p))


def _sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


def fuse(cues, *, gate: float = GATE, family_threshold: float = FAMILY_THRESHOLD,
         min_families: int = 2, min_cues_per_family: int = 1, z_cap: float | None = None,
         prior: float = DEFAULT_PRIOR) -> tuple[bool, float, int]:
    """Return (flag, posterior, n_families_voting) for ``cues`` under the given rules."""
    base = _logit(prior)
    grouped: dict[str, list[float]] = defaultdict(list)
    for c in cues:
        z = c.z if z_cap is None else min(c.z, z_cap)
        grouped[c.family].append((c.d * z - c.d * c.d / 2) * c.w)
    combined = base
    votes = 0
    for vals in grouped.values():
        ranked = sorted(vals, key=abs, reverse=True)
        contrib = sum(v * DECORRELATION ** i for i, v in enumerate(ranked))
        combined += contrib
        if len(vals) >= min_cues_per_family and _sigmoid(base + contrib) >= family_threshold:
            votes += 1
    post = _sigmoid(combined)
    return (post >= gate and votes >= min_families), post, votes


# Rule changes tried on every recorded frame. Each is a dict of ``fuse`` keyword arguments,
# or a filter on the cue list. Engine defaults are gate 0.65, family threshold 0.60, 2 families.
RULES: dict[str, dict] = {
    "z_cap_3": {"z_cap": 3.0},
    "gate_0.75": {"gate": 0.75},
    "gate_0.85": {"gate": 0.85},
    "family_threshold_0.70": {"family_threshold": 0.70},
    "three_families": {"min_families": 3},
    "two_cues_per_family": {"min_cues_per_family": 2},
    "no_tier4_cues": {"_drop_tier": 4},
    "z_cap_3+two_cues_per_family": {"z_cap": 3.0, "min_cues_per_family": 2},
}


def _apply_rule(cues, rule: dict) -> bool:
    kw = dict(rule)
    drop = kw.pop("_drop_tier", None)
    if drop is not None:
        cues = [c for c in cues if c.tier != drop]
    return fuse(cues, **kw)[0]


def to_cues(events) -> tuple[Cue, ...]:
    """Convert the engine's CueEvents to ``Cue`` tuples (uses the engine's own weight)."""
    from core.fusion.bayesian_fusion import cue_weight, family_of

    return tuple(Cue(e.cue_id, family_of(e.modality), float(e.effect_size_d), float(e.z_score),
                     float(cue_weight(e)), int(e.reliability_tier)) for e in events)


@dataclass
class FrameRecord:
    present: frozenset          # cue ids in the fusion this frame
    families: frozenset
    base: bool                  # flag as recomputed (must equal the engine's)
    without_cue: frozenset      # cue ids whose removal changes the flag this frame
    without_family: frozenset   # families whose removal changes the flag this frame
    rules: frozenset            # rule names that change the flag this frame


def score_frame(cues: tuple[Cue, ...]) -> FrameRecord:
    base = fuse(cues)[0]
    ids = frozenset(c.cue_id for c in cues)
    fams = frozenset(c.family for c in cues)
    wc = frozenset(cid for cid in ids if fuse([c for c in cues if c.cue_id != cid])[0] != base)
    wf = frozenset(f for f in fams if fuse([c for c in cues if c.family != f])[0] != base)
    wr = frozenset(name for name, rule in RULES.items() if _apply_rule(cues, rule) != base)
    return FrameRecord(ids, fams, base, wc, wf, wr)


def segment_flags(records: list[FrameRecord]) -> dict:
    """Per-segment any-flag under each scenario.

    Returns {"base": bool, "cue": {id: bool}, "family": {f: bool}, "rule": {name: bool},
    "cue_present": {id: frames}, "cue_in_flag": {id: flagged frames it was part of}}.
    Scenarios a segment never touched equal ``base`` and are left out to keep results small.
    """
    base_any = any(r.base for r in records)
    out = {"base": base_any, "cue": {}, "family": {}, "rule": {},
           "cue_present": defaultdict(int), "cue_in_flag": defaultdict(int)}
    touched_c, touched_f, touched_r = set(), set(), set()
    for r in records:
        touched_c |= r.without_cue
        touched_f |= r.without_family
        touched_r |= r.rules
        for cid in r.present:
            out["cue_present"][cid] += 1
            if r.base:
                out["cue_in_flag"][cid] += 1
    for cid in touched_c:
        out["cue"][cid] = any(r.base != (cid in r.without_cue) for r in records)
    for f in touched_f:
        out["family"][f] = any(r.base != (f in r.without_family) for r in records)
    for name in touched_r:
        out["rule"][name] = any(r.base != (name in r.rules) for r in records)
    out["cue_present"] = dict(out["cue_present"])
    out["cue_in_flag"] = dict(out["cue_in_flag"])
    return out


def scenario_rates(segs: list[dict], kind: str, names) -> dict:
    """Any-flag rate across ``segs`` (each with a "counterfactual" entry) per scenario."""
    out = {}
    for name in names:
        out[name] = sum(s["counterfactual"][kind].get(name, s["counterfactual"]["base"])
                        for s in segs) / max(1, len(segs))
    return out


def all_names(segs: list[dict], kind: str) -> list[str]:
    names = set()
    for s in segs:
        names |= set(s["counterfactual"][kind])
        if kind == "cue":
            names |= set(s["counterfactual"]["cue_present"])
    if kind == "rule":
        names |= set(RULES)
    return sorted(names)


def _group_rates(flags_by_seg: np.ndarray, groups: np.ndarray, n_boot: int, seed: int):
    """Point rate and the bootstrap draws (whole groups resampled) for a 2-D flag matrix.

    ``flags_by_seg`` is (n_segments, n_scenarios). Returns (rates, draws) with draws shaped
    (n_boot, n_scenarios).
    """
    uniq, inv = np.unique(groups, return_inverse=True)
    sums = np.zeros((len(uniq), flags_by_seg.shape[1]))
    np.add.at(sums, inv, flags_by_seg)
    counts = np.bincount(inv, minlength=len(uniq)).astype(float)
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    w = np.zeros((n_boot, len(uniq)))
    for b in range(n_boot):
        np.add.at(w[b], picks[b], 1.0)
    draws = (w @ sums) / (w @ counts)[:, None]
    return flags_by_seg.mean(axis=0), draws


def rank(segs: list[dict], positive: set[str] | None = None, n_boot: int = 1000,
         seed: int = 0) -> dict:
    """Rank every cue, family and rule change by its effect on lie flags.

    ``segs`` are segment results with a "counterfactual" entry, a "label" and a "group"
    (the person). Clips whose label is in ``positive`` are lies; all others are truthful.
    For each scenario we report the false-flag rate on truthful clips (and the hit rate on
    lies, if any), the change from the engine as shipped, and a 95% interval that resamples
    whole people, so one talkative actor cannot make a cue look important.
    """
    segs = [s for s in segs if s.get("counterfactual") is not None and s["n_scored"] > 0]
    positive = positive or set()
    names = {k: all_names(segs, k) for k in ("cue", "family", "rule")}
    cols = [("base", "base")] + [(k, n) for k in ("cue", "family", "rule") for n in names[k]]

    def flag(s, kind, name):
        cf = s["counterfactual"]
        return cf["base"] if kind == "base" else cf[kind].get(name, cf["base"])

    mat = np.array([[flag(s, k, n) for k, n in cols] for s in segs], dtype=float)
    groups = np.array([str(s["group"]) for s in segs])
    is_lie = np.array([s["label"] in positive for s in segs])

    out: dict = {"clips_truthful": int((~is_lie).sum()), "clips_lie": int(is_lie.sum()),
                 "people": int(len(np.unique(groups)))}
    for part, mask in (("false_flag", ~is_lie), ("hit", is_lie)):
        if not mask.any():
            continue
        rates, draws = _group_rates(mat[mask], groups[mask], n_boot, seed)
        diff = draws - draws[:, :1]
        lo = np.nanquantile(diff, 0.025, axis=0)
        hi = np.nanquantile(diff, 0.975, axis=0)
        blo, bhi = np.nanquantile(draws[:, 0], [0.025, 0.975])
        out[f"{part}_rate"] = {"rate": float(rates[0]), "ci95": [float(blo), float(bhi)]}
        for i, (k, n) in enumerate(cols[1:], start=1):
            row = out.setdefault(k, {}).setdefault(n, {})
            row[f"{part}_rate"] = float(rates[i])
            row[f"{part}_change"] = float(rates[i] - rates[0])
            row[f"{part}_change_ci95"] = [float(lo[i]), float(hi[i])]

    # How often each cue is part of a flagged frame (truthful clips), for context.
    present, in_flag = defaultdict(int), defaultdict(int)
    for s, lie in zip(segs, is_lie, strict=True):
        if lie:
            continue
        for cid, v in s["counterfactual"]["cue_present"].items():
            present[cid] += v
        for cid, v in s["counterfactual"]["cue_in_flag"].items():
            in_flag[cid] += v
    total_flag_frames = sum(s["flag_frac"] * s["n_scored"] for s, lie in zip(segs, is_lie, strict=True)
                            if not lie)
    for cid, row in out.get("cue", {}).items():
        row["share_of_flagged_frames"] = in_flag.get(cid, 0) / max(1.0, total_flag_frames)
    for k in ("cue", "family", "rule"):
        if k in out:
            key = "false_flag_change" if "false_flag_rate" in out else "hit_change"
            out[k] = dict(sorted(out[k].items(), key=lambda kv: kv[1].get(key, 0.0)))
    out["engine_mismatch_frames"] = int(sum(s["counterfactual"].get("engine_mismatch_frames", 0)
                                            for s in segs))
    return out
