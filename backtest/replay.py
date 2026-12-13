"""Replay extracted FeatureFrames through the live engine, offline.

A *session* is one person in front of the camera: frames from one or more clips, laid end to
end on a single clock, fed to ``blitz_overlay.pipeline.OverlaySession.process`` exactly as the
WebSocket server would. Each clip is a *segment*; we keep per-segment summaries of what the
overlay would have shown (status, risk, which families voted) so they can be scored against
the clip's label.

Nothing here changes engine behaviour: the session uses the engine's own defaults (90 s
rolling baseline, 0.65 gate) unless the caller passes different values, and every override is
recorded in the result so the report can say what was run.
"""
from __future__ import annotations

import tempfile
from collections import Counter
from dataclasses import dataclass, field

from backtest.frames import TranscriptWindow, timed_words

GAP_MS = 500  # clock gap inserted between clips (the person pausing between answers)


@dataclass
class Segment:
    key: str                     # clip id
    frames: list[dict]           # extracted frames, ts relative to the clip start
    label: str | None = None     # e.g. "lie"/"truth", or an emotion code
    group: str | None = None     # e.g. subject id
    transcript: str | None = None
    meta: dict = field(default_factory=dict)


@dataclass
class SegmentResult:
    key: str
    label: str | None
    group: str | None
    n_frames: int
    n_scored: int                # frames after calibration with a face
    face_rate: float
    calibrating_frac: float
    mean_risk: float
    max_risk: float
    p90_risk: float
    flag_frac: float
    watch_or_flag_frac: float
    any_flag: bool
    status_counts: dict
    family_vote_frac: dict       # family -> fraction of scored frames voting flag
    cue_fire_frac: dict          # cue_id -> fraction of scored frames it was active
    blendshape_mean: dict        # mean blendshape coefficients (for emotion readers)
    blendshape_p90: dict
    meta: dict
    counterfactual: dict | None = None   # backtest.counterfactual.segment_flags, if recorded

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def _summarise(seg: Segment, outs: list[dict], frames: list[dict]) -> SegmentResult:
    res = _summarise_core(seg, outs, frames)
    recs = [o["_cf"] for o in outs
            if o.get("_cf") is not None and o["status"] != "CALIBRATING" and o.get("_face")]
    if any("_cf" in o for o in outs):
        from backtest.counterfactual import segment_flags

        cf = segment_flags(recs)
        cf["engine_mismatch_frames"] = sum(
            1 for o in outs if o.get("_cf") is not None and o["status"] != "CALIBRATING"
            and o.get("_face") and o["_cf"].base != (o["status"] == "FLAG"))
        res.counterfactual = cf
    return res


def _summarise_core(seg: Segment, outs: list[dict], frames: list[dict]) -> SegmentResult:
    n = len(outs)
    scored = [o for o in outs if o["status"] != "CALIBRATING" and o.get("_face")]
    risks = sorted(o["risk"] for o in scored)
    statuses = Counter(o["status"] for o in outs)
    fam_votes: Counter = Counter()
    cue_fires: Counter = Counter()
    for o in scored:
        for f in o["families"]:
            if f["vote"]:
                fam_votes[f["name"]] += 1
        for c in o["active_cues"]:
            cue_fires[c["cue_id"]] += 1
    ns = max(1, len(scored))

    bs_sum: Counter = Counter()
    bs_vals: dict[str, list[float]] = {}
    nf = 0
    for fr in frames:
        if not fr.get("face_present"):
            continue
        nf += 1
        for k, v in (fr.get("blendshapes") or {}).items():
            bs_sum[k] += v
            bs_vals.setdefault(k, []).append(v)
    bs_mean = {k: v / nf for k, v in bs_sum.items()} if nf else {}
    bs_p90 = {k: sorted(v)[int(0.9 * (len(v) - 1))] for k, v in bs_vals.items()}

    def pct(p: float) -> float:
        return risks[int(p * (len(risks) - 1))] if risks else 0.0

    return SegmentResult(
        key=seg.key, label=seg.label, group=seg.group,
        n_frames=n, n_scored=len(scored),
        face_rate=(nf / len(frames)) if frames else 0.0,
        calibrating_frac=statuses.get("CALIBRATING", 0) / max(1, n),
        mean_risk=(sum(risks) / len(risks)) if risks else 0.0,
        max_risk=risks[-1] if risks else 0.0,
        p90_risk=pct(0.9),
        flag_frac=sum(1 for o in scored if o["status"] == "FLAG") / ns,
        watch_or_flag_frac=sum(1 for o in scored if o["status"] in ("FLAG", "WATCH")) / ns,
        any_flag=any(o["status"] == "FLAG" for o in scored),
        status_counts=dict(statuses),
        family_vote_frac={k: v / ns for k, v in fam_votes.items()},
        cue_fire_frac={k: v / ns for k, v in cue_fires.items()},
        blendshape_mean=bs_mean, blendshape_p90=bs_p90,
        meta=dict(seg.meta),
    )


def run_session(segments: list[Segment], *, baseline_seconds: int = 90, gate: float = 0.65,
                score_segments: set[str] | None = None, use_transcripts: bool = True,
                session_factory=None, counterfactual: bool = False,
                ) -> tuple[list[SegmentResult], dict]:
    """Feed ``segments`` back to back through one OverlaySession.

    ``score_segments`` limits which segments are summarised (others still feed the baseline,
    e.g. calibration clips). ``counterfactual`` records each frame's cues and re-scores them
    with each cue, family or rule changed (see ``backtest.counterfactual``); it reads the
    consensus inputs and changes nothing the engine shows. Returns (results, session_info).
    """
    if session_factory is None:
        from blitz_overlay.pipeline import OverlaySession

        def session_factory(**kw):
            return OverlaySession(**kw)

    log_dir = tempfile.mkdtemp(prefix="blitz-backtest-logs-")
    session = session_factory(gate_threshold=gate, baseline_seconds=baseline_seconds,
                              log_dir=log_dir)
    cf_box: list = []
    if counterfactual:
        from backtest.counterfactual import score_frame, to_cues

        orig_build = session.consensus.build

        def build(*a, **kw):
            cues = kw["cues"] if "cues" in kw else a[0]
            calibrating = kw["calibrating"] if "calibrating" in kw else a[1]
            cf_box.append(None if calibrating else score_frame(to_cues(cues)))
            return orig_build(*a, **kw)

        session.consensus.build = build
    transcript = TranscriptWindow()
    offset = 0
    results: list[SegmentResult] = []
    calibrated_at_ms: int | None = None
    for seg in segments:
        frames = seg.frames
        dur = frames[-1]["ts"] if frames else 0
        words = (timed_words(seg.transcript, offset, offset + dur)
                 if (use_transcripts and seg.transcript) else [])
        wi = 0
        outs: list[dict] = []
        for fr in frames:
            raw = dict(fr)
            raw["ts"] = fr["ts"] + offset
            while wi < len(words) and words[wi][1] <= raw["ts"]:
                transcript.push(words[wi][0], words[wi][1])
                wi += 1
            snap = transcript.snapshot()
            if snap is not None:
                raw["transcript"] = snap
            out = session.process(raw).to_dict()
            out["_face"] = bool(fr.get("face_present"))
            if counterfactual:
                out["_cf"] = cf_box.pop() if cf_box else None
                cf_box.clear()
            if calibrated_at_ms is None and out["status"] != "CALIBRATING":
                calibrated_at_ms = raw["ts"]
            outs.append(out)
        if score_segments is None or seg.key in score_segments:
            results.append(_summarise(seg, outs, frames))
        offset += dur + GAP_MS
    info = {"baseline_seconds": baseline_seconds, "gate": gate, "total_ms": offset,
            "calibrated_at_ms": calibrated_at_ms}
    return results, info
