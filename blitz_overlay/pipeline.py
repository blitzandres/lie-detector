"""Per-connection live pipeline: feature frame -> consensus payload (spec §3)."""
from __future__ import annotations

import threading
import uuid
from pathlib import Path

from blitz_overlay.affect import AffectTracker
from blitz_overlay.assessment import assess
from blitz_overlay.bell import BellController, map_sensitivity
from blitz_overlay.calibration_status import compute_calibration
from blitz_overlay.consensus import ConsensusBuilder
from blitz_overlay.content.fusion import fuse_turn
from blitz_overlay.content.judge import ContentJudge, StubContentJudge
from blitz_overlay.content.timeline import TimelineBuffer
from blitz_overlay.cues.affect import AFFECT_DETECTORS
from blitz_overlay.cues.audio import AUDIO_DETECTORS
from blitz_overlay.cues.linguistic import LINGUISTIC_DETECTORS
from blitz_overlay.cues.physio import RppgHeartRate
from blitz_overlay.cues.visual import VISUAL_DETECTORS
from blitz_overlay.evidence import EvidenceShaper
from blitz_overlay.logger import PredictionLogger
from blitz_overlay.schemas import Consensus, CueRow, FeatureFrame
from blitz_overlay.synchrony import SynchronyDetector
from blitz_overlay.voice_emotion import VoiceEmotionAnalyzer
from core.calibration import RollingBaseline
from core.fusion.bayesian_fusion import fuse_by_family

EMIT_EVERY_MS = 100  # throttle consensus emission to ~10 Hz

ENGINE_VERSIONS = ("v2", "v1")
DEFAULT_ENGINE = "v2"
# v2 calm gate: a frame may teach the baseline only if it fires no cue and few cues are far out.
CALM_FAR_Z = 2.5
CALM_FAR_SHARE = 0.15
BASELINE_MIN_KEEP = 300      # ~10 s of frames per cue, whatever happens
BASELINE_REFRESH_MS = 250    # recompute median/MAD at most 4x a second


class OverlaySession:
    def __init__(self, gate_threshold: float = 0.65, baseline_seconds: int = 90,
                 fps: float = 30.0, log_dir: str | Path = "logs",
                 content_judge: ContentJudge | None = None,
                 voice_emotion: VoiceEmotionAnalyzer | None = None,
                 engine: str = DEFAULT_ENGINE):
        if engine not in ENGINE_VERSIONS:
            raise ValueError(f"engine must be one of {ENGINE_VERSIONS}, got {engine!r}")
        self.engine = engine
        v2 = engine == "v2"
        self.session_id = uuid.uuid4().hex[:12]
        self.heart = RppgHeartRate(fps=fps, method="pos" if v2 else "chrom")
        self.detectors = (
            [cls() for cls in VISUAL_DETECTORS]
            + [cls() for cls in AUDIO_DETECTORS]
            + [cls() for cls in LINGUISTIC_DETECTORS]
            + [self.heart]
            + [cls() for cls in AFFECT_DETECTORS]
        )
        if v2:
            self.baseline = RollingBaseline(baseline_seconds=baseline_seconds, gated=True,
                                            min_keep=BASELINE_MIN_KEEP,
                                            refresh_ms=BASELINE_REFRESH_MS)
        else:
            self.baseline = RollingBaseline(baseline_seconds=baseline_seconds)
        self.shaper = EvidenceShaper() if v2 else None
        self._det_by_id = {d.cue_id: d for d in self.detectors}
        self.consensus = ConsensusBuilder(gate_threshold=gate_threshold, require_breadth=v2)
        self.logger = PredictionLogger(self.session_id, log_dir=log_dir)
        self.regions = {d.cue_id: d.region for d in self.detectors}
        self._cue_family = {d.cue_id: d.family for d in self.detectors}
        self._last_emit_ts = -EMIT_EVERY_MS
        self._last_consensus: Consensus | None = None
        self._last_transcript_seq: int | None = None
        self.synchrony = SynchronyDetector()
        self.bell = BellController()
        self.timeline = TimelineBuffer()
        self.content_judge: ContentJudge = content_judge or StubContentJudge()
        self._turn_history: list[dict] = []
        # Emotion readout (non-voting) + optional speech-emotion model.
        self.affect = AffectTracker()
        self.voice_emotion = voice_emotion
        self._voice_lock = threading.Lock()
        self._voice_pending: dict | None = None
        # Active-calibration (hard gate): completes only when every producing cue has a base.
        self._det_meta = [(d.cue_id, d.family, d.cue_id.split(".")[-1]) for d in self.detectors]
        self._calib_target = baseline_seconds
        self._calib_timeout = baseline_seconds + 60   # safety escape so a dead channel can't strand us
        self._calibrated = False

    def _calibration(self) -> tuple[bool, dict]:
        obs = {cid: self.baseline.observation_count(cid) for cid, _, _ in self._det_meta}
        calibrating, calib = compute_calibration(
            self._det_meta, obs, self.baseline.elapsed_seconds, self._calib_target,
            timeout_s=self._calib_timeout, already_calibrated=self._calibrated)
        if not calibrating:
            self._calibrated = True
        return calibrating, calib

    def _apply_sensitivity(self, frame: FeatureFrame) -> None:
        if not frame.config:
            return
        s = frame.config.get("sensitivity")
        if s is None:
            return
        params = map_sensitivity(float(s))
        self.synchrony.set_params(lit_z=params["lit_z"], k=params["k"])
        self.bell.set_params(risk_floor=params["risk_floor"])

    def _build_cue_rows(self, directed_z: dict[str, float], measured: set[str],
                        shaped=None) -> list[CueRow]:
        rows = []
        for det in self.detectors:
            z = directed_z.get(det.cue_id, 0.0)
            sc = shaped.cues.get(det.cue_id) if shaped is not None else None
            rows.append(CueRow(
                cue_id=det.cue_id, family=det.family, region=det.region,
                label=det.cue_id.split(".")[-1],
                z=z, lit=z >= self.synchrony.lit_z, online=det.cue_id in measured,
                raw_z=sc.raw_z if sc else None,
                explained_by=sc.explained_by if sc else None,
            ))
        return rows

    def _family_of_cue(self, cue_id: str) -> str:
        return self._cue_family.get(cue_id, "visual")

    def process(self, raw: dict) -> Consensus:
        frame = FeatureFrame.from_dict(raw)

        self._apply_sensitivity(frame)

        # Per-utterance gate: a repeated transcript seq is treated as absent so the
        # rolling baseline samples linguistic cues per utterance, not per 30 Hz frame.
        if frame.transcript is not None:
            seq = frame.transcript.get("seq")
            if seq is not None and seq == self._last_transcript_seq:
                frame.transcript = None
            else:
                self._last_transcript_seq = seq

        # A fresh voice-emotion result is consumed by exactly one frame (one sample per utterance).
        # Held while no face is visible so the vocal cue never loses an utterance.
        frame.voice_affect = self._take_voice_result() if frame.face_present else None
        if frame.voice_affect is not None:
            self.affect.update_voice(frame.ts, frame.voice_affect.get("probs"),
                                     frame.voice_affect.get("model", ""))
        if frame.face_present:
            if self.engine == "v2":
                self.affect.calibrating = self.baseline.is_calibrating
            self.affect.update_face(frame.ts, frame.affect)
        affect = self.affect.snapshot(frame.ts, voice_enabled=self.voice_emotion is not None)

        if not frame.face_present:
            convergence = self.synchrony.update(frame.ts, [])
            bell = self.bell.update(frame.ts, convergence, 0.0)
            calibrating, calibration = self._calibration()
            if calibrating:
                calibration["guidance"] = "No face detected — look at the camera to calibrate."
            out = self.consensus.build(
                cues=[], calibrating=calibrating, ts=frame.ts,
                regions=self.regions, message="No subject detected — cues paused.",
                cue_rows=self._build_cue_rows({}, set()),
                convergence=convergence, bell=bell, calibration=calibration, affect=affect)
            out.engine = self.engine
            out.assessment = assess(
                status=out.status, risk=out.risk, cues=[], online_families=set(),
                face_confidence=0.0, pulse_quality=None,
                calibration_progress=self._calib_progress(calibrating))
            self._last_consensus = out
            self.logger.log(out, baseline_mode=self.baseline.mode)
            return out

        if self.engine == "v2":
            return self._process_v2(frame, affect)

        # 1) measure every cue, 2) feed the baseline once per frame, 3) score deviations
        measurements: dict[str, float] = {}
        for det in self.detectors:
            value = det.measure(frame)
            if value is not None:
                measurements[det.cue_id] = value
        self.baseline.update(measurements, ts_ms=frame.ts)

        # compute continuous family liveness (even below the z>=2 cue threshold)
        online_families: set[str] = set()
        family_activity: dict[str, float] = {}
        directed_z: dict[str, float] = {}
        for det in self.detectors:
            if det.cue_id not in measurements:
                continue
            fam = det.family
            online_families.add(fam)
            raw_z = self.baseline.normalize(det.cue_id, measurements[det.cue_id])
            directed_z[det.cue_id] = raw_z * det.direction
            level = max(0.0, min(1.0, abs(raw_z) / 6.0))
            family_activity[fam] = max(family_activity.get(fam, 0.0), level)

        self.timeline.add(frame.ts, [(cid, self._family_of_cue(cid), z) for cid, z in directed_z.items()])

        cues = []
        for det in self.detectors:
            if det.cue_id not in measurements:
                continue
            event = det.update(frame, self.baseline, value=measurements[det.cue_id])
            if event is not None:
                cues.append(event)

        calibrating, calibration = self._calibration()

        cue_levels = [(cid, self._family_of_cue(cid), z) for cid, z in directed_z.items()]
        convergence = self.synchrony.update(frame.ts, cue_levels)
        posterior = 0.0 if calibrating else fuse_by_family(cues)["posterior"]
        bell = self.bell.update(frame.ts, convergence, posterior)
        cue_rows = self._build_cue_rows(directed_z, set(measurements.keys()))

        out = self.consensus.build(
            cues=cues, calibrating=calibrating, ts=frame.ts,
            regions=self.regions,
            online_families=online_families, family_activity=family_activity,
            cue_rows=cue_rows, convergence=convergence, bell=bell, calibration=calibration,
            affect=affect)
        out.engine = self.engine
        out.assessment = assess(
            status=out.status, risk=out.risk, cues=cues, online_families=online_families,
            face_confidence=frame.confidence, pulse_quality=None,
            calibration_progress=self._calib_progress(calibrating), n_agree=out.n_agree)
        self._last_consensus = out
        self.logger.log(out, baseline_mode=self.baseline.mode)
        return out

    # ── engine v2 ─────────────────────────────────────────────────────────────────────────
    def _calib_progress(self, calibrating: bool) -> float:
        if not calibrating:
            return 1.0
        return max(0.0, min(1.0, self.baseline.elapsed_seconds / max(1, self._calib_target)))

    def _process_v2(self, frame: FeatureFrame, affect: dict) -> Consensus:
        """Score first, then let only calm frames teach the baseline (see docs/EVIDENCE.md)."""
        measurements: dict[str, float] = {}
        for det in self.detectors:
            value = det.measure(frame)
            if value is not None:
                measurements[det.cue_id] = value

        calibrating, calibration = self._calibration()
        # The shaper keeps its own resting profile, so it reads the model's raw probabilities.
        face = (affect.get("face") or {}) if affect else {}
        face_probs = face.get("raw_probs") or face.get("probs")

        raw_z: dict[str, float] = {}
        online_families: set[str] = set()
        family_activity: dict[str, float] = {}
        for cid, value in measurements.items():
            det = self._det_by_id[cid]
            online_families.add(det.family)
            z = self.baseline.normalize(cid, value)
            raw_z[cid] = z * det.direction
            level = max(0.0, min(1.0, abs(z) / 6.0))
            family_activity[det.family] = max(family_activity.get(det.family, 0.0), level)

        if calibrating:
            self.shaper.observe_calibration(face_probs)
            shaped = None
            directed_z = raw_z
            cues = []
        else:
            shaped = self.shaper.shape(frame.ts, raw_z, face_probs)
            directed_z = {cid: sc.z for cid, sc in shaped.cues.items()}
            cues = []
            for cid, z in directed_z.items():
                ev = self._det_by_id[cid].event(frame, measurements[cid], z)
                if ev is not None:
                    cues.append(ev)

        # Calm gate: only frames that fire nothing and are mostly near baseline may adapt it.
        far = sum(1 for z in raw_z.values() if abs(z) >= CALM_FAR_Z)
        calm = not cues and (far <= CALM_FAR_SHARE * max(1, len(raw_z)))
        self.baseline.update(measurements, ts_ms=frame.ts, adapt=calm)

        self.timeline.add(frame.ts, [(cid, self._family_of_cue(cid), z) for cid, z in directed_z.items()])
        cue_levels = [(cid, self._family_of_cue(cid), z) for cid, z in directed_z.items()]
        convergence = self.synchrony.update(frame.ts, cue_levels)
        posterior = 0.0 if calibrating else self.consensus.fuse(cues)["posterior"]
        bell = self.bell.update(frame.ts, convergence, posterior)
        cue_rows = self._build_cue_rows(directed_z, set(measurements.keys()), shaped)

        out = self.consensus.build(
            cues=cues, calibrating=calibrating, ts=frame.ts, regions=self.regions,
            online_families=online_families, family_activity=family_activity,
            cue_rows=cue_rows, convergence=convergence, bell=bell, calibration=calibration,
            affect=affect)
        out.engine = self.engine
        pulse = self.heart.last_pulse
        out.physio = dict(pulse) if pulse else {}
        out.assessment = assess(
            status=out.status, risk=out.risk, cues=cues, online_families=online_families,
            face_confidence=frame.confidence,
            pulse_quality=(pulse or {}).get("quality") if pulse else None,
            calibration_progress=self._calib_progress(calibrating),
            explained=shaped.explained() if shaped else (), n_agree=out.n_agree)
        if shaped is not None:
            out.assessment["expression_level"] = round(shaped.expression_level, 2)
            out.assessment["emotion_shift"] = shaped.emotion_excess
            out.assessment["baseline_learning"] = calm
        self._last_consensus = out
        self.logger.log(out, baseline_mode=self.baseline.mode)
        return out

    def analyze_voice(self, pcm_b64: str, sample_rate: int) -> dict | None:
        """Run the optional speech-emotion model on one chunk (call off the event loop).

        The result is queued and attached to the next processed frame. Audio is never stored.
        """
        if self.voice_emotion is None:
            return None
        result = self.voice_emotion.analyze(pcm_b64, sample_rate)
        if result is not None:
            with self._voice_lock:
                self._voice_pending = result
        return result

    def _take_voice_result(self) -> dict | None:
        with self._voice_lock:
            pending, self._voice_pending = self._voice_pending, None
        return pending

    def judge_turn(self, question: str, answer: str, t0: int, t1: int) -> dict:
        """Content-first verdict for one Q&A turn, fused with the cue activity in [t0, t1]."""
        verdict = self.content_judge.judge(question, answer, self._turn_history, self.baseline)
        cue_window = self.timeline.window(t0, t1)
        result = fuse_turn(verdict, cue_window)
        result["content"] = verdict.to_dict()
        result["cue_window"] = cue_window
        result["question"] = question
        if verdict.available:
            self._turn_history.append({"question": question, "answer": answer})
        return result

    def should_emit(self, ts: int) -> bool:
        if ts - self._last_emit_ts >= EMIT_EVERY_MS:
            self._last_emit_ts = ts
            return True
        return False
