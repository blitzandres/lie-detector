"""Run the whole analysis on one MP4 and write analysis.json (plus mesh.f32 and spectrogram.png).

    python -m blitz_research.pipeline VIDEO --out DIR --subject-pos right [--start 0 --duration 30]
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from . import UNCLEAR, face, fusion, ingest, speech, voice
from .core import resample_to_grid, rnd, robust_baseline, zscore

DISPLAY_ND = 2


def _status(ok: bool, why: str = "") -> dict:
    return {"status": "ok"} if ok else {"status": UNCLEAR, "why": why}


def assign_roles_by_mouth(words: list[dict], frame_t: np.ndarray, jaw: np.ndarray) -> dict[int, str]:
    """The voice cluster whose speech lines up with the subject's mouth movement is the subject."""
    score = {}
    for c in {w["cluster"] for w in words if w.get("cluster") is not None}:
        spans = [(w["start"], w["end"]) for w in words if w.get("cluster") == c]
        m = fusion.in_spans(frame_t, spans)
        ok = np.isfinite(jaw)
        score[c] = float(np.nanmean(jaw[m & ok])) if (m & ok).any() else -1.0
    if not score:
        return {}
    subj = max(score, key=score.get)
    return {c: ("subject" if c == subj else "asker") for c in score}


def analyze(args) -> dict:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = ingest.probe(args.video)
    span = ingest.check_length(meta, args.start, args.duration)
    video = Path(args.video)
    if args.start or args.duration:
        video = ingest.cut_clip(args.video, out / "work.mp4", args.start, span)
        meta = ingest.probe(video)
    wav = ingest.extract_audio(video, out / "audio.wav")
    fps, dur = meta["fps"], meta["duration"]
    notes: list[str] = []

    # ---- transcript and speakers
    words, tx_status = [], _status(False, "not run")
    if args.transcript:
        words = json.load(open(args.transcript))["words"]
        tx_status = {"status": "ok", "source": str(args.transcript)}
    else:
        try:
            from .transcript import transcribe

            tx = transcribe(str(wav), model=args.whisper_model, language=args.language)
            words = tx["words"]
            tx_status = {"status": "ok", "source": f"faster-whisper {tx['model']}", "language": tx["language"]}
        except Exception as exc:  # model download blocked, etc.
            tx_status = _status(False, f"faster-whisper could not run: {type(exc).__name__}: {str(exc)[:160]}")
    spk_status = _status(False, "no transcript")
    if words and not args.turns:
        try:
            from . import transcript as T
            wins = T.speech_windows(words)
            labels = T.cluster_two(T.ecapa_embeddings(str(wav), wins))
            T.label_words(words, wins, labels)
            spk_status = {"status": "ok", "source": "SpeechBrain ECAPA spkrec-ecapa-voxceleb, 2 clusters"}
        except Exception as exc:
            spk_status = _status(False, f"ECAPA could not run: {type(exc).__name__}: {str(exc)[:160]}")

    # ---- voice acoustics
    pt = voice.praat_pitch(str(wav))
    ls = voice.loudness_and_spectrogram(str(wav))
    floor = voice.noise_floor(ls["loudness_db"])
    sounding = voice.sound_mask(ls["loudness_db"], floor)

    # ---- face
    det = face.run_landmarker(str(video), args.face_model, args.subject_pos, fps, meta["width"], meta["height"])
    n_frames = det["landmarks"].shape[0]
    frame_t = np.arange(n_frames) / fps
    found = np.isfinite(det["landmarks"]).all(axis=(1, 2))
    mesh = face.smooth_mesh(det["landmarks"], det["cuts"])
    jitter = face.jitter_report(mesh, det["landmarks"], det["cuts"])
    jitter["cuts"] = [round(c / fps, 2) for c in det["cuts"]]
    jitter["rescued_frames"] = det["rescued_frames"]
    aus = None if args.no_pyfeat else face.pyfeat_aus(str(video), det["landmarks"], fps, every=args.pyfeat_every)
    if aus is None:
        notes.append("py-feat AU weights could not be loaded; AU1, AU4, AU12 and AU24 come from MediaPipe "
                     "blendshapes until huggingface.co is reachable")
    fs = face.face_series(det, aus)
    blinks = face.blink_events(fs["series"].get("blink", np.full(n_frames, np.nan)), fps)

    # ---- roles and turns
    if args.turns:
        turns = []
        for t in json.load(open(args.turns))["turns"]:
            a, b = t["start"] - args.start, t["end"] - args.start
            if b > 0 and a < dur:
                turns.append({"speaker": t["speaker"], "start": max(a, 0.0), "end": min(b, dur), "word_idx": []})
        for w in words:
            w["speaker"] = next((t["speaker"] for t in turns if t["start"] - 0.2 <= w["start"] <= t["end"] + 0.2), None)
        spk_status = {"status": "ok", "source": f"speaker turns given in {Path(args.turns).name}"}
        for t in turns:
            t["word_idx"] = [i for i, w in enumerate(words) if t["start"] - 0.2 <= w["start"] <= t["end"] + 0.2]
    elif words and spk_status["status"] == "ok":
        jaw = face.blendshape(det["blendshapes"], det["blendshape_names"], "jawOpen") if det["blendshapes"] is not None \
            else np.full(n_frames, np.nan)
        roles = assign_roles_by_mouth(words, frame_t, jaw)
        if args.subject_speaker is not None:
            roles = {c: ("subject" if c == args.subject_speaker else "asker") for c in roles}
        for w in words:
            w["speaker"] = roles.get(w.get("cluster"))
        turns = speech.build_turns(words)
        spk_status["roles"] = {str(k): v for k, v in roles.items()}
    else:
        turns = []
    qa = speech.pairs_question_answer(turns, "subject", "asker")

    # ---- questions: neutral vs critical
    given = json.load(open(args.questions))["questions"] if args.questions else None
    for k, q in enumerate(qa):
        q["index"] = k + 1
        q["text"] = " ".join(words[i]["w"] for i in q["q_word_idx"]) if q["q_word_idx"] else None
        if given and k < len(given):
            q["kind"], q["kind_source"] = given[k]["kind"], "you"
        elif q["text"]:
            q["kind"], q["kind_source"] = speech.draft_question_kind(q["text"]), "draft from the transcript"
        else:
            q["kind"], q["kind_source"] = UNCLEAR, "no words to classify"
        sel = np.flatnonzero((ls["t"] >= q["q_start"]) & (ls["t"] <= q["q_end"]) & sounding)
        if sel.size and not q["q_word_idx"]:
            q["q_end"] = round(float(ls["t"][sel[-1]]) + voice.STEP, 2)  # no words: end of the asker's last sound
        until = q["next_start"] if q["next_start"] is not None else dur
        onset = speech.first_sound(ls["t"], sounding, q["q_end"], until)
        q["first_sound"] = onset
        q["latency"] = None if onset is None else round(onset - q["q_end"], 2)
        q["answer_span"] = (q["q_end"], q["a_end"])
        q["disfluencies"] = speech.disfluencies(words, q["a_word_idx"]) if words else []
        q["words_per_second"] = speech.pace(words, q["a_word_idx"]) if words else None
        q["answer_text"] = " ".join(words[i]["w"] for i in q["a_word_idx"]) if q["a_word_idx"] else None
    json.dump({"questions": [{"index": q["index"], "text": q["text"], "kind": q["kind"], "kind_source": q["kind_source"]}
                             for q in qa]}, open(out / "questions_draft.json", "w"), indent=1)

    neutral = [q for q in qa if q["kind"] == "neutral"]
    critical = [q for q in qa if q["kind"] == "critical"]
    answer_spans = [(q["q_end"], q["a_end"]) for q in qa]
    if neutral:
        calm_spans = [(q["first_sound"] or q["a_start"], q["a_end"]) for q in neutral]
        baseline_from = f"{len(neutral)} neutral answers"
    elif qa:
        calm_spans = [(q["first_sound"] or q["a_start"], q["a_end"]) for q in qa]
        baseline_from = "all answers (no neutral questions marked yet)"
        notes.append("baseline uses all answers because no question is marked neutral")
    else:
        calm_spans = [(0.0, dur)]
        answer_spans = [(0.0, dur)]
        baseline_from = "whole recording (no speaker turns, so no questions)"
        notes.append("no speaker turns: baseline and signals use the whole recording, and question-level "
                     "results are unclear")

    # ---- baselines and z-scores (each against the subject's own calm stretches)
    calm_p = fusion.in_spans(pt["t"], calm_spans)
    b_f0 = robust_baseline(pt["f0"][calm_p], min_count=50)
    z_f0 = zscore(pt["f0"], b_f0)
    calm_l = fusion.in_spans(ls["t"], calm_spans) & sounding
    b_loud = robust_baseline(ls["loudness_db"][calm_l], min_count=50, spread_floor=1.0)
    z_loud = np.where(sounding, zscore(ls["loudness_db"], b_loud), np.nan)
    b_lat = robust_baseline([q["latency"] for q in neutral if q["latency"] is not None], min_count=3, spread_floor=0.15)
    b_pace = robust_baseline([q["words_per_second"] for q in neutral if q["words_per_second"]], min_count=3,
                             spread_floor=0.2)
    neutral_secs = sum(b - a for a, b in calm_spans) if neutral else 0
    neutral_disfl = sum(len(q["disfluencies"]) for q in neutral)
    disfl_rate = (neutral_disfl / neutral_secs * fusion.DISFLUENCY_WINDOW) if neutral_secs > 0 and words else None

    face_raw = dict(fs["series"])
    face_raw["head_turn"] = np.abs(face_raw["yaw"] - np.nanmedian(face_raw["yaw"][fusion.in_spans(frame_t, calm_spans)]))
    face_raw["blink_rate"] = fusion.blink_rate_series(blinks, frame_t)
    calm_f = fusion.in_spans(frame_t, calm_spans) & found
    face_z, face_base = {}, {}
    for key in ("AU01", "AU04", "AU12", "AU24", "gaze_down", "head_turn", "blink_rate"):
        if key not in face_raw:
            continue
        spread_floor = {"head_turn": 2.0, "blink_rate": 0.1}.get(key, 0.02)
        b = robust_baseline(face_raw[key][calm_f], min_count=15, spread_floor=spread_floor)
        face_base[key] = b
        face_z[key] = np.where(found, zscore(face_raw[key], b), np.nan)

    # ---- signals
    face_events, micro = fusion.face_signal_events(face_z, frame_t, answer_spans)
    voice_events = []
    voice_events += fusion.voice_series_events(z_f0, pt["t"], "pitch", answer_spans)
    voice_events += fusion.voice_series_events(z_loud, ls["t"], "loudness", answer_spans)
    for q in qa:
        q["latency_z"] = rnd(zscore(np.array([q["latency"] if q["latency"] is not None else np.nan]), b_lat)[0], 2)
        if q["latency_z"] is not None and q["latency_z"] >= 2 and q["first_sound"] is not None:
            voice_events.append({"type": "latency", "channel": "voice", "start": round(q["first_sound"], 2),
                                 "end": round(q["first_sound"] + 0.1, 2), "seconds": q["latency"], "peak_z": q["latency_z"]})
        q["pace_z"] = rnd(zscore(np.array([q["words_per_second"] or np.nan]), b_pace)[0], 2)
        if q["pace_z"] is not None and abs(q["pace_z"]) >= 2:
            voice_events.append({"type": "pace", "channel": "voice", "start": q["a_start"], "end": q["a_end"],
                                 "words_per_second": q["words_per_second"], "peak_z": q["pace_z"]})
        for e in q["disfluencies"]:
            voice_events.append({**e, "channel": "voice"})
    all_events = sorted(voice_events + face_events, key=lambda e: e["start"])
    conv = fusion.convergence_windows(all_events)
    mism = fusion.mismatches([w for w in words if w.get("speaker") == "subject"], frame_t,
                             face_raw["pitch"], face_raw["yaw"]) if words else []

    # ---- timeline at 0.1 s and the stress index
    grid = np.round(np.arange(0, dur, fusion.GRID), 2)
    inside = fusion.in_spans(grid, answer_spans)
    p_term = resample_to_grid(pt["t"], fusion.cap01(z_f0, two_sided=True), grid)
    l_term = np.full(grid.shape, np.nan)
    for q in qa:
        sel = (grid >= q["q_end"]) & (grid < q["a_end"])
        l_term[sel] = float(fusion.cap01(np.array(q["latency_z"]))) if q["latency_z"] is not None else np.nan
    disfl_all = [e for q in qa for e in q["disfluencies"]]
    d_term = fusion.grid_disfluency_term(disfl_all, grid, disfl_rate, answer_spans) if words else np.full(grid.shape, np.nan)
    f_term = fusion.grid_face_term(face_z, frame_t, face_events, found, grid)
    terms = {"pitch": p_term, "latency": l_term, "disfluency": d_term, "face": f_term}
    for k in terms:
        terms[k] = np.where(inside, terms[k], np.nan)
    stress, share = fusion.stress_index(terms)

    # ---- neutral vs critical
    def answer_mean(series, q):
        sel = (grid >= q["q_end"]) & (grid < q["a_end"])
        v = series[sel]
        return float(np.nanmean(v)) if np.isfinite(v).any() else None
    for q in qa:
        q["stress_mean"] = rnd(answer_mean(stress, q), 1)
        q["stress_peak"] = rnd(np.nanmax(stress[(grid >= q["q_end"]) & (grid < q["a_end"])])
                               if np.isfinite(stress[(grid >= q["q_end"]) & (grid < q["a_end"])]).any() else None, 1)
        dur_a = max(q["a_end"] - q["q_end"], 0.1)
        q["signals_per_second"] = round(sum(1 for e in all_events if q["q_end"] <= e["start"] < q["a_end"]) / dur_a, 3)
        q["convergence_windows"] = sum(1 for c in conv if q["q_end"] <= c["start"] < q["a_end"])
    comparison = {
        "stress_mean": fusion.compare([q["stress_mean"] for q in critical], [q["stress_mean"] for q in neutral]),
        "answer_latency": fusion.compare([q["latency"] for q in critical], [q["latency"] for q in neutral]),
        "signals_per_second": fusion.compare([q["signals_per_second"] for q in critical],
                                             [q["signals_per_second"] for q in neutral]),
    }
    per_type = {}
    for typ in sorted({e["type"] for e in all_events}):
        def rate(q, typ=typ):
            return sum(1 for e in all_events if e["type"] == typ and q["q_end"] <= e["start"] < q["a_end"]) / max(
                q["a_end"] - q["q_end"], 0.1)
        per_type[typ] = fusion.compare([rate(q) for q in critical], [rate(q) for q in neutral])
    counts_types = {t for t, r in per_type.items() if r["verdict"] == "stronger on critical"}
    for c in conv:
        q = next((q for q in qa if q["q_end"] <= c["start"] < q["a_end"]), None)
        c["question"] = q["index"] if q else None
        c["question_kind"] = q["kind"] if q else UNCLEAR
        c["counts"] = bool(q and q["kind"] == "critical" and comparison["stress_mean"]["verdict"] == "stronger on critical")
    for e in all_events:
        e["counts"] = e["type"] in counts_types

    # ---- pitch cross-check against pYIN on the subject's calm-or-answer speech
    subj_speech = [(q["first_sound"] or q["a_start"], q["a_end"]) for q in qa] or [(0.0, dur)]
    pyin = voice.pyin_check(ls["y"], ls["sr"], pt["t"], pt["f0"], subj_speech)
    vq = voice.voice_quality(str(wav), [(q["first_sound"] or q["a_start"], q["a_end"]) for q in qa])
    for q, v in zip(qa, vq, strict=False):
        q["voice_quality"] = v

    # ---- write arrays the renderer draws
    mesh.astype(np.float32).tofile(out / "mesh.f32")
    _spectrogram_png(ls["spec_db"], out / "spectrogram.png")
    env_step = 0.05
    hop = int(ls["sr"] * env_step)
    nwin = len(ls["y"]) // hop
    yy = ls["y"][: nwin * hop].reshape(nwin, hop)

    def disp(a):
        return rnd(a, DISPLAY_ND)

    def on_grid(t, v, how="mean"):
        return disp(resample_to_grid(t, v, grid, how))

    face_frames = {k: disp(face_raw[k]) for k in ("AU01", "AU04", "AU12", "AU24", "gaze_down", "blink", "yaw", "pitch")
                   if k in face_raw}
    face_frames["head_turn"] = disp(face_raw["head_turn"])
    face_frames["found"] = found.astype(int).tolist()
    stress_disp = [None if v is None else round(v) for v in rnd(stress, 1)]
    analysis = {
        "schema": "blitz-research/1",
        "video": {"path": str(args.video), "start": args.start, "duration": round(dur, 3), "fps": round(fps, 3),
                  "width": meta["width"], "height": meta["height"], "frames": n_frames},
        "subject": {"position_hint": args.subject_pos, "description": args.subject_desc,
                    "asker_description": args.asker_desc},
        "status": {"transcript": tx_status, "speakers": spk_status,
                   "face": {"status": "ok" if found.mean() > 0.5 else UNCLEAR,
                            "frames_with_subject_face": int(found.sum()), "frames": n_frames,
                            "max_faces_seen": int(det["n_faces"].max()) if n_frames else 0},
                   "action_units": {"source": fs["sources"]}},
        "notes": notes,
        "baseline": {"from": baseline_from, "pitch_hz": b_f0, "loudness_db": b_loud, "latency_s": b_lat,
                     "words_per_second": b_pace, "disfluencies_per_2s": rnd(disfl_rate, 3),
                     "face": {k: v for k, v in face_base.items()}},
        "stress_formula": {
            "text": "S = 100 * (0.30*P + 0.20*L + 0.20*D + 0.30*F) / (sum of readable weights), then a centered 1 s mean",
            "weights": fusion.WEIGHTS, "z_cap": fusion.Z_CAP, "min_readable_weight": fusion.MIN_WEIGHT_FOR_INDEX,
            "P": "pitch deviation |z| vs calm baseline, capped at 3, /3",
            "L": "answer latency z above the neutral-answer baseline, capped at 3, /3, held over the answer",
            "D": "disfluencies in the last 2 s vs the subject's own neutral rate, capped at 3, /3",
            "F": "mean of the two strongest active face signals (passed threshold and duration), capped at 3, /3",
            "note": "weights are a starting draft, not fitted on labelled lies"},
        "face_signal_rules": {k: {"series": v[0], "threshold_z": v[1], "min_duration_s": v[2]}
                              for k, v in fusion.FACE_SIGNALS.items()},
        "words": words,
        "questions": [{k: (rnd(v, 2) if isinstance(v, float) else v) for k, v in q.items()
                       if k not in ("q_word_idx", "a_word_idx", "answer_span")} for q in qa],
        "events": all_events,
        "micro_expressions": micro,
        "blinks": blinks,
        "convergence_windows": conv,
        "mismatches": mism,
        "comparison": {"overall": comparison, "per_signal": per_type},
        "checks": {"mesh_jitter": jitter, "pitch_vs_pyin": pyin,
                   "octave_fixes": pt["octave_fixes"]},
        "timeline": {
            "step": fusion.GRID, "t": [round(x, 1) for x in grid.tolist()],
            "stress": stress_disp,
            "readable_weight": rnd(share, 2),
            "terms": {k: disp(v) for k, v in terms.items()},
            "pitch_hz": on_grid(pt["t"], pt["f0"]),
            "loudness_db": on_grid(ls["t"], np.where(sounding, ls["loudness_db"], np.nan)),
            "smile": on_grid(frame_t, face_raw["AU12"]),
            "lips": on_grid(frame_t, face_raw["AU24"]),
            "gaze": on_grid(frame_t, face_raw.get("gaze_down", np.full(n_frames, np.nan))),
            "in_answer": inside.astype(int).tolist(),
            "latency_counter": fusion.latency_counter(grid, qa),
        },
        "frames": face_frames,
        "waveform": {"step": env_step, "min": rnd(yy.min(1), 3), "max": rnd(yy.max(1), 3)},
        "spectrogram": {"file": "spectrogram.png", "max_hz": 4000, "step": voice.STEP, "top_db": 80},
        "pitch_track": {"step": voice.STEP, "t0": rnd(pt["t"][0], 3), "hz": rnd(pt["f0"], 1)},
        "mesh": {"file": "mesh.f32", "frames": n_frames, "points": face.N_LANDMARKS, "dtype": "float32",
                 "smoothing": f"{face.SMOOTH_MEDIAN}-frame median then Gaussian sigma {face.SMOOTH_SIGMA} frames"},
    }
    with open(out / "analysis.json", "w") as fh:
        json.dump(_clean(analysis), fh, separators=(",", ":"))
    return analysis


def _spectrogram_png(spec_db: np.ndarray, path: Path) -> None:
    import cv2

    img = ((spec_db - spec_db.min()) / max(np.ptp(spec_db), 1e-6) * 255).astype(np.uint8)[::-1]
    cv2.imwrite(str(path), img)


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not math.isfinite(float(o)) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("video")
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--duration", type=float, default=None)
    ap.add_argument("--subject-pos", default="center", help="left, right, center, or x,y in 0..1")
    ap.add_argument("--subject-desc", default=None)
    ap.add_argument("--asker-desc", default=None)
    ap.add_argument("--subject-speaker", type=int, default=None, help="ECAPA cluster id of the subject, if auto picks wrong")
    ap.add_argument("--questions", default=None, help="JSON with your neutral/critical labels, in question order")
    ap.add_argument("--turns", default=None, help="JSON with speaker turns, used instead of ECAPA")
    ap.add_argument("--transcript", default=None, help="JSON with words, used instead of running faster-whisper")
    ap.add_argument("--whisper-model", default="large-v3")
    ap.add_argument("--language", default=None)
    ap.add_argument("--face-model", default="models/face_landmarker.task")
    ap.add_argument("--pyfeat-every", type=int, default=3)
    ap.add_argument("--no-pyfeat", action="store_true")
    args = ap.parse_args(argv)
    a = analyze(args)
    print(json.dumps({"checks": a["checks"], "status": a["status"], "notes": a["notes"],
                      "convergence_windows": len(a["convergence_windows"])}, indent=1, default=str))


if __name__ == "__main__":
    main()
