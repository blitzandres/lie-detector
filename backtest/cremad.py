"""CREMA-D backtest: emotion reading + false-flag rate on truthful emotional speech.

CREMA-D (Cao et al. 2014; Open Database License) has 7,442 short clips of 91 actors saying 12
fixed sentences in six emotions: anger, disgust, fear, happy, neutral, sad. Every sentence is
scripted and *truthful*, which makes it useful twice over:

1. Emotion reading: score emotion readers against the acted emotion (and against what human
   raters saw in the same clips with the sound off).
2. False alarms: any deception FLAG the engine raises here is a false positive. Breaking that
   down by emotion shows whether the engine confuses "emotional" with "deceptive".

Usage::

    python -m backtest.cremad --data-dir ~/.cache/blitz-backtest --workers 4 --out backtest_results/cremad

Downloads go to --data-dir (never into the repo). By default the full set is used; pass
--actors 20 for a faster run.
"""
from __future__ import annotations

import argparse
import csv
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from backtest import metrics
from backtest.common import DEFAULT_DATA_DIR, download, download_many, git_rev, pct, write_json
from backtest.emotion import engine_reader, feature_vector, grouped_cv_predict, rule_reader

RAW = "https://raw.githubusercontent.com/CheyneyComputerScience/CREMA-D/master/"
LFS = "https://media.githubusercontent.com/media/CheyneyComputerScience/CREMA-D/master/"
EMO = {"ANG": "angry", "DIS": "disgust", "FEA": "fearful", "HAP": "happy", "NEU": "neutral",
       "SAD": "sad"}
LABELS = ["neutral", "happy", "sad", "angry", "fearful", "disgust"]
# finishedResponses queryType: 1 = voice only, 2 = face only, 3 = audio-visual (CREMA-D README).
VOTE_MODES = {"1": "voice_only", "2": "face_only", "3": "audio_visual"}
VOTE_COL = {"A": "angry", "D": "disgust", "F": "fearful", "H": "happy", "N": "neutral", "S": "sad"}


def parse_name(name: str) -> dict:
    actor, sentence, emo, level = name.split("_")
    return {"name": name, "actor": actor, "sentence": sentence, "emotion": EMO[emo], "level": level}


def fetch(data_dir: Path, actors: list[str] | None, workers: int) -> tuple[Path, list[dict]]:
    root = data_dir / "cremad"
    for f in ("SentenceFilenames.csv", "processedResults/tabulatedVotes.csv", "VideoDemographics.csv"):
        download(RAW + f, root / Path(f).name)
    with open(root / "SentenceFilenames.csv") as fh:
        names = [r["Filename"] for r in csv.DictReader(fh)]
    clips = [parse_name(n) for n in names]
    if actors:
        keep = set(actors)
        clips = [c for c in clips if c["actor"] in keep]
    pairs = [(f"{LFS}VideoFlash/{c['name']}.flv", root / "VideoFlash" / f"{c['name']}.flv") for c in clips]
    fails = download_many(pairs, workers=workers)
    if fails:
        print(f"  {len(fails)} downloads failed, e.g. {fails[0]}")
    clips = [c for c, (_, p) in zip(clips, pairs, strict=True) if p.exists()]
    return root, clips


def human_accuracy(root: Path, names: set[str]) -> dict:
    """Accuracy of CREMA-D's crowd raters (majority vote per clip) on the same clips."""
    out = {}
    with open(root / "tabulatedVotes.csv") as fh:
        rows = list(csv.DictReader(fh))
    for code, mode in VOTE_MODES.items():
        y, p = [], []
        for r in rows:
            if not r[""].startswith(code) or r["fileName"] not in names:
                continue
            votes = {VOTE_COL[k]: int(r[k]) for k in VOTE_COL}
            y.append(parse_name(r["fileName"])["emotion"])
            p.append(max(votes, key=votes.get))
        if y:
            out[mode] = metrics.multiclass_report(y, p, LABELS)
    return out


def evaluate_emotion(clips: list[dict], seg_results: dict, labels: list[str] = LABELS) -> dict:
    """Score the reference readers on clip-level blendshape summaries."""
    rows = [c for c in clips if c["name"] in seg_results and seg_results[c["name"]]["blendshape_mean"]]
    keys = sorted({k for c in rows for k in seg_results[c["name"]]["blendshape_mean"]})
    # Each actor's neutral reference, leaving the clip being scored out of its own reference
    # (otherwise a neutral clip is compared with itself and looks easier than it is).
    n_sum: dict[str, dict] = defaultdict(lambda: defaultdict(float))
    n_cnt: Counter = Counter()
    for c in rows:
        if c["emotion"] == "neutral":
            n_cnt[c["actor"]] += 1
            for k in keys:
                n_sum[c["actor"]][k] += seg_results[c["name"]]["blendshape_mean"].get(k, 0.0)

    def neutral_ref(c) -> dict | None:
        cnt, tot = n_cnt[c["actor"]], n_sum.get(c["actor"])
        own = seg_results[c["name"]]["blendshape_mean"] if c["emotion"] == "neutral" else None
        if own is not None:
            cnt -= 1
        if not cnt or tot is None:
            return None
        return {k: (tot[k] - (own.get(k, 0.0) if own else 0.0)) / cnt for k in keys}

    refs = {c["name"]: neutral_ref(c) for c in rows}

    y = [c["emotion"] for c in rows]
    groups = [c["actor"] for c in rows]
    res = {}
    raw_pred = [rule_reader(seg_results[c["name"]]["blendshape_p90"], labels) for c in rows]
    res["rule_reader_raw"] = metrics.multiclass_report(y, raw_pred, labels)

    def rel(c):
        nm = refs[c["name"]] or {}
        return {k: seg_results[c["name"]]["blendshape_p90"].get(k, 0.0) - nm.get(k, 0.0) for k in keys}

    rel_pred = [rule_reader(rel(c), labels, neutral_threshold=0.06) for c in rows]
    res["rule_reader_vs_own_neutral"] = metrics.multiclass_report(y, rel_pred, labels)

    try:
        X = np.stack([feature_vector(seg_results[c["name"]]["blendshape_mean"],
                                     seg_results[c["name"]]["blendshape_p90"], keys) for c in rows])
        pred = grouped_cv_predict(X, y, groups)
        res["learned_reader_heldout_actors"] = metrics.multiclass_report(y, pred, labels)
        Xr = np.stack([feature_vector(seg_results[c["name"]]["blendshape_mean"],
                                      seg_results[c["name"]]["blendshape_p90"], keys,
                                      refs[c["name"]]) for c in rows])
        pred_r = grouped_cv_predict(Xr, y, groups)
        res["learned_reader_vs_own_neutral"] = metrics.multiclass_report(y, pred_r, labels)
        ci = metrics.bootstrap_ci(lambda a, b: float(np.mean(a == b)), np.asarray(y),
                                  np.asarray(pred_r), groups=groups, n_boot=500)
        res["learned_reader_vs_own_neutral"]["accuracy_ci95_by_actor"] = ci
    except ImportError:
        res["learned_reader_heldout_actors"] = {"skipped": "scikit-learn not installed"}
    return res


def score_engine_emotion(clips: list[dict], feat_dir: Path, labels: list[str] = LABELS,
                         spec: str | None = None) -> dict | None:
    """Score the checked-out engine's own emotion reader, if it has one."""
    fn = engine_reader(spec)
    if fn is None:
        return None
    from backtest.extract import load_features

    y, p = [], []
    for c in clips:
        f = feat_dir / f"{c['name']}.json.gz"
        if not f.exists():
            continue
        y.append(c["emotion"])
        p.append(str(fn(load_features(f)["frames"], list(labels))))
    rep = metrics.multiclass_report(y, p, labels)
    rep["reader"] = getattr(fn, "__module__", "?") + "." + getattr(fn, "__name__", "?")
    return rep


# CREMA-D label -> the face model's AffectNet label.
TO_FACE = {"neutral": "neutral", "happy": "happiness", "sad": "sadness", "angry": "anger",
           "fearful": "fear", "disgust": "disgust"}
FROM_FACE = {v: k for k, v in TO_FACE.items()}


def score_face_model(clips: list[dict], affect_dir: Path, labels: list[str] = LABELS) -> dict | None:
    """Score the upgraded engine's face-emotion model (HSEmotion, 8 AffectNet classes).

    * ``clip_6class``: argmax of the clip's mean probabilities over the six CREMA-D emotions.
    * ``clip_8class``: argmax over all eight; "contempt" or "surprise" counts as wrong.
    * ``readings_8class``: every ~5 Hz reading on its own, i.e. what the live card shows.
    """
    from backtest.affect import clip_probs, load_readings

    y, p6, p8, g = [], [], [], []
    ry, rp = [], []
    for c in clips:
        f = affect_dir / f"{c['name']}.json.gz"
        if not f.exists():
            continue
        readings = load_readings(f)
        probs = clip_probs(readings)
        if probs is None:
            continue
        y.append(c["emotion"])
        g.append(c["actor"])
        p6.append(FROM_FACE[max(TO_FACE.values(), key=lambda k: probs[k])])
        top = max(probs, key=probs.get)
        p8.append(FROM_FACE.get(top, top))
        for r in readings:
            t = max(r["probs"], key=r["probs"].get)
            ry.append(c["emotion"])
            rp.append(FROM_FACE.get(t, t))
    if not y:
        return None
    out = {"model": "hsemotion-enet_b0_8_va_mtl (face only)"}
    out["clip_6class"] = metrics.multiclass_report(y, p6, labels)
    out["clip_6class"]["accuracy_ci95_by_actor"] = metrics.bootstrap_ci(
        lambda a, b: float(np.mean(a == b)), np.asarray(y), np.asarray(p6), groups=g, n_boot=500)
    out["clip_8class"] = metrics.multiclass_report(y, p8, labels)
    out["clip_8class"]["predicted_other"] = dict(Counter(x for x in p8 if x not in labels))
    out["readings_8class"] = metrics.multiclass_report(ry, rp, labels)
    out["readings_8class"]["predicted_other"] = dict(Counter(x for x in rp if x not in labels))
    out["clips_without_reading"] = len(clips) - len(y)
    return out


def _replay_actor(args):
    actor, clip_rows, feat_dir, order, seed, variant, affect_dir, cf = args
    from backtest import ablations
    from backtest.extract import load_features
    from backtest.replay import Segment, run_session

    rows = list(clip_rows)
    rng = random.Random(f"{seed}-{actor}")
    if order == "neutral_first":
        neu = [r for r in rows if r["emotion"] == "neutral"]
        rest = [r for r in rows if r["emotion"] != "neutral"]
        rng.shuffle(neu)
        rng.shuffle(rest)
        rows = neu + rest
    else:
        rng.shuffle(rows)
    segs = []
    for r in rows:
        f = feat_dir / f"{r['name']}.json.gz"
        if not f.exists():
            continue
        frames = load_features(f)["frames"]
        if affect_dir is not None:
            from backtest.affect import attach_affect, load_readings

            af = Path(affect_dir) / f"{r['name']}.json.gz"
            attach_affect(frames, load_readings(af) if af.exists() else [])
        segs.append(Segment(key=r["name"], frames=frames, label=r["emotion"],
                            group=actor, meta={"level": r["level"]}))
    ablations.apply(variant)
    results, info = run_session(segs, counterfactual=cf)
    return actor, [r.to_dict() for r in results], info


def replay_all(clips, feat_dir: Path, order: str, workers: int, seed: int = 0,
               variant: str = "engine", affect_dir: Path | None = None,
               counterfactual: bool = False):
    by_actor = defaultdict(list)
    for c in clips:
        by_actor[c["actor"]].append(c)
    jobs = [(a, rows, feat_dir, order, seed, variant, affect_dir, counterfactual)
            for a, rows in sorted(by_actor.items())]
    import multiprocessing as mpc

    out, infos = {}, {}
    with mpc.get_context("spawn").Pool(workers) as pool:
        for actor, res, info in pool.imap_unordered(_replay_actor, jobs):
            infos[actor] = info
            for r in res:
                out[r["key"]] = r
    return out, infos


def false_flag_summary(seg_results: dict, labels: list[str] = LABELS) -> dict:
    """All clips are truthful: every FLAG is a false positive."""
    scored = [r for r in seg_results.values() if r["n_scored"] > 0]
    by_emo = defaultdict(list)
    for r in scored:
        by_emo[r["label"]].append(r)
    table = {}
    for emo in labels:
        rs = by_emo.get(emo, [])
        if not rs:
            continue
        table[emo] = {
            "clips": len(rs),
            "clips_with_any_flag": float(np.mean([r["any_flag"] for r in rs])),
            "frames_flag": float(np.mean([r["flag_frac"] for r in rs])),
            "frames_watch_or_flag": float(np.mean([r["watch_or_flag_frac"] for r in rs])),
            "mean_risk": float(np.mean([r["mean_risk"] for r in rs])),
        }
    neutral = [r["mean_risk"] for r in by_emo.get("neutral", [])]
    emotional = [r["mean_risk"] for e, rs in by_emo.items() if e != "neutral" for r in rs]
    auc = metrics.roc_auc([0] * len(neutral) + [1] * len(emotional), neutral + emotional)
    fams = Counter()
    for r in scored:
        for k, v in r["family_vote_frac"].items():
            fams[k] += v
    cues = Counter()
    for r in scored:
        for k, v in r["cue_fire_frac"].items():
            cues[k] += v
    n = max(1, len(scored))
    return {
        "clips_scored": len(scored),
        "clips_with_any_flag": float(np.mean([r["any_flag"] for r in scored])) if scored else None,
        "by_emotion": table,
        "auc_risk_emotional_vs_neutral": auc,
        "family_vote_rate": {k: v / n for k, v in fams.most_common()},
        "top_firing_cues": {k: v / n for k, v in cues.most_common(10)},
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--out", type=Path, default=Path("backtest_results/cremad"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--actors", type=int, default=0, help="use only the first N actors (0 = all)")
    ap.add_argument("--skip-engine", action="store_true")
    ap.add_argument("--variants", default="engine",
                    help="comma list of backtest.ablations variants to also run (experiments)")
    ap.add_argument("--face-emotion", choices=("auto", "on", "off"), default="auto",
                    help="run the upgraded engine's face-emotion model and feed it to the engine "
                         "(auto = only if this engine has blitz_overlay.affect)")
    ap.add_argument("--orders", default="neutral_first,shuffled")
    ap.add_argument("--rank", action="store_true",
                    help="rank cues, families and rule changes by their effect on false flags "
                         "(shuffled order; writes rankings.json)")
    ap.add_argument("--engine-emotion", default=None,
                    help="module:function of the engine's clip emotion reader, if not auto-found")
    args = ap.parse_args(argv)

    t0 = time.time()
    data_dir = args.data_dir.expanduser()
    all_actors = None
    if args.actors:
        all_actors = [str(1001 + i) for i in range(args.actors)]
    print("1/4 downloading CREMA-D clips and labels")
    root, clips = fetch(data_dir, all_actors, args.workers)
    print(f"    {len(clips)} clips from {len({c['actor'] for c in clips})} actors")

    print("2/4 extracting features (MediaPipe FaceLandmarker + audio scalars)")
    from backtest.extract import ensure_model, extract_many

    feat_dir = root / "features"
    model = ensure_model(data_dir / "models")
    jobs = [(root / "VideoFlash" / f"{c['name']}.flv", feat_dir / f"{c['name']}.json.gz") for c in clips]
    fails = extract_many(jobs, model, workers=args.workers)
    if fails:
        print(f"    {len(fails)} clips failed to extract, e.g. {fails[0]}")

    affect_dir = None
    use_face = args.face_emotion == "on"
    if args.face_emotion == "auto":
        import importlib.util

        use_face = importlib.util.find_spec("blitz_overlay.affect") is not None
    if use_face:
        print("2b/4 face-emotion model at the browser's ~5 Hz (HSEmotion via OpenCV DNN)")
        from backtest.affect import ensure_emotion_model, extract_affect_many

        affect_dir = root / "affect"
        emo_model = ensure_emotion_model(data_dir / "models")
        ajobs = [(root / "VideoFlash" / f"{c['name']}.flv", affect_dir / f"{c['name']}.json.gz")
                 for c in clips]
        afails = extract_affect_many(ajobs, model, emo_model, workers=args.workers)
        if afails:
            print(f"    {len(afails)} clips failed, e.g. {afails[0]}")

    print("3/4 replaying through the engine")
    from blitz_overlay.pipeline import OverlaySession  # noqa: F401  (fail early if not importable)

    report = {"dataset": "CREMA-D", "engine_commit": git_rev(Path(__file__).resolve().parents[1]),
              "clips": len(clips), "actors": len({c["actor"] for c in clips}),
              "extraction_failures": len(fails), "face_emotion_fed": affect_dir is not None}
    seg_any = None
    if not args.skip_engine:
        for order in [o for o in args.orders.split(",") if o]:
            rank_it = args.rank and order == "shuffled"
            seg, infos = replay_all(clips, feat_dir, order, args.workers, affect_dir=affect_dir,
                                    counterfactual=rank_it)
            report[f"false_flags_{order}"] = false_flag_summary(seg)
            if rank_it:
                from backtest.counterfactual import rank

                write_json(args.out / "rankings.json", rank(list(seg.values())))
            variants = [v for v in args.variants.split(",") if v and v != "engine"]
            for variant in (variants if order == "neutral_first" else []):
                vseg, _ = replay_all(clips, feat_dir, order, args.workers, variant=variant,
                                     affect_dir=affect_dir)
                report.setdefault("experiments", {})[f"{variant}/{order}"] = false_flag_summary(vseg)
            report[f"session_info_{order}"] = {
                "median_calibration_s": float(np.median([i["calibrated_at_ms"] / 1000 for i in infos.values()
                                                         if i["calibrated_at_ms"] is not None] or [0]))}
            seg_any = seg_any or seg
            write_json(args.out / f"segments_{order}.json", seg)

    print("4/4 scoring emotion readers")
    if seg_any is None:  # still need blendshape summaries
        from backtest.extract import load_features
        from backtest.replay import Segment, _summarise

        seg_any = {}
        for c in clips:
            f = feat_dir / f"{c['name']}.json.gz"
            if f.exists():
                fr = load_features(f)["frames"]
                seg_any[c["name"]] = _summarise(Segment(c["name"], fr, c["emotion"], c["actor"]),
                                                [], fr).to_dict()
    report["emotion"] = evaluate_emotion(clips, seg_any)
    eng = score_engine_emotion(clips, feat_dir, spec=args.engine_emotion)
    face = score_face_model(clips, affect_dir) if affect_dir is not None else None
    if face:
        report["emotion"]["engine_face_model"] = face
    report["emotion"]["engine_reader"] = eng or (
        {"see": "engine_face_model"} if face else {"skipped": "this engine version has no emotion reader"})
    report["human_raters"] = human_accuracy(root, {c["name"] for c in clips})
    report["runtime_s"] = round(time.time() - t0, 1)
    write_json(args.out / "summary.json", report)

    emo = report["emotion"]
    print("\nEmotion (6 classes, chance 16.7%):")
    if face:
        for k in ("clip_6class", "clip_8class", "readings_8class"):
            print(f"  engine face model {k:16s} acc {pct(face[k]['accuracy'])}")
    for k, v in emo.items():
        if "accuracy" in v:
            print(f"  {k:34s} acc {pct(v['accuracy'])}  macro-F1 {v['macro_f1']:.3f}")
    for k, v in report["human_raters"].items():
        print(f"  humans {k:27s} acc {pct(v['accuracy'])}")
    for order in ("neutral_first", "shuffled"):
        ff = report.get(f"false_flags_{order}")
        if ff:
            print(f"\nFalse flags ({order}): {pct(ff['clips_with_any_flag'])} of truthful clips had a FLAG")
            for e, row in ff["by_emotion"].items():
                print(f"  {e:9s} any-flag {pct(row['clips_with_any_flag'])}  mean risk {row['mean_risk']:.3f}")
    print(f"\nWrote {args.out}/summary.json in {report['runtime_s']} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
