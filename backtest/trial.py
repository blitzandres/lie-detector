"""Real-life Trial deception backtest (Pérez-Rosas et al., ICMI 2015).

121 courtroom clips (61 deceptive, 60 truthful) with manual transcripts, released by the
University of Michigan LIT lab for research as a direct download. Labels come from trial
outcomes (verdicts, exonerations), so they are noisy by construction.

Protocols scored:

- ``default``: engine defaults (90 s rolling baseline). Clips average under 30 s, so this
  measures how often the engine can give a verdict at all on single short clips.
- ``short_baseline``: same engine, baseline shortened to --baseline-seconds (default 8 s) and
  taken from the start of the same clip. A deliberate deviation from the product, reported as such.
- ``learned``: what the engine's *signals* can support. A logistic regression on per-clip cue
  rates + blendshape + audio summaries, cross-validated. The release has no speaker ids, so
  folds can share a speaker; published work shows this inflates accuracy. Treat it as a ceiling.

Usage::

    python -m backtest.trial --data-dir ~/.cache/blitz-backtest --out backtest_results/trial
"""
from __future__ import annotations

import argparse
import time
import zipfile
from pathlib import Path

import numpy as np

from backtest import metrics
from backtest.common import DEFAULT_DATA_DIR, download, git_rev, pct, write_json

URL = "https://web.eecs.umich.edu/~mihalcea/downloads/RealLifeDeceptionDetection.2016.zip"


def fetch(data_dir: Path) -> tuple[Path, list[dict]]:
    root = data_dir / "trial"
    z = download(URL, root / "RealLifeDeceptionDetection.2016.zip")
    marker = root / "extracted"
    if not marker.exists():
        with zipfile.ZipFile(z) as zf:
            for m in zf.infolist():  # refuse paths that escape the folder
                if m.filename.startswith("/") or ".." in Path(m.filename).parts:
                    raise RuntimeError(f"unsafe path in zip: {m.filename}")
            zf.extractall(root / "raw")
        marker.touch()
    return root, manifest(root / "raw")


def manifest(raw: Path) -> list[dict]:
    texts = {p.stem: p for p in raw.rglob("*.txt")}
    clips = []
    for v in sorted(raw.rglob("*.mp4")):
        stem = v.stem.lower()
        if "lie" in stem:
            label = "lie"
        elif "truth" in stem:
            label = "truth"
        else:
            continue
        t = texts.get(v.stem)
        clips.append({"name": v.stem, "video": v, "label": label,
                      "transcript": t.read_text(errors="ignore").strip() if t else None})
    return clips


def replay(clips, feat_dir: Path, baseline_seconds: int, use_transcripts: bool) -> dict:
    from backtest import ablations
    from backtest.extract import load_features
    from backtest.replay import Segment, run_session

    ablations.apply("engine")  # result-identical fast baseline
    out = {}
    for c in clips:
        f = feat_dir / f"{c['name']}.json.gz"
        if not f.exists():
            continue
        seg = Segment(c["name"], load_features(f)["frames"], c["label"], c["name"],
                      transcript=c["transcript"])
        res, _ = run_session([seg], baseline_seconds=baseline_seconds, use_transcripts=use_transcripts)
        out[c["name"]] = res[0].to_dict()
    return out


def score_engine(seg: dict) -> dict:
    rows = list(seg.values())
    verdict = [r for r in rows if r["n_scored"] > 0]
    y = [1 if r["label"] == "lie" else 0 for r in verdict]
    res = {"clips": len(rows), "clips_with_a_verdict": len(verdict)}
    if verdict:
        res["any_flag_as_lie"] = metrics.binary_report(y, [int(r["any_flag"]) for r in verdict])
        res["auc_mean_risk"] = metrics.roc_auc(y, [r["mean_risk"] for r in verdict])
        res["auc_flag_fraction"] = metrics.roc_auc(y, [r["flag_frac"] for r in verdict])
        res["auc_mean_risk_ci95"] = metrics.bootstrap_ci(
            metrics.roc_auc, np.asarray(y), np.asarray([r["mean_risk"] for r in verdict]), n_boot=1000)
    return res


def clip_features(r: dict, keys_cue: list[str], keys_bs: list[str]) -> list[float]:
    return ([r["cue_fire_frac"].get(k, 0.0) for k in keys_cue]
            + [r["blendshape_mean"].get(k, 0.0) for k in keys_bs]
            + [r["blendshape_p90"].get(k, 0.0) for k in keys_bs]
            + [r["mean_risk"], r["flag_frac"], r["face_rate"]])


def score_learned(seg: dict, seed: int = 0) -> dict:
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import StratifiedKFold, cross_val_predict
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
    except ImportError:
        return {"skipped": "scikit-learn not installed"}
    rows = [r for r in seg.values() if r["blendshape_mean"]]
    keys_cue = sorted({k for r in rows for k in r["cue_fire_frac"]})
    keys_bs = sorted({k for r in rows for k in r["blendshape_mean"]})
    X = np.asarray([clip_features(r, keys_cue, keys_bs) for r in rows])
    y = np.asarray([1 if r["label"] == "lie" else 0 for r in rows])
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.1))
    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=seed)
    proba = cross_val_predict(clf, X, y, cv=cv, method="predict_proba")[:, 1]
    rep = metrics.binary_report(y, (proba >= 0.5).astype(int))
    rep["auc"] = metrics.roc_auc(y, proba)
    rep["auc_ci95"] = metrics.bootstrap_ci(metrics.roc_auc, y, proba, n_boot=1000)
    rep["warning"] = "folds may share a speaker (no speaker ids in the release): optimistic"
    return rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--out", type=Path, default=Path("backtest_results/trial"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--baseline-seconds", type=int, default=8)
    args = ap.parse_args(argv)
    t0 = time.time()
    data_dir = args.data_dir.expanduser()

    print("1/3 downloading the Real-life Trial dataset")
    root, clips = fetch(data_dir)
    print(f"    {len(clips)} clips ({sum(c['label'] == 'lie' for c in clips)} deceptive)")

    print("2/3 extracting features")
    from backtest.extract import ensure_model, extract_many

    feat_dir = root / "features"
    fails = extract_many([(c["video"], feat_dir / f"{c['name']}.json.gz") for c in clips],
                         ensure_model(data_dir / "models"), workers=args.workers, progress_every=20)

    print("3/3 replaying through the engine")
    report = {"dataset": "Real-life Trial (2016)", "engine_commit": git_rev(Path(__file__).resolve().parents[1]),
              "clips": len(clips), "extraction_failures": len(fails)}
    seg_default = replay(clips, feat_dir, 90, True)
    report["default"] = score_engine(seg_default)
    seg_short = replay(clips, feat_dir, args.baseline_seconds, True)
    report["short_baseline"] = {"baseline_seconds": args.baseline_seconds, **score_engine(seg_short)}
    seg_short_nt = replay(clips, feat_dir, args.baseline_seconds, False)
    report["short_baseline_no_transcript"] = score_engine(seg_short_nt)
    report["learned"] = score_learned(seg_short)
    report["runtime_s"] = round(time.time() - t0, 1)
    write_json(args.out / "summary.json", report)
    write_json(args.out / "segments_short_baseline.json", seg_short)

    d = report["default"]
    print(f"\nDefault settings: verdict on {d['clips_with_a_verdict']}/{d['clips']} clips")
    s = report["short_baseline"]
    if "any_flag_as_lie" in s:
        b = s["any_flag_as_lie"]
        print(f"Short baseline: accuracy {pct(b['accuracy'])}, false-positive rate {pct(b['false_positive_rate'])}, "
              f"AUC {s['auc_mean_risk']:.3f}")
    if "auc" in report["learned"]:
        print(f"Learned on engine signals: accuracy {pct(report['learned']['accuracy'])}, "
              f"AUC {report['learned']['auc']:.3f} (optimistic)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
