"""RAVDESS backtest: emotion reading incl. *surprised*, plus false flags on truthful speech.

RAVDESS (Livingstone & Russo 2018, CC BY-NC-SA 4.0, Zenodo record 1188976): 24 actors, two
fixed sentences, eight emotions (neutral, calm, happy, sad, angry, fearful, disgust,
surprised). Video-speech archives are ~550 MB per actor, so --actors picks how many to fetch.

Only the full audio-visual files (modality 01, vocal channel 01 = speech) are used.

Usage::

    python -m backtest.ravdess --actors 6 --data-dir ~/.cache/blitz-backtest --out backtest_results/ravdess
"""
from __future__ import annotations

import argparse
import time
import zipfile
from pathlib import Path

from backtest.common import DEFAULT_DATA_DIR, download, git_rev, pct, write_json
from backtest.cremad import evaluate_emotion, false_flag_summary, replay_all, score_engine_emotion

ZENODO = "https://zenodo.org/records/1188976/files/Video_Speech_Actor_{:02d}.zip?download=1"
EMO = {"01": "neutral", "02": "calm", "03": "happy", "04": "sad", "05": "angry", "06": "fearful",
       "07": "disgust", "08": "surprised"}
LABELS = ["neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised"]


def parse_name(stem: str) -> dict | None:
    parts = stem.split("-")
    if len(parts) != 7 or parts[0] != "01" or parts[1] != "01":
        return None
    return {"name": stem, "actor": parts[6], "emotion": EMO[parts[2]],
            "level": "HI" if parts[3] == "02" else "LO", "sentence": parts[4]}


def fetch(data_dir: Path, n_actors: int) -> tuple[Path, list[dict]]:
    root = data_dir / "ravdess"
    clips = []
    for a in range(1, n_actors + 1):
        z = download(ZENODO.format(a), root / f"Video_Speech_Actor_{a:02d}.zip")
        out = root / "raw" / f"Actor_{a:02d}"
        if not out.exists():
            with zipfile.ZipFile(z) as zf:
                for m in zf.infolist():
                    if m.filename.startswith("/") or ".." in Path(m.filename).parts:
                        raise RuntimeError(f"unsafe path in zip: {m.filename}")
                zf.extractall(root / "raw")
        for v in sorted((root / "raw").rglob(f"Actor_{a:02d}/*.mp4")):
            meta = parse_name(v.stem)
            if meta:
                meta["video"] = v
                clips.append(meta)
    return root, clips


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--out", type=Path, default=Path("backtest_results/ravdess"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--actors", type=int, default=6)
    args = ap.parse_args(argv)
    t0 = time.time()
    data_dir = args.data_dir.expanduser()
    root, clips = fetch(data_dir, args.actors)
    print(f"{len(clips)} clips from {args.actors} actors")

    from backtest.extract import ensure_model, extract_many

    feat_dir = root / "features"
    fails = extract_many([(c["video"], feat_dir / f"{c['name']}.json.gz") for c in clips],
                         ensure_model(data_dir / "models"), workers=args.workers)
    report = {"dataset": "RAVDESS", "engine_commit": git_rev(Path(__file__).resolve().parents[1]),
              "clips": len(clips), "actors": args.actors, "extraction_failures": len(fails)}
    seg, _ = replay_all(clips, feat_dir, "neutral_first", args.workers)
    report["false_flags_neutral_first"] = false_flag_summary(seg, LABELS)
    report["emotion"] = evaluate_emotion(clips, seg, LABELS)
    eng = score_engine_emotion(clips, feat_dir, LABELS)
    if eng:
        report["emotion"]["engine_reader"] = eng
    report["runtime_s"] = round(time.time() - t0, 1)
    write_json(args.out / "summary.json", report)
    for k, v in report["emotion"].items():
        if "accuracy" in v:
            print(f"  {k:34s} acc {pct(v['accuracy'])}  (chance {pct(1 / len(LABELS))})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
