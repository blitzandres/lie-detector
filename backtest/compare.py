"""Compare two engine versions on the same clips: one command, before and after.

    python -m backtest.compare --base origin/main --head .            # whole CREMA-D (~1 h)
    python -m backtest.compare --base origin/main --head . --actors 12  # quick check (~10 min)

``--base`` and ``--head`` are git refs (checked out into temporary worktrees) or a path to a
checkout; ``.`` is this working tree, uncommitted changes included. Both engines are run by
*this* checkout's harness, on the same clips in the same order, so any difference comes from
the engine.

What it runs for each side:
  * CREMA-D (everyone is acting, nobody is lying): share of clips with a false lie flag,
    by emotion, and the remove-one-cue / rule-change ranking from ``backtest.counterfactual``;
  * Diplomacy (real lies in text): the linguistic family's hit rate on lies, false-alarm rate
    on truths and posterior AUC (``backtest.diplomacy``).

What it prints: each number for both sides with a 95% interval that resamples whole people,
and the paired difference (same clips, same people) with its own interval. A difference
whose interval excludes 0 is a real change on this data; one that straddles 0 is not shown
to be a change. Results go to ``--out`` as compare.json and compare.md.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from backtest import metrics
from backtest.common import DEFAULT_DATA_DIR, git_rev, write_json

HARNESS = Path(__file__).resolve().parent
REPO = HARNESS.parent


# ---------------------------------------------------------------- child: run one engine
def run_one(engine_root: Path, data_dir: Path, actors: int, workers: int) -> dict:
    """Score one engine (already first on sys.path). Returns a JSON-able dict."""
    import importlib.util

    from backtest import counterfactual, cremad, diplomacy
    from backtest.extract import ensure_model, extract_many

    t0 = time.time()
    actor_ids = [str(1001 + i) for i in range(actors)] if actors else None
    root, clips = cremad.fetch(data_dir, actor_ids, workers)
    feat_dir = root / "features"
    model = ensure_model(data_dir / "models")
    extract_many([(root / "VideoFlash" / f"{c['name']}.flv", feat_dir / f"{c['name']}.json.gz")
                  for c in clips], model, workers=workers)
    affect_dir = None
    if importlib.util.find_spec("blitz_overlay.affect") is not None:
        from backtest.affect import ensure_emotion_model, extract_affect_many

        affect_dir = root / "affect"
        extract_affect_many([(root / "VideoFlash" / f"{c['name']}.flv",
                              affect_dir / f"{c['name']}.json.gz") for c in clips],
                            model, ensure_emotion_model(data_dir / "models"), workers=workers)
    seg, _ = cremad.replay_all(clips, feat_dir, "shuffled", workers, affect_dir=affect_dir,
                               counterfactual=True)
    out = {
        "engine_root": str(engine_root), "engine_commit": git_rev(engine_root),
        "face_emotion_fed": affect_dir is not None,
        "cremad": {
            "clips": {k: {"any_flag": v["any_flag"], "label": v["label"], "group": v["group"],
                          "mean_risk": v["mean_risk"]}
                      for k, v in seg.items() if v["n_scored"] > 0},
            "summary": cremad.false_flag_summary(seg),
            "rankings": counterfactual.rank(list(seg.values())),
        },
    }
    try:
        rows = diplomacy.load_messages(diplomacy.fetch(data_dir))
        out["diplomacy"] = diplomacy.evaluate(rows, n_boot=500)
    except Exception as exc:  # text set unreachable: the video comparison still stands
        out["diplomacy"] = {"skipped": str(exc)}
    out["runtime_s"] = round(time.time() - t0, 1)
    return out


# ---------------------------------------------------------------- parent: diff two runs
def _rate(flags, groups) -> dict:
    flags = np.asarray(flags, dtype=float)
    lo, hi = metrics.bootstrap_ci(np.mean, flags, groups=groups)
    return {"rate": float(flags.mean()), "ci95": [lo, hi]}


def _paired(a, b, groups) -> dict:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    lo, hi = metrics.bootstrap_ci(lambda x, y: float(np.mean(y) - np.mean(x)), a, b, groups=groups)
    return {"change": float(b.mean() - a.mean()), "ci95": [lo, hi],
            "clear": bool(lo > 0 or hi < 0)}


def diff(base: dict, head: dict) -> dict:
    """Paired comparison on the clips both runs scored."""
    bc, hc = base["cremad"]["clips"], head["cremad"]["clips"]
    keys = sorted(set(bc) & set(hc))
    groups = np.array([bc[k]["group"] for k in keys])
    labels = np.array([bc[k]["label"] for k in keys])
    a = np.array([bc[k]["any_flag"] for k in keys])
    b = np.array([hc[k]["any_flag"] for k in keys])
    out: dict = {"clips_compared": len(keys), "people": int(len(np.unique(groups))),
                 "false_flags": {"base": _rate(a, groups), "head": _rate(b, groups),
                                 "paired": _paired(a, b, groups)},
                 "false_flags_by_emotion": {}}
    for emo in sorted(set(labels)):
        m = labels == emo
        out["false_flags_by_emotion"][emo] = {
            "base": float(a[m].mean()), "head": float(b[m].mean()),
            "paired": _paired(a[m], b[m], groups[m])}
    for side, run in (("base", base), ("head", head)):
        r = run["cremad"]["rankings"]
        out[f"top_false_flag_cues_{side}"] = {
            k: v["false_flag_change"] for k, v in list(r.get("cue", {}).items())[:5]}
    db, dh = base.get("diplomacy", {}), head.get("diplomacy", {})
    if "engine" in db and "engine" in dh:
        out["diplomacy"] = {k: {"base": db["engine"][k], "head": dh["engine"][k]}
                            for k in ("family_vote_on_lies", "family_vote_on_truths", "posterior_auc")}
    out["base_commit"], out["head_commit"] = base["engine_commit"], head["engine_commit"]
    return out


def _fmt(r: dict) -> str:
    lo, hi = r["ci95"]
    if lo is None:
        return f"{100 * r['rate']:.1f}%"
    return f"{100 * r['rate']:.1f}% ({100 * lo:.1f} to {100 * hi:.1f})"


def render(d: dict) -> str:
    p = d["false_flags"]["paired"]
    verdict = ("fewer false flags" if p["change"] < 0 else "more false flags") if p["clear"] \
        else "no clear change in false flags"
    lines = [
        f"# Engine comparison: {d['base_commit']} (base) vs {d['head_commit']} (head)",
        "",
        f"Head has **{verdict}**: {100 * p['change']:+.1f} points "
        f"(95% interval {100 * p['ci95'][0]:+.1f} to {100 * p['ci95'][1]:+.1f}), "
        f"on {d['clips_compared']} truthful acted clips from {d['people']} people.",
        "",
        "| Measure | Base | Head | Change (95% interval) |",
        "|---|---|---|---|",
        f"| Clips with a false lie flag | {_fmt(d['false_flags']['base'])} | "
        f"{_fmt(d['false_flags']['head'])} | {100 * p['change']:+.1f} "
        f"({100 * p['ci95'][0]:+.1f} to {100 * p['ci95'][1]:+.1f}) |",
    ]
    for emo, r in d["false_flags_by_emotion"].items():
        q = r["paired"]
        lines.append(f"| ... {emo} | {100 * r['base']:.1f}% | {100 * r['head']:.1f}% | "
                     f"{100 * q['change']:+.1f} ({100 * q['ci95'][0]:+.1f} to {100 * q['ci95'][1]:+.1f}) |")
    if "diplomacy" in d:
        for k, name in (("family_vote_on_lies", "Word cues flag a real lie (Diplomacy)"),
                        ("family_vote_on_truths", "Word cues flag a true message (Diplomacy)")):
            lines.append(f"| {name} | {_fmt(d['diplomacy'][k]['base'])} | "
                         f"{_fmt(d['diplomacy'][k]['head'])} | |")
        ab, ah = d["diplomacy"]["posterior_auc"]["base"], d["diplomacy"]["posterior_auc"]["head"]
        lines.append(f"| Word-cue lie AUC (0.5 = chance) | {ab['auc']:.3f} | {ah['auc']:.3f} | |")
    lines += ["", "Cues whose removal would cut the most false flags:", ""]
    for side in ("base", "head"):
        top = ", ".join(f"{k} ({100 * v:+.1f})" for k, v in d[f"top_false_flag_cues_{side}"].items())
        lines.append(f"- {side}: {top}")
    return "\n".join(lines) + "\n"


def _checkout(ref: str, tmp: Path) -> tuple[Path, bool]:
    """Return (path, is_temporary_worktree) for a ref or a path."""
    if ref == ".":
        return REPO, False
    p = Path(ref).expanduser()
    if p.exists() and (p / "blitz_overlay").is_dir():
        return p.resolve(), False
    dest = tmp / ref.replace("/", "_")
    subprocess.run(["git", "-C", str(REPO), "worktree", "add", "--detach", str(dest), ref],
                   check=True, capture_output=True, text=True)
    return dest, True


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--base", default="origin/main", help="git ref or path (default origin/main)")
    ap.add_argument("--head", default=".", help="git ref or path (default: this working tree)")
    ap.add_argument("--actors", type=int, default=0, help="first N CREMA-D actors (0 = all 91)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--out", type=Path, default=Path("backtest_results/compare"))
    ap.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--engine-root", type=Path, help=argparse.SUPPRESS)
    ap.add_argument("--json", type=Path, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    data_dir = args.data_dir.expanduser()

    if args.child:
        write_json(args.json, run_one(args.engine_root, data_dir, args.actors, args.workers))
        return 0

    args.out.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="blitz-compare-"))
    harness = tmp / "harness"
    shutil.copytree(HARNESS, harness / "backtest",
                    ignore=shutil.ignore_patterns("__pycache__"))
    made: list[Path] = []
    runs = {}
    try:
        for side, ref in (("base", args.base), ("head", args.head)):
            root, temporary = _checkout(ref, tmp)
            if temporary:
                made.append(root)
            print(f"{side}: {ref} -> {git_rev(root)}  (replaying, this takes a while)", flush=True)
            out_json = args.out / f"{side}.json"
            env = dict(os.environ, PYTHONPATH=str(root))
            # cwd first on sys.path: this harness; then the engine under test.
            subprocess.run([sys.executable, "-m", "backtest.compare", "--child",
                            "--engine-root", str(root), "--json", str(out_json),
                            "--actors", str(args.actors), "--workers", str(args.workers),
                            "--data-dir", str(data_dir)], cwd=harness, env=env, check=True)
            runs[side] = json.loads(out_json.read_text())
    finally:
        for wt in made:
            subprocess.run(["git", "-C", str(REPO), "worktree", "remove", "--force", str(wt)],
                           capture_output=True)
        shutil.rmtree(tmp, ignore_errors=True)

    d = diff(runs["base"], runs["head"])
    d["refs"] = {"base": args.base, "head": args.head, "actors": args.actors or 91}
    write_json(args.out / "compare.json", d)
    md = render(d)
    (args.out / "compare.md").write_text(md)
    print("\n" + md)
    print(f"Wrote {args.out}/compare.json and compare.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
