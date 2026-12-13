"""Re-rank cues by how often they fire on truthful speech (engine v2 specificity table).

Input is the per-clip output of a backtest run on truthful clips (CREMA-D actors reading
neutral sentences with acted emotions; nobody is lying), as a JSON object
``{clip_key: {"group": actor, "n_scored": int, "any_flag": bool, "cue_fire_frac": {cue: share}}}``.
Run it on the engine with specificity turned off, so the table measures raw behaviour.

For each cue, ``r`` is the mean share of scored frames in which it fired. A cue that behaved as
the fusion model assumes (a sustained 2-SD deviation from the person's own baseline) would fire
in about ``REFERENCE_RATE`` of frames on truthful speech. A cue firing more often than that is
overstating its evidence, so it is scaled by ``sqrt(REFERENCE_RATE / r)``, clipped to
[FLOOR, 1]. The square root keeps the correction conservative; the floor keeps every cue
alive. Nothing is ever raised above its literature weight.

    python scripts/rank_cues.py CLIPS.json --actors 1001-1015 > table.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict

REFERENCE_RATE = 0.02   # ~ one-sided Gaussian tail at z >= 2 (2.3%), rounded down
FLOOR = 0.60
MIN_CLIPS = 100


def specificity_table(clips: dict, actors: tuple[int, int] | None = None) -> tuple[dict, dict]:
    fire: dict[str, float] = defaultdict(float)
    n = 0
    for r in clips.values():
        if not r.get("n_scored"):
            continue
        if actors and not (actors[0] <= int(r["group"]) <= actors[1]):
            continue
        n += 1
        for cue, share in (r.get("cue_fire_frac") or {}).items():
            fire[cue] += float(share)
    if n < MIN_CLIPS:
        raise SystemExit(f"need at least {MIN_CLIPS} scored clips, got {n}")
    rates = {cue: total / n for cue, total in fire.items()}
    table = {}
    for cue, r in sorted(rates.items()):
        if r > REFERENCE_RATE:
            table[cue] = round(max(FLOOR, min(1.0, math.sqrt(REFERENCE_RATE / r))), 2)
    return table, {"clips": n, "rates": {c: round(v, 4) for c, v in sorted(rates.items(), key=lambda t: -t[1])}}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("clips")
    ap.add_argument("--actors", help="inclusive actor id range used to fit, e.g. 1001-1015")
    ap.add_argument("--report", action="store_true", help="print fire rates to stderr")
    a = ap.parse_args(argv)
    actors = tuple(int(x) for x in a.actors.split("-")) if a.actors else None
    with open(a.clips) as f:
        clips = json.load(f)
    table, info = specificity_table(clips, actors)
    if a.report:
        print(json.dumps(info, indent=1), file=sys.stderr)
    print(json.dumps(table, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
