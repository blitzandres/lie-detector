"""Auto replay: the answer plays as is; after it, each convergence window rewinds at 6x, replays at 0.4x,
then fast-forwards at 4x back to where the answer ended. Audio follows the edit, and the slow-motion
audio keeps its original pitch (ffmpeg atempo changes speed, not pitch)."""

from __future__ import annotations

import subprocess
from pathlib import Path

REWIND, SLOW, FORWARD = 6.0, 0.4, 4.0
PAD_BEFORE, PAD_AFTER = 1.0, 0.5


def edit_list(duration: float, windows: list[dict], answers: list[dict]) -> list[dict]:
    """Segments of the output in order. Each has src_start, src_end (src_end < src_start when rewinding),
    speed (output seconds = |src span| / speed) and kind: play, rewind, slow, forward."""
    def answer_end(w):
        for a in answers:
            if a["q_end"] <= w["start"] < a["a_end"] + 1e-6:
                return min(duration, a["a_end"])
        return min(duration, w["end"] + PAD_AFTER)

    groups: dict[float, list[dict]] = {}
    for w in sorted(windows, key=lambda x: x["start"]):
        groups.setdefault(answer_end(w), []).append(w)
    segs, cursor = [], 0.0
    for resume, ws in sorted(groups.items()):
        if resume > cursor:
            segs.append({"kind": "play", "src_start": cursor, "src_end": resume, "speed": 1.0})
        for w in ws:
            a = max(0.0, w["start"] - PAD_BEFORE)
            b = min(resume, w["end"] + PAD_AFTER)
            if b <= a:
                continue
            segs.append({"kind": "rewind", "src_start": resume, "src_end": a, "speed": REWIND, "window": w["start"]})
            segs.append({"kind": "slow", "src_start": a, "src_end": b, "speed": SLOW, "window": w["start"]})
            segs.append({"kind": "forward", "src_start": b, "src_end": resume, "speed": FORWARD, "window": w["start"]})
        cursor = max(cursor, resume)
    if cursor < duration:
        segs.append({"kind": "play", "src_start": cursor, "src_end": duration, "speed": 1.0})
    t = 0.0
    for s in segs:
        s["src_start"], s["src_end"] = round(s["src_start"], 3), round(s["src_end"], 3)
        s["out_start"] = round(t, 3)
        t += abs(s["src_end"] - s["src_start"]) / s["speed"]
        s["out_end"] = round(t, 3)
    return [s for s in segs if s["out_end"] > s["out_start"]]


def source_time(segs: list[dict], out_t: float) -> tuple[float, dict]:
    """Which source moment shows at output time out_t."""
    for s in segs:
        if s["out_start"] <= out_t < s["out_end"] or s is segs[-1]:
            frac = (out_t - s["out_start"]) / max(s["out_end"] - s["out_start"], 1e-9)
            frac = min(max(frac, 0.0), 1.0)
            return s["src_start"] + frac * (s["src_end"] - s["src_start"]), s
    return 0.0, segs[0]


def atempo_chain(speed: float) -> str:
    """atempo takes 0.5..100 per stage; chain stages to reach any speed."""
    stages, s = [], speed
    while s > 2.0:
        stages.append(2.0)
        s /= 2.0
    while s < 0.5:
        stages.append(0.5)
        s /= 0.5
    stages.append(s)
    return ",".join(f"atempo={x:.6g}" for x in stages)


def render_audio(src_wav: str | Path, segs: list[dict], out_wav: str | Path) -> Path:
    parts, labels = [], []
    for i, s in enumerate(segs):
        a, b = sorted((s["src_start"], s["src_end"]))
        chain = f"[0:a]atrim=start={a}:end={b},asetpts=PTS-STARTPTS"
        if s["kind"] == "rewind":
            chain += ",areverse"
        if s["speed"] != 1.0:
            chain += "," + atempo_chain(s["speed"])
        parts.append(chain + f"[a{i}]")
        labels.append(f"[a{i}]")
    fc = ";".join(parts) + ";" + "".join(labels) + f"concat=n={len(segs)}:v=0:a=1[out]"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(src_wav), "-filter_complex", fc, "-map", "[out]",
                    "-ar", "48000", str(out_wav)], check=True)
    return Path(out_wav)
