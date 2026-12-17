"""Render the 1920x1080 analysis video for a finished run.

python -m blitz_research.render RUN_DIR [--stills 0,150,300] [--node-modules PATH]

Steps: extract the analysed span as JPEG frames, store the auto-replay edit list in analysis.json, write the
MediaPipe mesh connections, render every output frame in headless Chrome, build the edited audio (slow
motion keeps its pitch), mux, and check that every number the view printed exists in analysis.json.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from pathlib import Path

from . import replay

UI = Path(__file__).parent / "ui"


def extract_frames(video: dict, frames_dir: Path) -> int:
    frames_dir.mkdir(parents=True, exist_ok=True)
    if len(list(frames_dir.glob("*.jpg"))) >= video["frames"]:
        return video["frames"]
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", str(video["start"]), "-t", str(video["duration"]),
                    "-i", video["path"], "-vf", f"fps={video['fps']}", "-q:v", "2", "-frames:v",
                    str(video["frames"]), str(frames_dir / "%06d.jpg")], check=True)
    return len(list(frames_dir.glob("*.jpg")))


def write_connections(path: Path) -> None:
    from mediapipe.tasks.python.vision import FaceLandmarksConnections as F

    def pairs(conns):
        return [[c.start, c.end] for c in conns]
    path.write_text(json.dumps({
        "tesselation": pairs(F.FACE_LANDMARKS_TESSELATION), "lips": pairs(F.FACE_LANDMARKS_LIPS),
        "left_eye": pairs(F.FACE_LANDMARKS_LEFT_EYE), "right_eye": pairs(F.FACE_LANDMARKS_RIGHT_EYE),
        "left_eyebrow": pairs(F.FACE_LANDMARKS_LEFT_EYEBROW), "right_eyebrow": pairs(F.FACE_LANDMARKS_RIGHT_EYEBROW),
    }))


def numbers_in(obj, out: set) -> set:
    if isinstance(obj, bool) or obj is None:
        return out
    if isinstance(obj, (int, float)):
        out.add(float(obj))
    elif isinstance(obj, dict):
        for v in obj.values():
            numbers_in(v, out)
    elif isinstance(obj, list):
        for v in obj:
            numbers_in(v, out)
    return out


def check_printed(analysis: dict, printed: list) -> dict:
    """Every number the view printed must be a value stored in analysis.json."""
    known = numbers_in(analysis, set())
    missing = sorted({float(v) for v in printed if isinstance(v, (int, float)) and float(v) not in known})
    return {"printed_distinct": len(set(map(str, printed))), "missing_from_json": missing, "passed": not missing}


def ensure_node_modules(node_modules: Path) -> None:
    link = UI / "node_modules"
    if not link.exists():
        link.symlink_to(node_modules.resolve(), target_is_directory=True)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--stills", help="comma-separated output frame numbers to save as JPEGs instead of a video")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--node-modules", default=str(UI / "node_modules"))
    args = ap.parse_args(argv)
    run = Path(args.run)
    ensure_node_modules(Path(args.node_modules))
    a_path = run / "analysis.json"
    analysis = json.loads(a_path.read_text())
    v = analysis["video"]

    extract_frames(v, run / "frames")
    write_connections(run / "connections.json")
    answers = [q for q in analysis["questions"] if q.get("a_end") is not None]
    segs = replay.edit_list(v["duration"], analysis["convergence_windows"], answers)
    analysis["replay"] = {"rewind_speed": replay.REWIND, "slow_speed": replay.SLOW, "forward_speed": replay.FORWARD,
                          "segments": segs, "output_seconds": segs[-1]["out_end"]}
    a_path.write_text(json.dumps(analysis, separators=(",", ":")))

    if args.stills:
        subprocess.run(["node", str(UI / "render.mjs"), str(run.resolve()), str((run / "stills").resolve()),
                        "--fps", str(args.fps), "--stills", args.stills], check=True)
        printed = json.loads((run / "printed_stills.json").read_text())["values"]
    else:
        silent = run / "view_silent.mp4"
        subprocess.run(["node", str(UI / "render.mjs"), str(run.resolve()), str(silent.resolve()),
                        "--fps", str(args.fps)], check=True)
        src_wav = run / "audio48k.wav"
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", str(v["start"]), "-t", str(v["duration"]), "-i",
                        v["path"], "-vn", "-ac", "1", "-ar", "48000", str(src_wav)], check=True)
        edited = replay.render_audio(src_wav, segs, run / "audio_edited.wav")
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(silent), "-i", str(edited), "-map", "0:v",
                        "-map", "1:a", "-c:v", "copy", "-af", "apad", "-c:a", "aac", "-b:a", "160k", "-shortest",
                        str(run / "view.mp4")], check=True)
        printed = json.loads((run / "printed.json").read_text())["values"]

    check = check_printed(analysis, printed)
    analysis["checks"]["numbers_on_screen_stills" if args.stills else "numbers_on_screen"] = check
    a_path.write_text(json.dumps(analysis, separators=(",", ":")))
    print(json.dumps({"replay_segments": len(segs), "output_seconds": segs[-1]["out_end"],
                      "expected_frames": math.ceil(segs[-1]["out_end"] * args.fps), "numbers_on_screen": check}))


if __name__ == "__main__":
    main()
