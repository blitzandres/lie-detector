"""Read the MP4: probe it, pull 16 kHz mono audio, and iterate frames."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

MAX_SECONDS = 600.0


def probe(path: str | Path) -> dict:
    out = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries",
        "format=duration:stream=codec_type,width,height,avg_frame_rate,nb_frames", "-of", "json", str(path)])
    info = json.loads(out)
    video = next(s for s in info["streams"] if s["codec_type"] == "video")
    num, den = (int(x) for x in video["avg_frame_rate"].split("/"))
    return {
        "duration": float(info["format"]["duration"]),
        "width": int(video["width"]),
        "height": int(video["height"]),
        "fps": num / den if den else 30.0,
        "has_audio": any(s["codec_type"] == "audio" for s in info["streams"]),
    }


def check_length(meta: dict, start: float = 0.0, duration: float | None = None) -> float:
    span = (duration if duration is not None else meta["duration"] - start)
    if span > MAX_SECONDS + 0.5:
        raise ValueError(f"video span is {span:.1f} s; the limit is {MAX_SECONDS:.0f} s (10 minutes)")
    return span


def extract_audio(path: str | Path, out_wav: str | Path, start: float = 0.0, duration: float | None = None,
                  sr: int = 16000) -> Path:
    cmd = ["ffmpeg", "-y", "-v", "error", "-ss", f"{start}", "-i", str(path)]
    if duration is not None:
        cmd += ["-t", f"{duration}"]
    cmd += ["-vn", "-ac", "1", "-ar", str(sr), "-c:a", "pcm_s16le", str(out_wav)]
    subprocess.run(cmd, check=True)
    return Path(out_wav)


def cut_clip(path: str | Path, out_mp4: str | Path, start: float, duration: float) -> Path:
    """Re-encode a span so frame times start at 0 (used for the 30 s first run)."""
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", f"{start}", "-i", str(path), "-t", f"{duration}",
                    "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", "-c:a", "aac", str(out_mp4)], check=True)
    return Path(out_mp4)


def iter_frames(path: str | Path):
    """Yield (index, time_s, BGR frame) for every frame, timestamps from the container."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    i = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            yield i, t, frame
            i += 1
    finally:
        cap.release()
