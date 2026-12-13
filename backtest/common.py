"""Shared paths and I/O for the backtest runners."""
from __future__ import annotations

import json
import math
import os
import subprocess
import urllib.request
from pathlib import Path

DEFAULT_DATA_DIR = Path(os.environ.get("BLITZ_BACKTEST_DATA", "~/.cache/blitz-backtest")).expanduser()


def download(url: str, dest: Path, retries: int = 3) -> Path:
    """Download ``url`` to ``dest`` unless it already exists (atomic rename)."""
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    last: Exception | None = None
    for _ in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as fh:
                while chunk := r.read(1 << 20):
                    fh.write(chunk)
            tmp.replace(dest)
            return dest
        except Exception as exc:  # network hiccup: retry
            last = exc
    raise RuntimeError(f"download failed: {url}: {last}")


def download_many(pairs: list[tuple[str, Path]], workers: int = 4) -> list[str]:
    from concurrent.futures import ThreadPoolExecutor

    failures: list[str] = []

    def one(p):
        try:
            download(*p)
        except Exception as exc:
            failures.append(f"{p[0]}: {exc}")

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, pairs))
    return failures


def git_rev(path: Path) -> str:
    try:
        return subprocess.run(["git", "-C", str(path), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def _clean(o):
    if isinstance(o, float) and (math.isnan(o) or math.isinf(o)):
        return None
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if hasattr(o, "item"):
        return _clean(o.item())
    return o


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_clean(obj), indent=2))


def pct(x) -> str:
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.1f}%"
