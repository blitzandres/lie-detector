"""Emotion readers scored by the backtest.

The current engine has no emotion output, so this module provides two *reference* readers
built only from the MediaPipe blendshapes the engine already receives:

- ``rule_reader``: transparent FACS-style rules (smile+cheek raise = happy, brow raise + eye
  widen + jaw drop = surprised, ...). No training. This is the floor a hand-tuned approach gets.
- ``fit_learned_reader``: a multinomial logistic regression on clip-level blendshape stats,
  always evaluated with subjects held out (no person appears in both train and test).

The upgraded engine's emotion model plugs in through ``engine_reader`` once it exists; the
backtest scores all readers on the same clips so the comparison is like for like.
"""
from __future__ import annotations

import importlib
from collections.abc import Callable

import numpy as np

EMOTIONS = ("neutral", "happy", "sad", "angry", "fearful", "disgust", "surprised", "calm")


def _avg(bs: dict, *keys: str) -> float:
    return sum(bs.get(k, 0.0) for k in keys) / len(keys)


def rule_scores(bs: dict) -> dict[str, float]:
    """Per-emotion evidence from one blendshape summary (e.g. a clip's 90th percentile,
    optionally minus the same person's neutral mean)."""
    smile = _avg(bs, "mouthSmileLeft", "mouthSmileRight")
    cheek = _avg(bs, "cheekSquintLeft", "cheekSquintRight")
    frown = _avg(bs, "mouthFrownLeft", "mouthFrownRight")
    brow_in = bs.get("browInnerUp", 0.0)
    brow_out = _avg(bs, "browOuterUpLeft", "browOuterUpRight")
    brow_down = _avg(bs, "browDownLeft", "browDownRight")
    eye_wide = _avg(bs, "eyeWideLeft", "eyeWideRight")
    eye_squint = _avg(bs, "eyeSquintLeft", "eyeSquintRight")
    sneer = _avg(bs, "noseSneerLeft", "noseSneerRight")
    stretch = _avg(bs, "mouthStretchLeft", "mouthStretchRight")
    press = _avg(bs, "mouthPressLeft", "mouthPressRight")
    shrug_up = bs.get("mouthShrugUpper", 0.0)
    jaw = bs.get("jawOpen", 0.0)
    return {
        "happy": smile + 0.5 * cheek,
        "sad": frown + 0.5 * brow_in - 0.5 * smile,
        "angry": brow_down + 0.5 * press + 0.3 * eye_squint - 0.5 * smile,
        "disgust": sneer + 0.5 * shrug_up + 0.3 * brow_down - 0.5 * smile,
        "fearful": eye_wide + 0.5 * brow_in + 0.5 * stretch - 0.5 * smile,
        "surprised": eye_wide + 0.5 * (brow_in + brow_out) + 0.5 * jaw - 0.5 * smile,
    }


def rule_reader(bs: dict, labels: list[str], neutral_threshold: float = 0.12) -> str:
    scores = {k: v for k, v in rule_scores(bs).items() if k in labels}
    best = max(scores, key=scores.get) if scores else "neutral"
    if "neutral" in labels and (not scores or scores[best] < neutral_threshold):
        return "neutral"
    return best


def feature_vector(mean: dict, p90: dict, keys: list[str],
                   neutral_mean: dict | None = None) -> np.ndarray:
    nm = neutral_mean or {}
    m = [mean.get(k, 0.0) - nm.get(k, 0.0) for k in keys]
    p = [p90.get(k, 0.0) - nm.get(k, 0.0) for k in keys]
    return np.asarray(m + p, dtype=float)


def grouped_cv_predict(X: np.ndarray, y: list[str], groups: list[str], n_splits: int = 5,
                       seed: int = 0) -> list[str]:
    """Out-of-fold predictions with whole subjects held out (needs scikit-learn)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    y_arr = np.asarray(y)
    pred = np.empty(len(y), dtype=object)
    for tr, te in GroupKFold(n_splits=n_splits).split(X, y_arr, groups):
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.5))
        clf.fit(X[tr], y_arr[tr])
        pred[te] = clf.predict(X[te])
    return pred.tolist()


# Candidate import paths for the upgraded engine's emotion reader. The upgrade lands on its own
# branch; when it does, point one of these at its public entry point (or pass --engine-emotion).
ENGINE_EMOTION_CANDIDATES = (
    "blitz_overlay.emotion:read_clip_emotion",
    "blitz_overlay.cues.emotion:read_clip_emotion",
)


def engine_reader(spec: str | None = None) -> Callable | None:
    """Return the engine's own clip-emotion function, if the checked-out engine has one.

    The callable must take (frames: list[dict], labels: list[str]) and return a label.
    """
    for cand in ([spec] if spec else list(ENGINE_EMOTION_CANDIDATES)):
        mod_name, _, attr = cand.partition(":")
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        fn = getattr(mod, attr, None)
        if callable(fn):
            return fn
    return None
