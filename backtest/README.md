# Video backtest harness

Runs recorded, labelled videos through the **same** Blitz Engine the Live Consensus Overlay
uses, offline, and scores what it would have shown against the labels.

```
video ──► backtest.extract ──► FeatureFrames ──► blitz_overlay.pipeline.OverlaySession ──► per-clip summary ──► metrics
          (MediaPipe FaceLandmarker,            (unchanged engine: rolling baseline,
           same model as the browser;            40 cues, Bayesian fusion, two-gate)
           ports of the browser JS for
           geometry, head pose, rPPG ROI,
           Web Audio scalars, transcript window)
```

`backtest/frames.py` is a line-by-line port of the browser extractors in
`apps/overlay-web/js/`. Keep the two in sync: a mismatch makes the backtest measure a
different engine from the one users run.

## Before and after: one command

```bash
python -m backtest.compare --base origin/main --head .              # all 91 CREMA-D actors
python -m backtest.compare --base origin/main --head . --actors 12  # quick check
```

Runs both engine versions through this checkout's harness on the same clips, then prints the
false-flag rate (overall and by emotion), the Diplomacy word-cue lie scores, and the cues
that drive false flags, with 95% intervals and a paired before/after change. A change whose
interval excludes 0 is a real change on this data. Output: `backtest_results/compare/`.

## Install

```bash
pip install -e ".[backtest]"   # mediapipe, opencv-python-headless, scikit-learn
# plus an ffmpeg binary on PATH (audio decoding)
```

On a headless Linux box MediaPipe also needs `libegl1 libgles2`.

## Datasets

Nothing is committed. Each runner downloads into `--data-dir` (default
`~/.cache/blitz-backtest`, or `$BLITZ_BACKTEST_DATA`) and caches extracted features there.
Check each dataset's terms before use; all three below are research-only.

| Runner | Dataset | What it tests | Access |
|---|---|---|---|
| `python -m backtest.cremad` | CREMA-D (7,442 clips, 91 actors; anger, disgust, fear, happy, neutral, sad) | Emotion reading; false FLAGs on truthful emotional speech | GitHub LFS, Open Database License |
| `python -m backtest.ravdess --actors 6` | RAVDESS (24 actors, 8 emotions incl. surprised) | Emotion reading incl. surprise; false FLAGs | Zenodo, CC BY-NC-SA 4.0 |
| `python -m backtest.trial` | Real-life Trial (121 courtroom clips, 61 lies) | Deception | UMich LIT lab direct download |
| `python -m backtest.diplomacy` | Diplomacy (Peskov et al., ACL 2020): 17,289 game messages, ~5% lies marked by the sender | Deception, linguistic cues only (text) | GitHub, CC BY 4.0 |

Other deception sets (MU3D, DOLOS, Bag-of-Lies, MDPE) need a signed agreement or an
institutional request, so they have no runner yet.

## What gets reported

- **Cue rankings** (`backtest/counterfactual.py`): during a replay, every scored frame's cues
  are re-fused with each cue, each family, or one rule removed or changed. Each cue's z comes
  from its own baseline, so this is exactly what the engine would have shown, without a second
  replay (a test checks it against the engine). The ranking says how many truthful clips would
  lose their false flag without each cue, with intervals that resample whole people.
- **People held out**: every interval resamples whole people (actor, or game player), and the
  learned readers are always scored on people (or games) they never saw.

- **Deception** (`trial`): accuracy, sensitivity, specificity and false-positive rate when "any
  FLAG during the clip" is read as "lie"; AUC of mean risk; bootstrap 95% CIs. Run three ways:
  engine defaults, a short in-clip baseline, and a cross-validated classifier on the engine's
  own signals (a ceiling, flagged as optimistic).
- **False alarms** (`cremad`, `ravdess`): every clip is a truthful scripted sentence, so every
  FLAG is a false positive. Broken down by emotion, with the families and cues that fired.
  Each actor is one session: their clips back to back, either neutral clips first (calm
  baseline, then emotional speech) or shuffled.
- **Emotion**: 6- or 8-class accuracy, balanced accuracy, macro-F1 and confusion matrices for
  two reference readers built from the blendshapes the engine already gets (rules, and a
  logistic regression with actors held out), plus the engine's own emotion reader when the
  checked-out version has one (`--engine-emotion module:function` to point at it). CREMA-D
  also reports its human raters' accuracy on the same clips (face only, voice only, both).
- **Face-emotion model** (engines with `blitz_overlay.affect`): `backtest/affect.py` replays the
  browser's path — MediaPipe landmarks, padded square crop, 224x224 ImageNet-normalized, the
  same HSEmotion ONNX (checksum checked against `blitz_overlay.config`) at ~5 Hz, each reading
  attached to frames for 1 s. It is scored on its own (6-class, 8-class where "surprise" or
  "contempt" counts as a miss, and per reading as the live card shows it) and fed into the
  replay so `visual.masked_affect` takes part. The model runs through OpenCV DNN rather than
  onnxruntime-web, so tiny numeric differences from the browser are possible. Voice emotion
  (emotion2vec+) is not replayed; it needs PyTorch. `--face-emotion off` skips all of this.

Results go to `backtest_results/<dataset>/summary.json` (git-ignored).

## Honest limits

- Lie labels in courtroom data come from verdicts, so some are wrong. Clips are short (most under
  30 s), so the engine's 90 s personal baseline cannot finish inside one clip.
- Acted emotion is more intense and cleaner than real conversation; scores on it are an upper bound.
- No word timings: transcripts are spread evenly over the clip for the linguistic window.
