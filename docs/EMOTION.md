# Emotion reading (face + voice)

The overlay now reads **how the person seems to feel** — happy, sad, surprised, angry, afraid,
disgusted, contemptuous or neutral — next to the deception cues. It shows this as a live
emotion card (dominant emotion, all eight probabilities, and a pleasant↔unpleasant /
calm↔energized *mood map*), a chip on the video, and, when voice emotion is on, whether the
face and the voice agree.

> **An emotion is not a lie.** The emotion readout never votes on its own. It feeds only two
> narrow, low-weight cues (below) that, like every other cue, fire only on a deviation from the
> person's own calibrated baseline and still need a second family to agree before a FLAG.

## Models

| Channel | Model | Where it runs | Why this one |
|---|---|---|---|
| Face | **HSEmotion `enet_b0_8_va_mtl`** (EfficientNet-B0, AffectNet-8 + valence/arousal, Savchenko) | In the browser, ONNX via onnxruntime-web in a Web Worker (~5 Hz) | Top-tier accuracy on AffectNet for its size, gives valence/arousal as well as 8 emotions, ~16 MB, small enough for real time on a laptop CPU. The same backbone family is still used by the HSEmotion team in the ABAW 2026 challenge. Apache-2.0 code. |
| Voice (optional) | **emotion2vec+ base** (`iic/emotion2vec_plus_base`) | On the local engine via FunASR | Current open state of the art for speech emotion; language-independent; 9 classes mapped onto the same labels as the face (no "contempt" in voice). |

Face crop: the browser reuses MediaPipe's 478 face landmarks to cut a padded square crop, so no
second face detector is needed. Only the **8 probabilities + valence + arousal** are sent to the
engine — never the image.

## Setup

Face emotion is **on by default**. On first use the browser downloads the model (~16 MB) from
the HSEmotion GitHub repository and caches it. To run fully offline, cache it locally once:

```bash
blitz-overlay --fetch-models     # downloads into models/, verifies SHA-256, then exits
blitz-overlay                    # now serves the model from localhost
```

The checksum is pinned in `blitz_overlay/config.py`; a file that doesn't match is never served.
`models/` and `*.onnx` are gitignored — weights are never committed.

Turn face emotion off with `BLITZ_OVERLAY_FACE_EMOTION=0`.

Voice emotion is **off by default** (it needs PyTorch and a ~360 MB model):

```bash
pip install -e ".[emotion]"
BLITZ_OVERLAY_VOICE_EMOTION=emotion2vec blitz-overlay
```

The model downloads from ModelScope on first start (set `BLITZ_OVERLAY_VOICE_EMOTION_HUB=hf`
to use Hugging Face instead, or `BLITZ_OVERLAY_VOICE_EMOTION_MODEL` to pick another
emotion2vec+ size). When it's on, the browser sends 2.5-second 16 kHz chunks — only when there
is speech in them — over the localhost WebSocket. The engine analyzes each chunk in memory and
never stores it. Chunks that arrive while the model is busy are dropped, so a slow CPU can never
slow down the 30 Hz cue stream.

## The two derived cues

| Cue | Family | What it measures | d | Tier | Source |
|---|---|---|---|---|---|
| `visual.masked_affect` | visual | smile on the mouth × negative-emotion share from the face model | 0.20 | 4 | Porter & ten Brinke 2008 (leakage in masked expressions) |
| `audio.vocal_negative_affect` | audio | negative-emotion share in the latest utterance | 0.26 | 4 | DePaulo et al. 2003 (vocal tension) |

Both are deliberately weighted at the lowest reliability tier. `audio.vocal_negative_affect`
abstains entirely unless voice emotion is enabled.

## Payload

The consensus payload (schema 1.1) gains an `affect` block:

```json
{
  "face":  {"available": true, "dominant": "happiness", "confidence": 0.71,
            "probs": {"anger": 0.02, "...": 0.0}, "valence": 0.42, "arousal": 0.18,
            "model": "hsemotion-enet_b0_8_va_mtl"},
  "voice": {"available": false, "enabled": false},
  "congruent": null,
  "note": "Emotion readout only — an emotion is not a sign of deception on its own."
}
```

The face readout is smoothed (EMA, τ ≈ 450 ms) and goes unavailable after 1.5 s without a
reading; a voice reading stays valid for 8 s. `congruent` is only set when both channels are
confident (≥ 40%) and both have a clear polarity (surprise and neutral don't count).

## Limits

- Emotion models read **expressions**, not inner states. Posed, cultural and individual
  differences are large; treat the readout as a description of the face and voice, not a
  diagnosis.
- AffectNet skews toward posed, well-lit, frontal faces. Expect weaker readings at angles, in
  low light, or with glasses or masks.
- The emotion data is not written to `logs/`.
