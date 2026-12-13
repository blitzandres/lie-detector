# Engine v2: how evidence is shaped before it is counted

Engine v2 is the default (`BLITZ_OVERLAY_ENGINE=v2`). Engine v1 is kept, unchanged, for
comparison (`BLITZ_OVERLAY_ENGINE=v1`). Both share the same 42 cues, literature weights and
Bayesian fusion. v2 changes what reaches the fusion and how the result is shown.

## Why

Replaying the overlay on truthful video (CREMA-D: 91 actors reading fixed, neutral sentences
in six acted emotions, so nobody is lying) showed engine v1 raising a FLAG on about half of all
clips, more on happy and angry clips than on neutral ones. The causes, in order of impact:

1. **Emotion read as deception.** Smiles, frowns and mouth stretches during expressive speech
   fired the asymmetric-smile, frown and stretch cues. This is the "Othello error" (Ekman):
   mistaking the display of a felt emotion for leakage.
2. **One-frame spikes.** A single frame several SDs out counted as fully as a sustained change.
3. **Unbounded z.** Near-flat resting baselines turned small movements into z of 20 to 700.
4. **The baseline learned the deviation.** Every frame, including the ones being scored as
   deviant, was added to the rolling baseline.
5. **One weak cue could carry a family.** A lone tier-3 cue could make its family vote.

## The five rules (`blitz_overlay/evidence.py`, `core/calibration/rolling.py`, `core/fusion/`)

| Rule | What it does | Default |
|---|---|---|
| Soft cap | `z' = 3·tanh(z/3)`: near-linear below 2, never above 3 | `Z_CAP = 3.0` |
| Persistence | A cue counts only if ≥60% of its frames in the last 800 ms are at z ≥ 2. Otherwise it is held below the firing threshold. | `SUSTAIN_MS = 800`, `SUSTAIN_FRACTION = 0.6` |
| Emotion explain-away | The face-emotion model's probabilities are compared with this person's own calibration average. When an emotion rises, cues that *are* that emotion's display (FACS) are discounted, up to 85%. | `EMOTION_FULL_DISCOUNT = 0.45`, `EMOTION_MAX_DISCOUNT = 0.85` |
| Common mode | When 4+ expressive facial cues are elevated together (z ≥ 2: the whole face moving, as in talking or laughing), their shared level is subtracted from each. Below that, ordinary noise is left alone, so a lone real change is not hidden. A cue that stands out above the rest still counts. | `COMMON_MODE_MIN_CUES = 4` |
| Calm-gated baseline | After calibration, a frame updates the baseline only when it fired nothing and ≤15% of cues are ≥2.5 SD out. Statistics are cached (refreshed every 250 ms) and at least 300 values are always kept. | `CALM_FAR_Z = 2.5`, `CALM_FAR_SHARE = 0.15` |

Fusion changes (`fuse_by_family(require_breadth=True, use_specificity=True)`):

- **Breadth rule.** A family votes only with two distinct agreeing cues, or one cue of tier ≤2
  whose effective effect size is ≥0.40.
- **Specificity table** (`core/fusion/specificity.py`), described below.

## Re-ranking cues by specificity

Literature weights say how well a cue separates lying from truth in published studies. They say
nothing about how often the cue fires on ordinary truthful speech in this pipeline, which is
what false flags are made of. `scripts/rank_cues.py` measures that: the share of scored frames
in which each cue fired on truthful clips, with the specificity table switched off. A cue that
behaves as the fusion model assumes would fire in about 2% of frames. A cue firing at rate `r`
above that is scaled by `sqrt(0.02 / r)`, clipped to [0.6, 1.0]. Nothing is ever raised. The 0.6
floor was chosen so the synthetic replay (a sustained gaze and heart-rate change) still reaches
FLAG; a floor of 0.3 or 0.5 made FLAG unreachable there, which is too much suppression.

Because a demoted cue's effective effect size also drops, voice tremor (d 0.4 × 0.6) can no
longer make the voice family vote on its own. Tremor fired in 52% of truthful clips and was in
every clip that v2 flagged before the table, so this is where most of the gain comes from.

The table is fitted on actors 1001 to 1015 and checked on actors 1016 to 1030, so the reported
improvement is on people the table never saw. There is no deception data in this set, so the
table can only lower false alarms; it cannot tell us whether a demoted cue would have helped
catch a real lie. Refit it when cues change.

## Emotion reading: personal calibration (`blitz_overlay/affect.py`)

Many faces read as "sad" or "contempt" to the model when at rest. During calibration the
tracker records this person's average resting probabilities and afterwards divides each class
by its resting value to the power 0.5, then renormalizes (a prior correction for label shift).
The raw model output is still sent as `raw_probs`, and the evidence shaper keeps using it.

| CREMA-D, clip-level argmax over 8 labels | Raw model | Personal calibration |
|---|---|---|
| 30 actors, 2,265 clips | 43.2% | 54.4% |
| Actors 1016 to 1030 only (power 0.5 chosen on 1001 to 1015) | 42.9% | 51.5% |

Half of each actor's neutral clips were used as calibration and not scored.

## Does v2 still notice a real change? (sensitivity check)

Cutting false alarms is easy if the engine stops reacting at all, so we planted a sustained
"nervous" pattern into half of the clips of the 15 held-out people (from 0.5 s on: gaze
shifted +0.25, lip press +0.35, pitch ×1.25, pause ratio +0.3) and asked how well each
engine's per-clip risk separates planted clips from clean ones (AUC; 0.5 = cannot tell).

| | Engine v1 | Engine v2 |
|---|---|---|
| Risk separates planted from clean clips | 0.55 | 0.60 |
| Frames at WATCH or FLAG, planted vs clean | 90.3% vs 89.7% | 41.9% vs 31.1% |
| Clips with a FLAG, planted vs clean | 46.4% vs 41.5% | 0% vs 0% |

This check found a bug: the common-mode rule subtracted the 4th-strongest expressive cue even
when that cue was ordinary noise, which shrank a planted lip press from z 5 to 8 down to about
1.1. Common mode now applies only when four expressive cues are elevated (z ≥ 2) at once.

What it still shows: the planted pitch change barely registers (acted speech moves pitch far
more than 25%), and pause ratio is already at its maximum in silence, so only the face moved
clearly. One channel moving is WATCH, not FLAG, by design. The pattern is synthetic, so this
checks that v2 can still see a change; it does not measure catching real lies.

## What the user sees (`assessment` in the payload, schema 1.2)

- `level`: `calibrating`, `baseline`, `elevated` or `strong`. Never "lie" or "deceptive".
- `risk` with `risk_interval`: the deviation score and a band that is never narrower than
  ±0.10 and widens with poor signal and little evidence.
- `signal_quality`: face confidence, channels online and pulse quality, scaled by calibration.
- `drivers`: the top three cues by weighted evidence, with plain names and shares.
- `explained`: cues the engine saw but discounted because an emotion explains them.
- `validity`: published accuracy of video deception detection (55 to 68%; humans 54%) with
  sources, and a caveat sentence that the UI always shows.

## Pulse: POS rPPG (`blitz_overlay/rppg.py`)

Heart rate now uses the POS method (Wang et al., 2017) over forehead and cheek, resampled to a
uniform 30 Hz from real frame timestamps, with a spectral signal-to-noise ratio. Below 1.5 dB
it reports nothing instead of a guess. The SNR also scales the heart-rate cue's quality, and the
last 4 s of the pulse wave are sent to the UI.

## Limits

- CREMA-D is acted, frontal, short and well lit. Real interviews are none of these.
- No dataset we could use contains labelled lies with video, so nothing here measures how often
  v2 catches a real lie. The published ceiling for that is in `validity`.
- The thresholds above were chosen by reasoning and checked on truthful data. They were not
  tuned on the held-out actors.
