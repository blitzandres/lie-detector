/**
 * Pure helpers for the emotion models (no DOM) — unit-tested with `node --test`.
 *
 * Face model: HSEmotion enet_b0_8_va_mtl (EfficientNet-B0, AffectNet-8 + valence/arousal).
 *   input  "input"  float32 [1, 3, 224, 224], RGB, ImageNet mean/std
 *   output "output" float32 [1, 10] = 8 emotion logits + valence + arousal
 */
export const FACE_LABELS = [
  "anger", "contempt", "disgust", "fear", "happiness", "neutral", "sadness", "surprise",
];
export const FACE_INPUT = 224;
const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];

/**
 * Square face crop (in video pixels) around MediaPipe's normalized landmarks, padded a little
 * so it resembles the AffectNet crops the model was trained on. Clamped to the frame.
 */
export function faceCropBox(landmarks, videoW, videoH, pad = 0.12) {
  if (!landmarks || !landmarks.length || !videoW || !videoH) return null;
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (const p of landmarks) {
    if (p.x < minX) minX = p.x; if (p.x > maxX) maxX = p.x;
    if (p.y < minY) minY = p.y; if (p.y > maxY) maxY = p.y;
  }
  const w = (maxX - minX) * videoW, h = (maxY - minY) * videoH;
  if (!(w > 8 && h > 8)) return null;
  const side = Math.max(w, h) * (1 + 2 * pad);
  const cx = ((minX + maxX) / 2) * videoW, cy = ((minY + maxY) / 2) * videoH;
  const size = Math.min(side, videoW, videoH);
  const x = Math.max(0, Math.min(videoW - size, cx - size / 2));
  const y = Math.max(0, Math.min(videoH - size, cy - size / 2));
  return { x, y, size };
}

/** RGBA bytes (ImageData.data, size×size) -> NCHW float32, ImageNet-normalized. */
export function rgbaToTensor(rgba, size = FACE_INPUT) {
  const n = size * size;
  const out = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) {
    const j = i * 4;
    out[i] = (rgba[j] / 255 - MEAN[0]) / STD[0];
    out[n + i] = (rgba[j + 1] / 255 - MEAN[1]) / STD[1];
    out[2 * n + i] = (rgba[j + 2] / 255 - MEAN[2]) / STD[2];
  }
  return out;
}

export function softmax(logits) {
  const m = Math.max(...logits);
  const e = logits.map((v) => Math.exp(v - m));
  const s = e.reduce((a, b) => a + b, 0) || 1;
  return e.map((v) => v / s);
}

const clamp1 = (v) => Math.max(-1, Math.min(1, Number.isFinite(v) ? v : 0));

/** Model output (length 10) -> {probs: {label: p}, valence, arousal, dominant, confidence}. */
export function decodeFaceOutput(output) {
  const arr = Array.from(output || []);
  if (arr.length < FACE_LABELS.length) return null;
  const p = softmax(arr.slice(0, FACE_LABELS.length));
  const probs = {};
  FACE_LABELS.forEach((label, i) => { probs[label] = p[i]; });
  let dominant = FACE_LABELS[0];
  for (const label of FACE_LABELS) if (probs[label] > probs[dominant]) dominant = label;
  const hasVA = arr.length >= FACE_LABELS.length + 2;
  return {
    probs,
    valence: hasVA ? clamp1(arr[FACE_LABELS.length]) : null,
    arousal: hasVA ? clamp1(arr[FACE_LABELS.length + 1]) : null,
    dominant,
    confidence: probs[dominant],
  };
}

/**
 * Streaming resampler: Float32 chunks at `fromRate` -> 16 kHz (box-filter average, which also
 * acts as a cheap anti-alias low-pass). Keeps fractional state between calls.
 */
export class Resampler {
  constructor(fromRate, toRate = 16000) {
    this.ratio = fromRate / toRate;
    this._acc = 0; this._n = 0; this._pos = 0;
  }

  push(input) {
    const out = [];
    for (let i = 0; i < input.length; i++) {
      this._acc += input[i]; this._n += 1; this._pos += 1;
      if (this._pos >= this.ratio) {
        out.push(this._acc / this._n);
        this._pos -= this.ratio; this._acc = 0; this._n = 0;
      }
    }
    return Float32Array.from(out);
  }
}

/** Float32 [-1,1] -> base64 little-endian int16 (what the engine's voice endpoint expects). */
export function floatToPcm16Base64(samples) {
  const buf = new ArrayBuffer(samples.length * 2);
  const view = new DataView(buf);
  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  const bytes = new Uint8Array(buf);
  let bin = "";
  for (let i = 0; i < bytes.length; i += 0x8000) bin += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return btoa(bin);
}

export function rms(samples) {
  if (!samples.length) return 0;
  let s = 0;
  for (let i = 0; i < samples.length; i++) s += samples[i] * samples[i];
  return Math.sqrt(s / samples.length);
}
