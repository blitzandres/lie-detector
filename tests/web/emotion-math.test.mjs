// Unit tests for the browser-side emotion helpers. Run with: node --test tests/web/
import { test } from "node:test";
import assert from "node:assert/strict";
import {
  FACE_LABELS, FACE_INPUT, faceCropBox, rgbaToTensor, softmax, decodeFaceOutput,
  Resampler, floatToPcm16Base64, rms,
} from "../../apps/overlay-web/js/emotion-math.js";

test("label order matches HSEmotion AffectNet-8 (and the engine)", () => {
  assert.deepEqual(FACE_LABELS,
    ["anger", "contempt", "disgust", "fear", "happiness", "neutral", "sadness", "surprise"]);
  assert.equal(FACE_INPUT, 224);
});

test("faceCropBox is square, padded and clamped to the frame", () => {
  const lm = [{ x: 0.4, y: 0.3 }, { x: 0.6, y: 0.7 }];
  const box = faceCropBox(lm, 640, 480);
  assert.ok(box.size > 0.4 * 480);           // taller side + padding
  assert.ok(box.x >= 0 && box.y >= 0);
  assert.ok(box.x + box.size <= 640 + 1e-9 && box.y + box.size <= 480 + 1e-9);
  assert.equal(faceCropBox([], 640, 480), null);
  assert.equal(faceCropBox([{ x: 0.5, y: 0.5 }], 640, 480), null);   // degenerate
  const edge = faceCropBox([{ x: 0.0, y: 0.0 }, { x: 0.3, y: 0.4 }], 640, 480);
  assert.equal(edge.x, 0); assert.equal(edge.y, 0);
});

test("rgbaToTensor writes NCHW planes with ImageNet normalization", () => {
  const size = 2;
  const rgba = new Uint8ClampedArray(size * size * 4);
  for (let i = 0; i < size * size; i++) rgba.set([255, 0, 124, 255], i * 4);
  const t = rgbaToTensor(rgba, size);
  assert.equal(t.length, 3 * size * size);
  assert.ok(Math.abs(t[0] - (1 - 0.485) / 0.229) < 1e-5);           // R plane
  assert.ok(Math.abs(t[4] - (0 - 0.456) / 0.224) < 1e-5);           // G plane
  assert.ok(Math.abs(t[8] - (124 / 255 - 0.406) / 0.225) < 1e-5);   // B plane
});

test("softmax sums to one and is stable for big logits", () => {
  const p = softmax([1000, 1000, 999]);
  assert.ok(Math.abs(p.reduce((a, b) => a + b, 0) - 1) < 1e-12);
  assert.ok(p[0] > p[2]);
});

test("decodeFaceOutput reads 8 logits + valence + arousal", () => {
  const out = [0, 0, 0, 0, 5, 0, 0, 0, 0.4, 2.5];
  const d = decodeFaceOutput(Float32Array.from(out));
  assert.equal(d.dominant, "happiness");
  assert.ok(d.confidence > 0.9);
  assert.ok(Math.abs(d.valence - 0.4) < 1e-6);
  assert.equal(d.arousal, 1);                 // clamped
  assert.equal(decodeFaceOutput([1, 2]), null);
  assert.equal(decodeFaceOutput(out.slice(0, 8)).valence, null);
});

test("Resampler turns 48 kHz into 16 kHz across chunk boundaries", () => {
  const r = new Resampler(48000, 16000);
  const a = r.push(new Float32Array(4800).fill(0.5));
  const b = r.push(new Float32Array(4800).fill(0.5));
  assert.equal(a.length + b.length, 3200);
  assert.ok(Math.abs(a[0] - 0.5) < 1e-6);
  const r44 = new Resampler(44100, 16000);
  const n = r44.push(new Float32Array(44100)).length;
  assert.ok(Math.abs(n - 16000) <= 1);
});

test("floatToPcm16Base64 encodes little-endian int16 the engine can decode", () => {
  const b64 = floatToPcm16Base64(Float32Array.from([0, 1, -1, 2]));
  const bytes = Buffer.from(b64, "base64");
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  assert.deepEqual([0, 1, 2, 3].map((i) => view.getInt16(i * 2, true)), [0, 32767, -32768, 32767]);
});

test("rms", () => {
  assert.equal(rms(new Float32Array(0)), 0);
  assert.ok(Math.abs(rms(Float32Array.from([0.5, -0.5])) - 0.5) < 1e-9);
});
