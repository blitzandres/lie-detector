// Unit tests for the v2 assessment view helpers. Run with: node --test tests/web/
import { test } from "node:test";
import assert from "node:assert/strict";
import {
  RING_START, RING_SWEEP, ringArcs, levelTone, bandText, SeriesBuffer, timelineSample,
  fibonacciSphere, rotate, project, sphereLayout, cueGlow, pulsePath,
} from "../../apps/overlay-web/js/assessment-math.js";

test("ring arcs map 0..1 onto the 270° gauge and keep the band around the value", () => {
  const a = ringArcs(0.5, [0.3, 0.8]);
  assert.equal(a.start, RING_START);
  assert.ok(Math.abs(a.value - (RING_START + RING_SWEEP / 2)) < 1e-9);
  assert.ok(a.bandStart <= a.value && a.value <= a.bandEnd);
  const clamped = ringArcs(2, [-1, 5]);
  assert.ok(Math.abs(clamped.value - (RING_START + RING_SWEEP)) < 1e-9);
  assert.equal(clamped.bandStart, RING_START);
  // A band that does not contain the value is widened to include it.
  const fixed = ringArcs(0.9, [0.1, 0.2]);
  assert.ok(fixed.bandEnd >= fixed.value);
});

test("only a strong multi-channel reading is red", () => {
  assert.equal(levelTone("strong"), "red");
  assert.equal(levelTone("elevated"), "orange");
  assert.equal(levelTone("baseline"), "green");
  assert.equal(levelTone("calibrating"), "blue");
  assert.equal(levelTone("lie"), "gray");
});

test("band text is a plain range and says when there is no data", () => {
  assert.equal(bandText([0.4, 0.72]), "40 to 72%");
  assert.equal(bandText([0, 1]), "Not enough data yet");
  assert.equal(bandText(null), "");
});

test("series buffer keeps a fixed time span and resets on a clock restart", () => {
  const b = new SeriesBuffer(1000);
  for (let t = 0; t <= 3000; t += 100) b.push(t, { risk: t / 3000 });
  assert.ok(b.items[0].ts >= 2000);
  assert.equal(b.latest.ts, 3000);
  b.push(50, { risk: 0 });
  assert.equal(b.items.length, 1);
});

test("series segments break where values are missing", () => {
  const b = new SeriesBuffer(10000);
  [[0, 0.1], [100, 0.2], [200, null], [300, 0.4], [400, 0.5]].forEach(([t, v]) => b.push(t, { risk: v }));
  const segs = b.segments("risk", 400, 100, 50);
  assert.equal(segs.length, 2);
  assert.equal(segs[1][1][0], 100);   // newest sample sits at the right edge
  assert.equal(segs[1][1][1], 25);    // 0.5 is half height
});

test("timeline sample hides risk while calibrating and reads families and pulse", () => {
  const s = timelineSample({
    status: "WATCH", risk: 0.5, flag: false, physio: { bpm: 74 },
    assessment: { risk_interval: [0.3, 0.7] },
    families: [{ name: "visual", online: true, vote: false, activity: 0.4 },
               { name: "audio", online: false, vote: false, activity: 0 },
               { name: "physio", online: true, vote: true, activity: 0.2 }],
  });
  assert.equal(s.risk, 0.5);
  assert.equal(s.lo, 0.3);
  assert.equal(s.bpm, 74);
  assert.deepEqual(s.fams, { visual: 0.4, audio: null, physio: 1 });
  assert.equal(timelineSample({ status: "CALIBRATING", risk: 0.5 }).risk, null);
});

test("fibonacci sphere gives unit vectors spread over both hemispheres", () => {
  const pts = fibonacciSphere(42);
  assert.equal(pts.length, 42);
  for (const [x, y, z] of pts) assert.ok(Math.abs(Math.hypot(x, y, z) - 1) < 1e-9);
  assert.ok(pts.some((p) => p[1] > 0.5) && pts.some((p) => p[1] < -0.5));
});

test("rotation preserves length and projection brings near points forward", () => {
  const v = rotate([0.3, 0.4, Math.sqrt(1 - 0.25)], 1.1, -0.4);
  assert.ok(Math.abs(Math.hypot(...v) - 1) < 1e-9);
  const front = project([0, 0, 1], 100, 0, 0);
  const back = project([0, 0, -1], 100, 0, 0);
  assert.ok(front.scale > back.scale);
});

test("sphere layout groups cues by channel and glow tracks shaped z", () => {
  const rows = [
    { cue_id: "physio.heart_rate", family: "physio" },
    { cue_id: "visual.blink_rate", family: "visual" },
    { cue_id: "audio.tremor", family: "audio" },
  ];
  assert.deepEqual(sphereLayout(rows).map((n) => n.family), ["visual", "audio", "physio"]);
  assert.equal(cueGlow({ online: false, z: 9 }), 0);
  assert.equal(cueGlow({ online: true, z: 0 }), 0);
  assert.equal(cueGlow({ online: true, z: 6 }), 1);
  assert.ok(cueGlow({ online: true, z: 1.5 }) < cueGlow({ online: true, z: 2.5 }));
});

test("pulse path spans the width and stays inside the box", () => {
  const pts = pulsePath([-1, 0, 1, 0, -1], 100, 40, 4);
  assert.equal(pts[0][0], 4);
  assert.equal(pts[4][0], 96);
  for (const [, y] of pts) assert.ok(y >= 4 - 1e-9 && y <= 36 + 1e-9);
  assert.deepEqual(pulsePath([], 10, 10), []);
});
