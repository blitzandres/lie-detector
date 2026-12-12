/**
 * FaceEmotion — live facial-emotion reading (happy, sad, surprised, …) on-device.
 *
 * Model: HSEmotion enet_b0_8_va_mtl — EfficientNet-B0 trained on AffectNet with a multi-task
 * head for 8 emotions + valence/arousal (Savchenko, "HSEmotion", ABAW). ~16 MB, runs in a Web
 * Worker via onnxruntime-web at a few frames per second. Uses MediaPipe's face landmarks for
 * the crop, so no second face detector is needed.
 *
 * Privacy: the crop and the model stay in the browser. Only the 8 probabilities and the two
 * valence/arousal numbers are attached to the feature frame.
 */
import { FACE_INPUT, decodeFaceOutput, faceCropBox, rgbaToTensor } from "./emotion-math.js";

const INFER_EVERY_MS = 200;   // ~5 Hz is plenty for a calm readout
const FRESH_MS = 1000;        // a reading older than this is not attached to frames
const MODEL_NAME = "hsemotion-enet_b0_8_va_mtl";

export class FaceEmotion {
  constructor() {
    this.state = "off";        // off | loading | ready | error
    this.error = "";
    this.latest = null;        // {probs, valence, arousal, dominant, confidence, ts}
    this.latencyMs = null;
    this._worker = null;
    this._busy = false;
    this._lastRun = -Infinity;
    this._id = 0;
    this._canvas = null;
    this._ctx = null;
    this.onState = () => {};
  }

  async init(modelUrl) {
    if (!modelUrl) { this._setState("off"); return; }
    this._setState("loading");
    this._canvas = document.createElement("canvas");
    this._canvas.width = this._canvas.height = FACE_INPUT;
    this._ctx = this._canvas.getContext("2d", { willReadFrequently: true });
    try {
      this._worker = new Worker(new URL("./emotion-worker.js", import.meta.url), { type: "module" });
    } catch (err) {
      this._fail(err); return;
    }
    const absolute = new URL(modelUrl, location.href).href;
    await new Promise((resolve) => {
      this._worker.onmessage = (e) => {
        const m = e.data;
        if (m.type === "ready") { this._setState("ready"); resolve(); }
        else if (m.type === "error" && this.state === "loading") { this._fail(m.message); resolve(); }
        else this._onMessage(m);
      };
      this._worker.onerror = (e) => { this._fail(e.message || "worker failed"); resolve(); };
      this._worker.postMessage({ type: "init", modelUrl: absolute });
    });
    if (this.state === "ready") {
      this._worker.onmessage = (e) => this._onMessage(e.data);
    }
  }

  /** Call every animation frame; runs the model at ~5 Hz when idle. */
  tick(video, landmarks, ts) {
    if (this.state !== "ready" || this._busy || !landmarks) return;
    if (ts - this._lastRun < INFER_EVERY_MS) return;
    const box = faceCropBox(landmarks, video.videoWidth, video.videoHeight);
    if (!box) return;
    this._ctx.drawImage(video, box.x, box.y, box.size, box.size, 0, 0, FACE_INPUT, FACE_INPUT);
    const rgba = this._ctx.getImageData(0, 0, FACE_INPUT, FACE_INPUT).data;
    const tensor = rgbaToTensor(rgba, FACE_INPUT);
    this._busy = true;
    this._lastRun = ts;
    this._pendingTs = ts;
    this._worker.postMessage({ type: "infer", id: ++this._id, size: FACE_INPUT, tensor }, [tensor.buffer]);
  }

  /** The affect block for the outgoing feature frame, or null if stale/unavailable. */
  frameAffect(ts) {
    if (!this.latest || ts - this.latest.ts > FRESH_MS) return null;
    const { probs, valence, arousal } = this.latest;
    return { probs, valence, arousal, model: MODEL_NAME };
  }

  _onMessage(m) {
    if (m.type === "result") {
      this._busy = false;
      const decoded = decodeFaceOutput(m.output);
      if (decoded) this.latest = { ...decoded, ts: this._pendingTs };
      this.latencyMs = m.ms;
    } else if (m.type === "error") {
      this._busy = false;
      console.warn("[FaceEmotion] inference error (non-fatal):", m.message);
    }
  }

  _fail(err) {
    this.error = String(err && err.message ? err.message : err);
    console.warn("[FaceEmotion] unavailable (non-fatal):", this.error);
    this._setState("error");
  }

  _setState(s) { this.state = s; this.onState(s); }
}
