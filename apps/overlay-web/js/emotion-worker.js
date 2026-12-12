/**
 * Module worker that runs the face-emotion model off the main thread, so the camera overlay
 * and animations never stutter. Receives a preprocessed 224×224 tensor; returns raw outputs.
 * Nothing leaves the browser: onnxruntime-web runs the model locally (WebAssembly).
 */
import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.wasm.min.mjs";

ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
ort.env.wasm.numThreads = 1;   // no cross-origin isolation here, so threads are unavailable
ort.env.logLevel = "error";

let session = null;

self.onmessage = async (e) => {
  const msg = e.data || {};
  try {
    if (msg.type === "init") {
      session = await ort.InferenceSession.create(msg.modelUrl, {
        executionProviders: ["wasm"], graphOptimizationLevel: "all",
      });
      self.postMessage({ type: "ready" });
    } else if (msg.type === "infer" && session) {
      const size = msg.size;
      const input = new ort.Tensor("float32", msg.tensor, [1, 3, size, size]);
      const t0 = performance.now();
      const out = await session.run({ [session.inputNames[0]]: input });
      const data = out[session.outputNames[0]].data;
      self.postMessage({ type: "result", id: msg.id, output: Array.from(data), ms: performance.now() - t0 });
    }
  } catch (err) {
    self.postMessage({ type: "error", id: msg.id, message: String(err && err.message || err) });
  }
};
