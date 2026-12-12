/**
 * VoiceStream — opt-in feed for the speech-emotion model (emotion2vec+ on the local engine).
 *
 * Only runs when the engine reports voice emotion as enabled (/config.json), i.e. the person
 * started it with BLITZ_OVERLAY_VOICE_EMOTION=emotion2vec. It resamples the mic to 16 kHz and
 * sends a short chunk over the localhost WebSocket only when there is speech in it. The engine
 * analyzes chunks in memory and never stores them.
 */
import { Resampler, floatToPcm16Base64, rms } from "./emotion-math.js";

const CHUNK_SECONDS = 2.5;
const SPEECH_RMS = 0.012;
const RATE = 16000;

export class VoiceStream {
  constructor(send) {
    this.send = send;           // (msg) => void
    this.active = false;
    this._buf = [];
    this._len = 0;
  }

  async start(tap) {
    if (!tap || this.active) return false;
    try {
      await tap.ctx.audioWorklet.addModule(new URL("./pcm-worklet.js", import.meta.url));
      const node = new AudioWorkletNode(tap.ctx, "pcm-tap", { numberOfInputs: 1, numberOfOutputs: 0 });
      const resampler = new Resampler(tap.ctx.sampleRate, RATE);
      node.port.onmessage = (e) => this._push(resampler.push(e.data));
      tap.source.connect(node);
      this._node = node;
      this.active = true;
      return true;
    } catch (err) {
      console.warn("[VoiceStream] unavailable (non-fatal):", err.message);
      return false;
    }
  }

  _push(samples) {
    if (!samples.length) return;
    this._buf.push(samples);
    this._len += samples.length;
    if (this._len < RATE * CHUNK_SECONDS) return;
    const chunk = new Float32Array(this._len);
    let off = 0;
    for (const b of this._buf) { chunk.set(b, off); off += b.length; }
    this._buf = []; this._len = 0;
    if (rms(chunk) < SPEECH_RMS) return;         // silence: nothing to send
    this.send({ type: "voice", sample_rate: RATE, pcm: floatToPcm16Base64(chunk) });
  }
}
