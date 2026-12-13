import { WebcamSource } from "./capture.js";
import { MediaPipeExtractor } from "./mediapipe-extractor.js";
import { RppgSampler } from "./rppg-sampler.js";
import { AudioCapture } from "./audio-capture.js";
import { WebSpeechTranscriber } from "./transcriber.js";
import { WsClient } from "./ws-client.js";
import { OverlayRenderer } from "./overlay-renderer.js";
import { Enneagram } from "./enneagram.js";
import { CueVerifier } from "./cue-verifier.js";
import { BellPlayer } from "./bell.js";
import { CuePolygon } from "./cue-polygon.js";
import { Calibration } from "./calibration.js";
import { QaPanel } from "./qa-panel.js";
import { ThemeController } from "./theme.js";
import { FaceEmotion } from "./emotion-face.js";
import { VoiceStream } from "./voice-stream.js";
import { EmotionPanel } from "./emotion-panel.js";
import { AssessmentCard } from "./confidence-ring.js";
import { SignalTimeline } from "./signal-timeline.js";
import { HoloSphere } from "./holo-sphere.js";

const $ = (id) => document.getElementById(id);
new ThemeController([...document.querySelectorAll('.segmented[aria-label="Appearance"] button')]);

const video = document.getElementById("cam");
const canvas = document.getElementById("overlay");
const panel = {
  status: document.getElementById("status"),
  risk: document.getElementById("risk-fill"),
  riskValue: document.getElementById("risk-value"),
  agree: document.getElementById("agree"),
  message: document.getElementById("message"),
  voters: document.getElementById("voters"),
  toggle: document.getElementById("toggle"),
  body: document.getElementById("panel-body"),
};

const extractor = new MediaPipeExtractor();
const sampler = new RppgSampler();
const audio = new AudioCapture();
const transcriber = new WebSpeechTranscriber();
let _lastTranscriptSeq = -1;
const renderer = new OverlayRenderer(canvas, panel);
const enneagram = new Enneagram(document.getElementById("enneagram"));

const caption = document.getElementById("caption");
const sttNotice = document.getElementById("stt-notice");
document.getElementById("stt-toggle").addEventListener("click", () => {
  if (transcriber.available) {
    transcriber.stop();
    sttNotice.style.display = "none";
    caption.textContent = "";
  }
});
const cueVerifier = new CueVerifier({
  verdict: document.getElementById("verdict"),
  convergence: document.getElementById("convergence"),
});
const bellPlayer = new BellPlayer();
const cuePolygon = new CuePolygon(document.getElementById("cue-polygon"));
const calibration = new Calibration(document.getElementById("calibration"));
const trustEl = document.getElementById("trust");
const connEl = $("conn");

// Emotion reading: face model runs in the browser; voice model (optional) runs on the engine.
const faceEmotion = new FaceEmotion();
const emotionPanel = new EmotionPanel({
  label: $("emo-label"), sub: $("emo-sub"), orb: $("emo-orb"), bars: $("emo-bars"),
  map: $("mood-map"), voice: $("emo-voice"), agree: $("emo-agree"),
  chip: $("emo-chip"), chipLabel: $("emo-chip-label"), chipDot: $("emo-chip-dot"),
});
faceEmotion.onState = (s) => emotionPanel.setModelState(s);
const assessment = new AssessmentCard({
  ring: $("assess-ring"), headline: $("assess-headline"), band: $("assess-band"),
  quality: $("assess-quality"), qualityBar: $("assess-quality-bar"), drivers: $("assess-drivers"),
  explained: $("assess-explained"), caveat: $("assess-caveat"), engine: $("assess-engine"),
  bpm: $("pulse-bpm"), bpmSub: $("pulse-sub"), pulse: $("pulse-wave"),
});
const timeline = new SignalTimeline($("signal-timeline"));
const sphere = new HoloSphere($("holo-sphere"));
let voiceStream = null;
let _sensitivity = 0;
document.getElementById("sens").addEventListener("input", (e) => {
  _sensitivity = parseFloat(e.target.value);
});

const wsUrl = `ws://${location.host}/ws`;
let qaPanel;
const ws = new WsClient(wsUrl, (c) => {
  if (c.type === "turn_result") { qaPanel.showResult(c); enneagram.setTurn(c); return; }
  renderer.setConsensus(c);
  enneagram.setConsensus(c);
  cueVerifier.setConsensus(c);
  cuePolygon.setConsensus(c);
  calibration.setConsensus(c);
  emotionPanel.setAffect(c.affect);
  assessment.setConsensus(c);
  timeline.setConsensus(c);
  sphere.setConsensus(c);
  bellPlayer.handle(c.bell);
  enneagram.setTrust(bellPlayer.trust());
  trustEl.textContent =
    `Trust ${Math.round(bellPlayer.trust() * 100)}% · ${bellPlayer.bellCount()} bells a minute`;
},
  (s) => {
    const online = s === "engine-online";
    connEl.dataset.state = online ? "online" : "offline";
    connEl.textContent = online ? "Engine online" : "Engine offline";
    if (online) { if (panel.message.textContent.startsWith("Engine offline")) panel.message.textContent = ""; }
    else panel.message.textContent = "Engine offline. Reconnecting…";
  });

qaPanel = new QaPanel({
  question: document.getElementById("qa-question"),
  answer: document.getElementById("qa-answer"),
  start: document.getElementById("qa-start"),
  judge: document.getElementById("qa-judge"),
  fillRead: document.getElementById("qa-fill-read"),
  fillTrue: document.getElementById("qa-fill-true"),
  fillFalse: document.getElementById("qa-fill-false"),
  verdict: document.getElementById("qa-verdict"),
}, ws, () => (transcriber.available ? transcriber.latest().text : ""), () => Math.round(performance.now()));

panel.toggle.addEventListener("click", () => panel.body.classList.toggle("collapsed"));

async function loadConfig() {
  try {
    const r = await fetch("/config.json", { cache: "no-store" });
    if (r.ok) return await r.json();
  } catch (err) {
    console.warn("[main] /config.json unavailable:", err.message);
  }
  return { face_emotion: { enabled: false }, voice_emotion: { enabled: false } };
}

async function start() {
  enneagram.start();
  cuePolygon.start();
  emotionPanel.start();
  assessment.start();
  timeline.start();
  sphere.start();
  const config = await loadConfig();
  const face = config.face_emotion || {};
  // Model download (~16 MB, cached by the browser) must never block the camera or the overlay.
  faceEmotion.init(face.enabled ? face.model_url : null);
  // Mic capture: independent try/catch — a denied mic must never kill the visual overlay.
  try {
    await audio.start();
    transcriber.start();
    if (config.voice_emotion && config.voice_emotion.enabled) {
      voiceStream = new VoiceStream((m) => ws.send(m));
      await voiceStream.start(audio.tap());
    }
  } catch (err) {
    console.warn("[main] Mic start failed (non-fatal):", err.message);
  }
  if (!transcriber.available) sttNotice.style.display = "none";
  try {
    const source = new WebcamSource(video);
    await source.start();
    canvas.width = video.videoWidth || 640;
    canvas.height = video.videoHeight || 480;
    await extractor.init();
    ws.connect();
    requestAnimationFrame(loop);
  } catch (err) {
    panel.message.textContent = `Camera unavailable: ${err.message}`;
  }
}

function loop() {
  const ts = Math.round(performance.now());
  const frame = extractor.extract(video, ts);
  if (frame.face_present && extractor.lastLandmarks) {
    frame.rppg = sampler.sample(video, extractor.lastLandmarks);
    faceEmotion.tick(video, extractor.lastLandmarks, ts);
    const affect = faceEmotion.frameAffect(ts);
    if (affect) frame.affect = affect;
  }
  // Attach audio block when mic is live (nulls omitted so Python side sees absence cleanly)
  if (audio.available) {
    frame.audio = audio.latest();
  }
  // Attach transcript only when the window changed (per-utterance, not per frame).
  if (transcriber.available) {
    const t = transcriber.latest();
    if (t.seq !== _lastTranscriptSeq && t.text) {
      frame.transcript = t;
      _lastTranscriptSeq = t.seq;
    }
    // Display only the most recent ~16 words; CSS clamps the box to 2 lines max.
    caption.textContent = t.text.split(/\s+/).slice(-16).join(" ");
  }
  frame.config = { sensitivity: _sensitivity };
  ws.send(frame);
  renderer.draw(extractor.lastLandmarks);
  requestAnimationFrame(loop);
}

start();
