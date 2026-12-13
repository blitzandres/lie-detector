"""FastAPI app: serves the browser overlay (static) and the /ws feature-frame endpoint.

One process = engine + browser host, so the whole thing starts with one command.
Raw video never reaches here — only feature frames (spec §3).
"""
from __future__ import annotations

import asyncio
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from blitz_overlay.config import FACE_EMOTION_MODEL_FILE, OverlayConfig
from blitz_overlay.content.ollama_judge import OllamaContentJudge
from blitz_overlay.models import local_face_model
from blitz_overlay.pipeline import OverlaySession
from blitz_overlay.voice_emotion import VoiceEmotionAnalyzer, make_voice_emotion_from_env

WEB_DIR = Path(__file__).resolve().parents[1] / "apps" / "overlay-web"


def _make_content_judge():
    """Real Ollama judge only when BLITZ_OVERLAY_CONTENT=ollama; otherwise None → the session's
    deterministic StubContentJudge (so the test suite never hits a live LLM)."""
    if os.getenv("BLITZ_OVERLAY_CONTENT", "").lower() == "ollama":
        return OllamaContentJudge(model=os.getenv("BLITZ_OVERLAY_OLLAMA_MODEL", "llama3.2:3b"))
    return None


def create_app(config: OverlayConfig | None = None,
               voice_emotion: VoiceEmotionAnalyzer | None = None) -> FastAPI:
    config = config or OverlayConfig.from_env()
    # One speech-emotion model per process (it is large); sessions share it read-only.
    voice_emotion = voice_emotion or make_voice_emotion_from_env()
    app = FastAPI(title="Blitz Live Consensus Overlay")

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html")

    @app.get("/config.json")
    def client_config() -> dict:
        """What the browser should load: face-emotion model location + voice-emotion switch."""
        model_url = None
        if config.face_emotion:
            model_url = (f"/models/{FACE_EMOTION_MODEL_FILE}" if local_face_model(config.models_dir)
                         else config.face_emotion_model_url)
        return {
            "face_emotion": {"enabled": config.face_emotion, "model_url": model_url,
                             "model": "hsemotion-enet_b0_8_va_mtl"},
            "voice_emotion": {"enabled": voice_emotion is not None,
                              "model": voice_emotion.name if voice_emotion else None,
                              "sample_rate": 16000},
        }

    @app.get("/models/{name}")
    def model_file(name: str) -> FileResponse:
        path = local_face_model(config.models_dir) if name == FACE_EMOTION_MODEL_FILE else None
        if path is None:
            raise HTTPException(status_code=404)
        return FileResponse(path, media_type="application/octet-stream")

    @app.websocket("/ws")
    async def ws(websocket: WebSocket) -> None:
        await websocket.accept()
        session = OverlaySession(
            gate_threshold=config.gate,
            baseline_seconds=config.baseline_seconds,
            log_dir=config.log_dir,
            content_judge=_make_content_judge(),
            voice_emotion=voice_emotion,
            engine=config.engine,
        )
        voice_busy = False
        voice_tasks: set[asyncio.Task] = set()   # keep references so tasks aren't GC'd mid-run

        async def run_voice(pcm: str, sr: int) -> None:
            nonlocal voice_busy
            try:
                await asyncio.to_thread(session.analyze_voice, pcm, sr)
            except Exception as exc:  # a failing optional model must never kill the overlay
                print(f"[blitz] voice emotion unavailable: {exc}")
            finally:
                voice_busy = False

        try:
            while True:
                raw = await websocket.receive_json()
                if raw.get("type") == "voice":
                    # Optional speech-emotion chunk. Dropped (not queued) while the model is busy,
                    # so a slow CPU can never back up the 30 Hz frame stream.
                    if session.voice_emotion is not None and not voice_busy:
                        voice_busy = True
                        task = asyncio.create_task(run_voice(raw.get("pcm", ""), raw.get("sample_rate")))
                        voice_tasks.add(task)
                        task.add_done_callback(voice_tasks.discard)
                    continue
                if raw.get("type") == "turn":
                    result = await asyncio.to_thread(
                        session.judge_turn,
                        raw.get("question", ""), raw.get("answer", ""),
                        int(raw.get("t0", 0)), int(raw.get("t1", 0)),
                    )
                    result["type"] = "turn_result"
                    await websocket.send_json(result)
                    continue
                consensus = session.process(raw)
                if session.should_emit(consensus.ts):
                    await websocket.send_json(consensus.to_dict())
        except WebSocketDisconnect:
            return

    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")
    return app
