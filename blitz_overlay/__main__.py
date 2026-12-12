"""`python -m blitz_overlay` / `blitz-overlay` — start engine + browser host (one command)."""
from __future__ import annotations

import argparse
import threading
import webbrowser

import uvicorn

from blitz_overlay.config import OverlayConfig
from blitz_overlay.server import create_app


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="blitz-overlay", description="Blitz Live Consensus Overlay")
    parser.add_argument("--fetch-models", action="store_true",
                        help="download + verify the face-emotion model into models/ for offline use, then exit")
    args = parser.parse_args(argv)
    config = OverlayConfig.from_env()
    if args.fetch_models:
        from blitz_overlay.models import fetch_face_model
        path = fetch_face_model(config.models_dir, config.face_emotion_model_url)
        print(f"  Face-emotion model ready: {path}")
        return
    app = create_app(config)
    url = f"http://{config.host}:{config.port}/"
    print("\n  Blitz Live Consensus Overlay")
    print(f"  → open {url} and allow camera access")
    print("  Raw video never leaves your device; only feature vectors reach the engine.\n")
    if config.open_browser:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host=config.host, port=config.port, log_level="warning")


if __name__ == "__main__":
    main()
