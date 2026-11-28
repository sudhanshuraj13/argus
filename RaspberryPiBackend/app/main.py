from __future__ import annotations

import socket
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.core.config import settings
from app.routers.ai_assistant import router as ai_assistant_router
from app.routers.detect import router as detect_router
from app.routers.distance import router as distance_router
from app.routers.voice import router as voice_router
from app.services.detectors import load_models


def create_app() -> FastAPI:
    app = FastAPI(title="ARGUS Raspberry Pi Backend", version="1.0.0")

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(detect_router)
    app.include_router(distance_router)
    app.include_router(voice_router)
    app.include_router(ai_assistant_router)

    @app.on_event("startup")
    def startup_event() -> None:
        load_models()
        if settings.wake_word_enabled:
            from app.services.wake_word import wake_word_service

            wake_word_service.start()
        print("ARGUS backend started")
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.connect(("8.8.8.8", 80))
            lan_ip = sock.getsockname()[0]
            sock.close()
            print(f"Pi LAN IP: {lan_ip} (ESP32 button target: http://{lan_ip}:{settings.port}/ai/trigger/{{ocr,currency,object}})")
        except Exception:
            pass
        print(f"Object model path: {settings.object_model_path}")
        print(f"Currency model path: {settings.currency_model_path}")

    @app.on_event("shutdown")
    def shutdown_event() -> None:
        from app.services.wake_word import wake_word_service

        wake_word_service.stop()

    @app.get("/health")
    def health() -> dict[str, Any]:
        from app.services.detectors import currency_model, object_model

        return {
            "ok": True,
            "object_model_loaded": object_model is not None,
            "currency_model_loaded": currency_model is not None,
            "tts_enabled": settings.tts_enabled,
            "wake_word_enabled": settings.wake_word_enabled,
        }

    return app


app = create_app()
