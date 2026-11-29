from __future__ import annotations

from contextlib import asynccontextmanager
import os
import socket
import threading
import time
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.core.config import settings
from app.routers import ai_assistant
from app.routers.ai_assistant import router as ai_assistant_router
from app.routers.detect import router as detect_router
from app.routers.distance import router as distance_router
from app.routers.voice import router as voice_router
from app.services.detectors import load_models
from app.services.voice import voice_engine


@asynccontextmanager
async def _lifespan(app: FastAPI):
    boot_t0 = time.monotonic()

    def _bg_load_models() -> None:
        t_yolo = time.monotonic()
        try:
            load_models()
            print(f"[BOOT] Local YOLO/currency models ready in {time.monotonic() - t_yolo:.2f}s")
        except Exception as exc:
            print(f"[BOOT] Background model load skipped: {exc}")

    # Load YOLO/currency models in background so Pipecat wake-word starts immediately
    threading.Thread(target=_bg_load_models, daemon=True, name="argus-model-loader").start()

    pipecat_enabled = os.getenv("ARGUS_PIPECAT_ENABLED", "1").strip().lower() not in {
        "0",
        "false",
        "off",
    }
    if settings.wake_word_enabled and pipecat_enabled:
        try:
            t_ai = time.monotonic()
            from tools import build_argus_tools
            from app.services.pipecat_agent import PipecatVoiceRuntime

            ai_assistant.init_ai_assistant()
            print(f"[BOOT] AI assistant initialized in {time.monotonic() - t_ai:.2f}s")
            schemas, handlers = build_argus_tools(
                vision=ai_assistant.vision_module,
                memory=ai_assistant.memory_manager,
            )
            runtime = PipecatVoiceRuntime(tools=schemas, tool_handlers=handlers)

            def _detach_pipecat() -> None:
                voice_engine.set_pipeline_speaker(None)
                ai_assistant.set_pipecat_runtime(None)
                app.state.pipecat_runtime = None

            app.state.pipecat_runtime = runtime
            ai_assistant.set_pipecat_runtime(runtime)
            voice_engine.set_pipeline_speaker(runtime.speak_text_threadsafe)
            runtime.start_background(on_exit=_detach_pipecat)
        except Exception as exc:
            print(f"[PIPECAT] Startup skipped cleanly: {exc}")

    print(f"ARGUS backend started in {time.monotonic() - boot_t0:.2f}s")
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

    try:
        yield
    finally:
        runtime = getattr(app.state, "pipecat_runtime", None)
        if runtime is not None:
            voice_engine.set_pipeline_speaker(None)
            ai_assistant.set_pipecat_runtime(None)
            runtime.stop_background()
            app.state.pipecat_runtime = None


def create_app() -> FastAPI:
    app = FastAPI(title="ARGUS Raspberry Pi Backend", version="1.0.0", lifespan=_lifespan)
    app.state.pipecat_runtime = None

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

    @app.get("/health")
    def health() -> dict[str, Any]:
        from app.services.detectors import currency_model, object_model

        runtime = ai_assistant.pipecat_runtime or getattr(app.state, "pipecat_runtime", None)
        wake_gate = getattr(runtime, "wake_gate", None) if runtime is not None else None
        return {
            "ok": True,
            "object_model_loaded": object_model is not None,
            "currency_model_loaded": currency_model is not None,
            "tts_enabled": settings.tts_enabled,
            "wake_word_enabled": settings.wake_word_enabled,
            "pipecat_active": bool(runtime and getattr(runtime, "is_running", False)),
            "wake_gate": wake_gate.debug_state() if wake_gate is not None and hasattr(wake_gate, "debug_state") else None,
        }

    return app


app = create_app()
