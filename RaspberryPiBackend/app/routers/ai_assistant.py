from __future__ import annotations

import io
import sys
import threading
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import APIRouter, HTTPException, Request
from PIL import Image
from pydantic import BaseModel

# Add AI_Assistance_for_ARGUS directory to python path if not present
AI_ASSISTANCE_DIR = Path(__file__).resolve().parents[3] / "AI_Assistance_for_ARGUS"
if str(AI_ASSISTANCE_DIR) not in sys.path:
    sys.path.insert(0, str(AI_ASSISTANCE_DIR))

# Lazy initialization of AI Assistant modules
assistant_engine: Any | None = None
memory_manager: Any | None = None
vision_module: Any | None = None
speech_manager: Any | None = None
pipecat_runtime: Any | None = None
_trigger_lock = threading.Lock()
_cached_esp32_url: str = ""


def set_pipecat_runtime(runtime: Any | None) -> None:
    """Attach or detach the active Pipecat voice runtime for button triggers."""
    global pipecat_runtime
    pipecat_runtime = runtime

CURRENCY_LABELS = {
    "0": "coin",
    "5": "5 rupee",
    "10": "10 rupee",
    "20": "20 rupee",
    "50": "50 rupee",
    "100": "100 rupee",
    "200": "200 rupee",
    "500": "500 rupee",
}


def init_ai_assistant() -> None:
    global assistant_engine, memory_manager, vision_module, speech_manager
    if assistant_engine is not None:
        return

    try:
        from dotenv import load_dotenv

        load_dotenv(AI_ASSISTANCE_DIR / ".env")

        from assistant import AssistantEngine
        from memory import MemoryManager
        from speech import SpeechManager
        from vision import VisionModule

        memory_manager = MemoryManager()
        speech_manager = SpeechManager()
        try:
            vision_module = VisionModule()
        except Exception as e:
            print(f"[AI ROUTER] VisionModule initialization warning: {e}")
            vision_module = None

        assistant_engine = AssistantEngine(memory=memory_manager, vision=vision_module)
        print("[AI ROUTER] AI Assistance module initialized successfully")
    except Exception as e:
        print(f"[AI ROUTER] Failed to initialize AI Assistance module: {e}")


def _speak_response(text: str) -> None:
    if not text:
        return
    try:
        from app.services.voice import voice_engine

        voice_engine.speak(text)
    except Exception as e:
        print(f"[AI ROUTER] Voice playback warning: {e}")


def _capture_pil_from_glasses() -> Image.Image:
    """Grab the latest ESP32-CAM frame using VisionModule cache or direct auto-discovery."""
    global _cached_esp32_url
    init_ai_assistant()

    if vision_module is not None:
        return vision_module._capture_pil()

    import requests
    from config import ESP32_CAM_URL
    from vision import VisionModule

    if not _cached_esp32_url or not VisionModule.check_esp32(_cached_esp32_url):
        preferred = "" if not ESP32_CAM_URL or ESP32_CAM_URL.lower() == "auto" else ESP32_CAM_URL
        found = VisionModule.discover_esp32(preferred_url=preferred)
        if not found:
            raise RuntimeError("ESP32-CAM not found on network.")
        _cached_esp32_url = found

    resp = requests.get(f"{_cached_esp32_url}/capture", timeout=(3.0, 6.0))
    resp.raise_for_status()
    return Image.open(io.BytesIO(resp.content)).convert("RGB")


def _pil_to_bgr(pil_image: Image.Image) -> np.ndarray:
    rgb = np.array(pil_image.convert("RGB"))
    return rgb[:, :, ::-1].copy()


router = APIRouter(prefix="/ai", tags=["AI Assistant"])


class AIQueryPayload(BaseModel):
    query: str
    speak_response: bool = True


class AINotePayload(BaseModel):
    text: str


@router.post("/query")
async def ai_query(payload: AIQueryPayload):
    init_ai_assistant()
    if assistant_engine is None:
        raise HTTPException(
            status_code=500,
            detail="AI Assistant module not initialized. Check GROQ_API_KEY or KIMI_API_KEY in .env.",
        )

    response_text, intent, *rest = assistant_engine.process(payload.query)

    if payload.speak_response:
        _speak_response(response_text)

    return {
        "ok": True,
        "query": payload.query,
        "intent": intent,
        "response": response_text,
    }


@router.post("/scene")
async def ai_scene_description(request: Request):
    init_ai_assistant()
    if assistant_engine is None:
        raise HTTPException(
            status_code=500,
            detail="AI Assistant module not initialized. Check GROQ_API_KEY or KIMI_API_KEY in .env.",
        )

    custom_frame = None
    content_type = request.headers.get("content-type", "")
    if "image/jpeg" in content_type or "application/octet-stream" in content_type:
        body = await request.body()
        if body:
            from app.services.detectors import decode_image

            custom_frame = decode_image(body)

    if custom_frame is not None and vision_module is not None:
        description, _ = vision_module.describe_scene(frame=custom_frame)
        intent = "scene"
    else:
        description, intent, _ = assistant_engine._handle_scene("Describe my surroundings")

    _speak_response(description)

    return {
        "ok": True,
        "endpoint": "/ai/scene",
        "intent": intent,
        "description": description,
    }


@router.post("/trigger/{action}")
def trigger_glasses_button(action: str):
    """
    Hardware button trigger endpoint for the 3 momentary buttons on the glasses.
    Actions: voice | currency | object | scene | ocr
    """
    action = action.lower().strip()
    if action not in {"voice", "currency", "object", "scene", "ocr"}:
        raise HTTPException(status_code=400, detail=f"Unsupported button action: {action}")

    if not _trigger_lock.acquire(blocking=False):
        return {"ok": False, "action": action, "message": "Another button action is already running."}

    try:
        init_ai_assistant()

        if action == "voice":
            if pipecat_runtime is not None and getattr(pipecat_runtime, "is_running", False):
                pipecat_runtime.open_listen_window(duration_secs=10.0)
                return {
                    "ok": True,
                    "action": "voice",
                    "mode": "pipecat_listen_window",
                    "message": "Yes? I'm listening.",
                }

            if speech_manager is None or assistant_engine is None:
                raise HTTPException(status_code=500, detail="Voice assistant is not initialized.")

            transcript, err = speech_manager.listen()
            if err or not transcript:
                msg = "Sorry, I didn't quite catch that. Try pressing again whenever you're ready."
                _speak_response(msg)
                return {"ok": False, "action": "voice", "error": err or "No speech", "message": msg}

            response_text, intent, *rest = assistant_engine.process(transcript)
            if intent == "browser":
                from app.routers.voice import pending_queue, tasks

                task_id = str(uuid.uuid4())
                tasks[task_id] = {
                    "task_id": task_id,
                    "command": transcript,
                    "status": "pending",
                    "result": None,
                    "error": None,
                }
                pending_queue.append(task_id)
                msg = f"Queued browser command: {transcript}"
                _speak_response("Sure, I'm handling that in the browser for you now.")
                return {"ok": True, "action": "voice", "intent": "browser", "transcription": transcript, "task_id": task_id, "message": msg}

            _speak_response(response_text)
            return {"ok": True, "action": "voice", "intent": intent, "transcription": transcript, "message": response_text}

        # Visual button actions (currency, object, scene, ocr)
        try:
            pil_img = _capture_pil_from_glasses()
        except Exception as e:
            msg = "I can't reach your glasses camera right now. Please make sure it's turned on and connected."
            _speak_response(msg)
            return {"ok": False, "action": action, "error": str(e), "message": msg}

        if action == "currency":
            from app.services.detectors import analyze_currency_frame, currency_model

            message = ""
            if currency_model is not None:
                det = analyze_currency_frame(_pil_to_bgr(pil_img))
                if det.classes:
                    pretty = [CURRENCY_LABELS.get(c.strip().lower(), c) for c in det.classes]
                    message = (
                        f"You're holding a {pretty[0]} note."
                        if len(pretty) == 1
                        else "I can see these notes: " + ", ".join(pretty) + "."
                    )

            if not message and vision_module is not None:
                vlm_desc, _ = vision_module.detect_currency(frame=pil_img)
                if vlm_desc and not vlm_desc.startswith("Error occurred:"):
                    message = vlm_desc

            if not message:
                message = "I couldn't make out a currency note clearly yet. Try holding it slightly flatter in front of the glasses."

            _speak_response(message)
            return {"ok": True, "action": "currency", "message": message}

        if action == "object":
            from app.services.detectors import analyze_object_frame, object_model

            message = ""
            if object_model is not None:
                det = analyze_object_frame(_pil_to_bgr(pil_img))
                if det.classes:
                    message = "Right in front of you, I can see " + ", ".join(det.classes) + "."

            if not message and vision_module is not None:
                vlm_desc, _ = vision_module.describe_scene(frame=pil_img)
                if vlm_desc and not vlm_desc.startswith("Error occurred:"):
                    message = vlm_desc

            if not message:
                message = "Your immediate path looks clear right now."

            _speak_response(message)
            return {"ok": True, "action": "object", "message": message}

        if action == "scene":
            if vision_module is not None:
                message, _ = vision_module.describe_scene(frame=pil_img)
            else:
                from app.services.detectors import analyze_object_frame, object_model

                if object_model is not None:
                    det = analyze_object_frame(_pil_to_bgr(pil_img))
                    message = "Straight ahead of you, I see " + ", ".join(det.classes) + "." if det.classes else "Your path ahead looks clear right now."
                else:
                    message = "I'm sorry, scene vision isn't ready right now."
            _speak_response(message)
            return {"ok": True, "action": "scene", "message": message}

        # action == "ocr"
        if vision_module is not None:
            message, _ = vision_module.read_text_ocr(frame=pil_img)
        else:
            from yolo_detector import YOLODetector

            message = YOLODetector(object_model_path="", currency_model_path="").read_text(pil_img)
        _speak_response(message)
        return {"ok": True, "action": "ocr", "message": message}
    finally:
        _trigger_lock.release()


@router.post("/notes")
async def add_note(payload: AINotePayload):
    init_ai_assistant()
    if memory_manager is None:
        raise HTTPException(status_code=500, detail="MemoryManager not initialized")

    note = memory_manager.add_note(payload.text)
    return {"ok": True, "note": note, "all_notes": memory_manager.get_notes()}


@router.get("/notes")
async def get_notes():
    init_ai_assistant()
    if memory_manager is None:
        raise HTTPException(status_code=500, detail="MemoryManager not initialized")

    return {"ok": True, "notes": memory_manager.get_notes()}


@router.delete("/notes")
async def clear_notes():
    init_ai_assistant()
    if memory_manager is None:
        raise HTTPException(status_code=500, detail="MemoryManager not initialized")

    memory_manager.clear_notes()
    return {"ok": True, "message": "All notes cleared"}
