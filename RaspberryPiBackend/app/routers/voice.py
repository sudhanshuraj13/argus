import asyncio
import collections
import uuid
from typing import Any

from fastapi import APIRouter, HTTPException, Request, WebSocket, WebSocketDisconnect

from app.core.models import (
    VoiceCommandPayload,
    VoiceConfirmDecisionPayload,
    VoiceConfirmRequestPayload,
    VoiceProgressPayload,
    VoiceResultPayload,
    VoiceTaskResponse,
)
from app.services.stt import stt_service
from app.services.voice import voice_engine

router = APIRouter()

# In-memory store for voice agent tasks
tasks: dict[str, dict[str, Any]] = {}
pending_queue: collections.deque[str] = collections.deque()
ws_clients: set[WebSocket] = set()


async def _push_task_to_ws(task_data: dict[str, Any]) -> bool:
    if not ws_clients:
        return False
    dead: list[WebSocket] = []
    delivered = False
    for ws in list(ws_clients):
        try:
            await ws.send_json({"type": "task", "task": task_data})
            delivered = True
        except Exception:
            dead.append(ws)
    for ws in dead:
        ws_clients.discard(ws)
    if delivered:
        task_data["status"] = "in_progress"
    return delivered


def enqueue_browser_command(command: str) -> dict[str, Any]:
    task_id = str(uuid.uuid4())
    task_data: dict[str, Any] = {
        "task_id": task_id,
        "command": command,
        "status": "pending",
        "result": None,
        "error": None,
    }
    tasks[task_id] = task_data
    pending_queue.append(task_id)

    try:
        loop = asyncio.get_running_loop()
        if ws_clients:
            async def _dispatch():
                delivered = await _push_task_to_ws(task_data)
                if delivered and task_id in pending_queue:
                    try:
                        pending_queue.remove(task_id)
                    except ValueError:
                        pass
            loop.create_task(_dispatch())
    except RuntimeError:
        pass

    return task_data


@router.post("/voice/transcribe")
async def transcribe_voice(request: Request):
    """
    Accepts raw audio WAV bytes from PC microphone client or ESP32 glasses.
    Transcribes with Groq Whisper, routes through the LangGraph Multi-Agent Supervisor:
    - If LangGraph classifies as 'browser' -> Queued to /voice/pending for Chrome Extension
    - All other intents ('scene', 'currency', 'ocr', 'object', 'note', 'time', 'date', 'general')
      are executed by their respective LangGraph subagents and spoken aloud via TTS.
    """
    audio_bytes = await request.body()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Empty audio payload received")

    # 1. Transcribe via Groq Whisper STT
    transcription = stt_service.transcribe(audio_bytes)
    if not transcription:
        return {
            "ok": False,
            "transcription": "",
            "error": "No speech recognized or STT service unavailable"
        }

    # 2. Unified LangGraph Multi-Agent Processing
    try:
        from app.routers.ai_assistant import assistant_engine, init_ai_assistant
        init_ai_assistant()
        from app.routers.ai_assistant import assistant_engine as engine

        if engine is not None:
            response_text, intent, *rest = engine.process(transcription)

            # If LangGraph classified as browser command, queue for Chrome Extension
            if intent == "browser":
                task_id = str(uuid.uuid4())
                task_data = {
                    "task_id": task_id,
                    "command": transcription,
                    "status": "pending",
                    "result": None,
                    "error": None,
                }
                tasks[task_id] = task_data
                pending_queue.append(task_id)

                print(f"[VOICE ROUTER] LangGraph routed browser task [{task_id}]: {transcription}")
                return {
                    "ok": True,
                    "intent": "browser",
                    "transcription": transcription,
                    "task_id": task_id,
                    "status": "pending",
                    "message": "Command enqueued for Voice Agent Chrome extension",
                }

            # All other subagents (scene, currency, ocr, object, note, time, date, general)
            try:
                voice_engine.speak(response_text)
            except Exception as e:
                print(f"[VOICE ROUTER] TTS playback warning: {e}")

            return {
                "ok": True,
                "intent": intent,
                "transcription": transcription,
                "response": response_text,
            }

    except Exception as e:
        print(f"[VOICE ROUTER] LangGraph supervisor routing error: {e}")

    return {
        "ok": True,
        "intent": "general",
        "transcription": transcription,
        "response": "Understood.",
    }


@router.post("/voice/command", response_model=VoiceTaskResponse)
async def submit_voice_command(payload: VoiceCommandPayload):
    task_data = enqueue_browser_command(payload.command)
    task_id = task_data["task_id"]
    if ws_clients:
        delivered = await _push_task_to_ws(task_data)
        if delivered and task_id in pending_queue:
            try:
                pending_queue.remove(task_id)
            except ValueError:
                pass

    print(f"[VOICE ROUTER] Queued new command [{task_id}]: {payload.command}")
    return VoiceTaskResponse(
        ok=True,
        task_id=task_id,
        status=task_data["status"],
        command=payload.command,
        message="Command enqueued for Voice Agent Chrome extension",
    )


@router.get("/voice/pending")
async def get_pending_command():
    if not pending_queue:
        return {"ok": True, "task": None}

    task_id = pending_queue.popleft()
    task = tasks.get(task_id)
    if task:
        task["status"] = "in_progress"
        return {"ok": True, "task": task}
    return {"ok": True, "task": None}


@router.post("/voice/progress")
async def post_voice_progress(payload: VoiceProgressPayload):
    task = tasks.get(payload.task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Task ID not found")

    task.setdefault("steps", []).append(payload.step)
    task["latest_step"] = payload.step
    if payload.speak:
        voice_engine.speak(payload.step)
    return {"ok": True, "task_id": payload.task_id, "step": payload.step}


@router.post("/voice/confirm/request")
async def request_voice_confirmation(payload: VoiceConfirmRequestPayload):
    task = tasks.get(payload.task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Task ID not found")

    task["status"] = "awaiting_confirmation"
    task["confirmation_prompt"] = payload.prompt
    task["confirmation_approved"] = None
    if payload.action_summary:
        task["action_summary"] = payload.action_summary

    voice_engine.speak(payload.prompt)
    return {
        "ok": True,
        "task_id": payload.task_id,
        "status": task["status"],
        "prompt": payload.prompt,
    }


@router.post("/voice/confirm/respond")
async def respond_voice_confirmation(payload: VoiceConfirmDecisionPayload):
    task = tasks.get(payload.task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Task ID not found")

    task["confirmation_approved"] = payload.approved
    task["confirmation_reason"] = payload.reason
    task["status"] = "in_progress" if payload.approved else "cancelled"
    return {
        "ok": True,
        "task_id": payload.task_id,
        "status": task["status"],
        "confirmation_approved": task["confirmation_approved"],
    }


@router.get("/voice/confirm/status/{task_id}")
async def get_confirmation_status(task_id: str):
    task = tasks.get(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Task ID not found")

    return {
        "ok": True,
        "task_id": task_id,
        "status": task["status"],
        "confirmation_prompt": task.get("confirmation_prompt"),
        "confirmation_approved": task.get("confirmation_approved"),
    }


@router.post("/voice/result")
async def submit_voice_result(payload: VoiceResultPayload):
    task = tasks.get(payload.task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Task ID not found")

    if payload.ok:
        task["status"] = "completed"
        task["result"] = payload.result or "Done."
        task["error"] = None
        spoken_text = task["result"]
    else:
        task["status"] = "failed"
        task["error"] = payload.error or "Unknown error during execution"
        spoken_text = f"Sorry, I couldn't finish that: {task['error']}"

    voice_engine.speak(spoken_text)

    print(f"[VOICE ROUTER] Task [{payload.task_id}] finished: {task['status']}")
    return {"ok": True, "task": task}


@router.get("/voice/status/{task_id}", response_model=VoiceTaskResponse)
async def get_task_status(task_id: str):
    task = tasks.get(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Task ID not found")

    return VoiceTaskResponse(
        ok=True,
        task_id=task["task_id"],
        status=task["status"],
        command=task["command"],
        result=task["result"],
        error=task["error"],
    )


@router.websocket("/voice/ws")
async def voice_websocket(websocket: WebSocket):
    await websocket.accept()
    ws_clients.add(websocket)
    try:
        while pending_queue:
            next_id = pending_queue.popleft()
            next_task = tasks.get(next_id)
            if next_task:
                next_task["status"] = "in_progress"
                await websocket.send_json({"type": "task", "task": next_task})

        while True:
            payload = await websocket.receive_json()
            msg_type = payload.get("type")
            if msg_type == "ping":
                await websocket.send_json({"type": "pong"})
            elif msg_type == "progress":
                task = tasks.get(payload.get("task_id", ""))
                if task and payload.get("step"):
                    task.setdefault("steps", []).append(payload["step"])
                    task["latest_step"] = payload["step"]
                    if payload.get("speak"):
                        voice_engine.speak(payload["step"])
            elif msg_type == "result":
                task = tasks.get(payload.get("task_id", ""))
                if task:
                    ok = payload.get("ok", True)
                    if ok:
                        task["status"] = "completed"
                        task["result"] = payload.get("result") or "Done."
                        task["error"] = None
                        voice_engine.speak(task["result"])
                    else:
                        task["status"] = "failed"
                        task["error"] = payload.get("error") or "Unknown error"
                        voice_engine.speak(f"Sorry, I couldn't finish that: {task['error']}")
    except WebSocketDisconnect:
        pass
    finally:
        ws_clients.discard(websocket)
