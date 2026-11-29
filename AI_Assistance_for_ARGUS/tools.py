"""Blind-first specialist tools and shared LiDAR WorldState for Pipecat tool calling."""

from __future__ import annotations

import asyncio
import datetime
import threading
import time
import uuid
from typing import Any, Callable

from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.services.llm_service import FunctionCallParams


class WorldState:
    """Thread-safe shared sensor state bridging ESP32 LiDAR and vision tools."""

    def __init__(self, clock: Callable[[], float] | None = None) -> None:
        self._lock = threading.Lock()
        self._clock = clock or time.monotonic
        self._distance_cm: float | None = None
        self._obstacle_detected: bool = False
        self._updated_at: float = 0.0

    @property
    def distance_cm(self) -> float | None:
        with self._lock:
            return self._distance_cm

    @property
    def obstacle_detected(self) -> bool:
        with self._lock:
            return self._obstacle_detected

    def update_distance(self, distance_cm: float, obstacle_detected: bool) -> None:
        """Record the latest ultrasonic/LiDAR distance reading."""
        with self._lock:
            self._distance_cm = float(distance_cm)
            self._obstacle_detected = bool(obstacle_detected)
            self._updated_at = self._clock()

    def is_fresh(self, max_age_secs: float = 5.0) -> bool:
        """Return True if a distance reading arrived within `max_age_secs`."""
        with self._lock:
            if self._distance_cm is None or self._updated_at <= 0.0:
                return False
            return (self._clock() - self._updated_at) <= max_age_secs

    def summary_text(self, max_age_secs: float = 5.0) -> str:
        """Format current sensor state as natural spoken context for the user."""
        with self._lock:
            if self._distance_cm is None or (self._clock() - self._updated_at) > max_age_secs:
                return "No recent obstacle sensor reading is available right now."
            dist_cm = int(round(self._distance_cm))
            if self._obstacle_detected:
                return f"Obstacle detected straight ahead at about {dist_cm} centimeters."
            return f"Path straight ahead looks clear for at least {dist_cm} centimeters."


def _get_shared_world_state() -> WorldState:
    import sys

    for mod_name in ("tools", "AI_Assistance_for_ARGUS.tools"):
        mod = sys.modules.get(mod_name)
        if mod is not None and hasattr(mod, "world_state"):
            return mod.world_state  # type: ignore[return-value]
    return WorldState()


world_state = _get_shared_world_state()


def _default_browser_callback(command: str) -> str:
    """Queue a Chrome Voice Agent task and push over WebSocket if connected."""
    from app.routers.voice import enqueue_browser_command

    enqueue_browser_command(command)
    return f"Queued browser command: {command}"


def _capture_bgr_safe(vision: Any | None) -> Any | None:
    """Grab BGR frame for local YOLO detectors without raising on transient misses."""
    if vision is not None and hasattr(vision, "capture_frame"):
        return vision.capture_frame()
    return None


def build_argus_tools(
    vision: Any | None = None,
    memory: Any | None = None,
    local_detector: Any | None = None,
    world_state: WorldState | None = None,
    browser_callback: Callable[[str], str] | None = None,
) -> tuple[list[FunctionSchema], dict[str, Callable[[FunctionCallParams], Any]]]:
    """Create Pipecat FunctionSchemas and async handlers for ARGUS specialists."""
    ws = world_state or globals()["world_state"]
    queue_browser = browser_callback or _default_browser_callback

    def _get_memory() -> Any:
        nonlocal memory
        if memory is None:
            from memory import MemoryManager

            memory = MemoryManager()
        return memory

    def _get_detector() -> Any:
        nonlocal local_detector
        if local_detector is None:
            from yolo_detector import YOLODetector

            local_detector = YOLODetector()
        return local_detector

    async def describe_surroundings(params: FunctionCallParams) -> None:
        def _run() -> str:
            text = ""
            if vision is not None:
                desc, _ = vision.describe_scene()
                if desc and not desc.startswith("Error occurred:"):
                    text = desc
            if not text:
                try:
                    frame = _capture_bgr_safe(vision)
                    det = _get_detector()
                    if frame is not None:
                        text = det.detect_objects(frame)
                except Exception as exc:
                    text = f"I could not inspect the surroundings right now ({exc})."
            if not text:
                text = "Your glasses camera is not reachable right now."
            if ws.is_fresh():
                text = f"{text.rstrip()} {ws.summary_text()}"
            return text

        await params.result_callback({"result": await asyncio.to_thread(_run)})

    async def read_visible_text(params: FunctionCallParams) -> None:
        def _run() -> str:
            if vision is not None:
                text, _ = vision.read_text_ocr()
                if text and not text.startswith("Error occurred:"):
                    return text
            try:
                frame = _capture_bgr_safe(vision)
                if frame is not None:
                    return str(_get_detector().read_text(frame))
            except Exception as exc:
                return f"I could not read text right now ({exc})."
            return "I could not capture an image to read any text right now."

        await params.result_callback({"result": await asyncio.to_thread(_run)})

    async def identify_currency(params: FunctionCallParams) -> None:
        def _run() -> str:
            if vision is not None:
                text, _ = vision.detect_currency()
                if text and not text.startswith("Error occurred:"):
                    return text
            try:
                frame = _capture_bgr_safe(vision)
                if frame is not None:
                    return str(_get_detector().detect_currency(frame))
            except Exception as exc:
                return f"I could not check currency right now ({exc})."
            return "I could not capture a clear view of the currency note."

        await params.result_callback({"result": await asyncio.to_thread(_run)})

    async def detect_objects_ahead(params: FunctionCallParams) -> None:
        def _run() -> str:
            try:
                frame = _capture_bgr_safe(vision)
                if frame is not None:
                    return str(_get_detector().detect_objects(frame))
            except Exception as exc:
                return f"Local object detection is unavailable right now ({exc})."
            if vision is not None:
                desc, _ = vision.describe_scene()
                return desc
            return "Camera frame unavailable for object detection."

        await params.result_callback({"result": await asyncio.to_thread(_run)})

    async def get_obstacle_distance(params: FunctionCallParams) -> None:
        await params.result_callback({"result": ws.summary_text()})

    async def manage_notes(params: FunctionCallParams) -> None:
        action = str(params.arguments.get("action", "list")).strip().lower()
        text = str(params.arguments.get("text", "")).strip()

        def _run() -> str:
            mem = _get_memory()
            if action == "add" and text:
                saved = mem.add_note(text)
                return f"Saved your note: {saved}"
            if action == "clear":
                mem.clear_notes()
                return "All saved notes have been cleared."
            notes = mem.get_notes()
            if not notes:
                return "You do not have any saved notes yet."
            return "Your saved notes are: " + "; ".join(str(n) for n in notes)

        await params.result_callback({"result": await asyncio.to_thread(_run)})

    async def run_browser_command(params: FunctionCallParams) -> None:
        command = str(params.arguments.get("command", "")).strip()
        if not command:
            await params.result_callback({"result": "Please tell me what website or search you want me to open."})
            return
        res = await asyncio.to_thread(queue_browser, command)
        await params.result_callback({"result": res})

    async def get_current_time_and_date(params: FunctionCallParams) -> None:
        now = datetime.datetime.now()
        spoken = now.strftime("It is %I:%M %p on %A, %B %d, %Y.")
        await params.result_callback({"result": spoken})

    async def respond_to_browser_confirmation(params: FunctionCallParams) -> None:
        approved = bool(params.arguments.get("approved", False))
        task_id = str(params.arguments.get("task_id", "")).strip()

        def _run() -> str:
            from app.routers.voice import tasks

            target = tasks.get(task_id) if task_id else None
            if target is None:
                for t in reversed(list(tasks.values())):
                    if t.get("status") == "awaiting_confirmation":
                        target = t
                        break
            if target is None:
                return "There is no pending browser confirmation right now."
            target["confirmation_approved"] = approved
            target["status"] = "in_progress" if approved else "cancelled"
            return (
                f"Confirmed. Continuing browser task: {target.get('command', '')}."
                if approved
                else f"Cancelled browser task: {target.get('command', '')}."
            )

        await params.result_callback({"result": await asyncio.to_thread(_run)})

    async def get_browser_task_status(params: FunctionCallParams) -> None:
        task_id = str(params.arguments.get("task_id", "")).strip()

        def _run() -> str:
            from app.routers.voice import tasks

            target = tasks.get(task_id) if task_id else (list(tasks.values())[-1] if tasks else None)
            if target is None:
                return "No browser task has been run yet."
            status = target.get("status", "unknown")
            if status == "completed":
                return str(target.get("result") or "The browser task is finished.")
            if status == "failed":
                return f"The browser task failed: {target.get('error', 'unknown error')}."
            if status == "awaiting_confirmation":
                return str(target.get("confirmation_prompt") or "Waiting for your yes or no confirmation.")
            return f"Browser task status is {status}: {target.get('latest_step') or target.get('command', '')}"

        await params.result_callback({"result": await asyncio.to_thread(_run)})

    schemas = [
        FunctionSchema(
            name="describe_surroundings",
            description="Capture a frame from the smart glasses camera and describe hazards, obstacles, people, and surroundings for a blind user.",
            properties={},
            required=[],
        ),
        FunctionSchema(
            name="read_visible_text",
            description="Read printed text, signs, labels, menus, or medicine bottles in front of the smart glasses.",
            properties={},
            required=[],
        ),
        FunctionSchema(
            name="identify_currency",
            description="Identify Indian rupee banknotes or coins held in front of the smart glasses camera.",
            properties={},
            required=[],
        ),
        FunctionSchema(
            name="detect_objects_ahead",
            description="Run fast edge object detection on the camera view to list nearby objects.",
            properties={},
            required=[],
        ),
        FunctionSchema(
            name="get_obstacle_distance",
            description="Check the live ultrasonic/LiDAR distance reading straight ahead.",
            properties={},
            required=[],
        ),
        FunctionSchema(
            name="manage_notes",
            description="Add a voice note, list saved notes, or clear saved notes for the user.",
            properties={
                "action": {
                    "type": "string",
                    "enum": ["add", "list", "clear"],
                    "description": "Whether to add, list, or clear notes.",
                },
                "text": {
                    "type": "string",
                    "description": "Note text to save when action is 'add'.",
                },
            },
            required=["action"],
        ),
        FunctionSchema(
            name="run_browser_command",
            description="Send a Chrome browser command to the user's connected PC Chrome extension: open websites, play music/videos on YouTube, search/order on Amazon or Flipkart, compose/send Gmail, or read/summarize what is currently on the user's browser screen/page.",
            properties={
                "command": {
                    "type": "string",
                    "description": "Natural browser instruction such as 'play Daddy Cool on YouTube', 'order Colgate toothpaste on Amazon', or 'read this page'.",
                }
            },
            required=["command"],
        ),
        FunctionSchema(
            name="get_current_time_and_date",
            description="Get the current local time, day of week, and date.",
            properties={},
            required=[],
        ),
        FunctionSchema(
            name="respond_to_browser_confirmation",
            description="Approve or cancel a sensitive browser action (such as checkout, purchase, or sending an email) after the user says yes or no.",
            properties={
                "approved": {
                    "type": "boolean",
                    "description": "True if the user confirmed/approved, False to cancel.",
                },
                "task_id": {
                    "type": "string",
                    "description": "Optional browser task_id; omit to answer the most recent awaiting confirmation.",
                },
            },
            required=["approved"],
        ),
        FunctionSchema(
            name="get_browser_task_status",
            description="Check the current status or result of the latest Chrome Voice Agent browser task.",
            properties={
                "task_id": {
                    "type": "string",
                    "description": "Optional browser task_id; omit for latest task.",
                }
            },
            required=[],
        ),
    ]

    handlers = {
        "describe_surroundings": describe_surroundings,
        "read_visible_text": read_visible_text,
        "identify_currency": identify_currency,
        "detect_objects_ahead": detect_objects_ahead,
        "get_obstacle_distance": get_obstacle_distance,
        "manage_notes": manage_notes,
        "run_browser_command": run_browser_command,
        "get_current_time_and_date": get_current_time_and_date,
        "respond_to_browser_confirmation": respond_to_browser_confirmation,
        "get_browser_task_status": get_browser_task_status,
    }
    return schemas, handlers
