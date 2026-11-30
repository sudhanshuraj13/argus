"""Unit and FastAPI integration tests for Phase 3 specialist tools, WorldState, and ESP32 triggers."""

from __future__ import annotations

import asyncio
import pathlib
import sys
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
BACKEND_DIR = ROOT_DIR / "RaspberryPiBackend"
AI_DIR = ROOT_DIR / "AI_Assistance_for_ARGUS"
for p in (ROOT_DIR, BACKEND_DIR, AI_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def test_world_state_tracks_lidar_distance_and_freshness() -> None:
    from AI_Assistance_for_ARGUS.tools import WorldState

    now = [1000.0]
    ws = WorldState(clock=lambda: now[0])
    assert ws.is_fresh() is False
    assert "no recent" in ws.summary_text().lower()

    ws.update_distance(42.5, obstacle_detected=True)
    assert ws.distance_cm == 42.5
    assert ws.obstacle_detected is True
    assert ws.is_fresh(max_age_secs=5.0) is True
    summary = ws.summary_text(max_age_secs=5.0)
    assert "42" in summary or "43" in summary
    assert "obstacle" in summary.lower()

    now[0] = 1010.0
    assert ws.is_fresh(max_age_secs=5.0) is False


def test_argus_specialist_tools_execute_with_dependencies() -> None:
    from AI_Assistance_for_ARGUS.tools import WorldState, build_argus_tools
    from pipecat.services.llm_service import FunctionCallParams

    ws = WorldState()
    ws.update_distance(55.0, obstacle_detected=True)

    fake_vision = MagicMock()
    fake_vision.describe_scene.return_value = ("There is a wooden table slightly to your right.", 0.2)
    fake_vision.read_text_ocr.return_value = ("Exit sign straight ahead.", 0.1)
    fake_vision.detect_currency.return_value = ("This looks like a 100 rupee note.", 0.2)

    fake_memory = MagicMock()
    fake_memory.add_note.return_value = "buy milk"
    fake_memory.get_notes.return_value = ["buy milk"]

    browser_cmds: list[str] = []

    def queue_browser(cmd: str) -> str:
        browser_cmds.append(cmd)
        return f"Queued browser task: {cmd}"

    schemas, handlers = build_argus_tools(
        vision=fake_vision,
        memory=fake_memory,
        world_state=ws,
        browser_callback=queue_browser,
    )

    schema_names = {s.name for s in schemas}
    assert {
        "describe_surroundings",
        "read_visible_text",
        "identify_currency",
        "detect_objects_ahead",
        "get_obstacle_distance",
        "manage_notes",
        "run_browser_command",
        "get_current_time_and_date",
    }.issubset(schema_names)

    results: dict[str, str] = {}

    async def invoke(tool_name: str, args: dict) -> None:
        captured: list[dict] = []

        async def _cb(res: object) -> None:
            captured.append(res if isinstance(res, dict) else {"result": res})

        params = FunctionCallParams(
            function_name=tool_name,
            tool_call_id=f"call_{tool_name}",
            arguments=args,
            llm=MagicMock(),
            pipeline_worker=MagicMock(),
            context=MagicMock(),
            result_callback=_cb,  # type: ignore[arg-type]
        )
        await handlers[tool_name](params)
        results[tool_name] = str(captured[0].get("result", captured[0]))

    async def run_all() -> None:
        await invoke("describe_surroundings", {})
        await invoke("read_visible_text", {})
        await invoke("identify_currency", {})
        await invoke("get_obstacle_distance", {})
        await invoke("manage_notes", {"action": "add", "text": "buy milk"})
        await invoke("run_browser_command", {"command": "open youtube"})
        await invoke("get_current_time_and_date", {})

    asyncio.run(run_all())

    assert "wooden table" in results["describe_surroundings"]
    assert "55 cm" in results["describe_surroundings"] or "55" in results["describe_surroundings"]
    assert "Exit sign" in results["read_visible_text"]
    assert "100 rupee" in results["identify_currency"]
    assert "55" in results["get_obstacle_distance"]
    assert "buy milk" in results["manage_notes"]
    assert browser_cmds == ["open youtube"]
    assert results["get_current_time_and_date"].strip() != ""


def test_fastapi_distance_and_voice_trigger_wire_world_state_and_pipecat(monkeypatch) -> None:
    from dataclasses import replace
    from AI_Assistance_for_ARGUS.tools import world_state
    from app import main as app_main
    from app.core.config import settings
    from app.routers import ai_assistant, distance as distance_router
    from app.services import pipecat_agent, voice as voice_svc

    monkeypatch.setenv("ARGUS_PIPECAT_ENABLED", "0")
    safe_settings = replace(settings, wake_word_enabled=False, tts_enabled=False)
    monkeypatch.setattr(app_main, "settings", safe_settings)
    monkeypatch.setattr(distance_router, "settings", safe_settings)
    monkeypatch.setattr(voice_svc.voice_engine, "enabled", False)

    app = app_main.create_app()
    with TestClient(app) as client:
        # 1. /health exposes pipecat_active field cleanly
        h = client.get("/health")
        assert h.status_code == 200
        body = h.json()
        assert body["ok"] is True
        assert "pipecat_active" in body

        # 2. /distance updates shared WorldState live
        d = client.post("/distance", json={"distance": 38.0})
        assert d.status_code == 200
        assert world_state.distance_cm == 38.0
        assert world_state.obstacle_detected is True

        # 3. /ai/trigger/voice delegates to active PipecatVoiceRuntime when running
        fake_runtime = MagicMock()
        fake_runtime.is_running = True
        prev_runtime = getattr(ai_assistant, "pipecat_runtime", None)
        ai_assistant.set_pipecat_runtime(fake_runtime)
        ai_assistant.assistant_engine = MagicMock()
        try:
            res = client.post("/ai/trigger/voice")
            assert res.status_code == 200
            data = res.json()
            assert data["ok"] is True
            assert data["mode"] == "pipecat_listen_window"
            fake_runtime.open_listen_window.assert_called_once()
        finally:
            ai_assistant.set_pipecat_runtime(prev_runtime)
            ai_assistant.assistant_engine = None
    _ = pipecat_agent


def test_serial_camera_protocol_parses_agjp_frame() -> None:
    import io
    import struct
    from vision import SERIAL_CAM_MAGIC, _read_serial_jpeg_frame

    fake_jpeg = b"\xff\xd8\xff\xe0" + b"JFIF_PAYLOAD_" * 12 + b"\xff\xd9"
    # Simulate stray boot log bytes before AGJP header + length + JPEG
    stream = io.BytesIO(b"boot ok\n" + SERIAL_CAM_MAGIC + struct.pack("<I", len(fake_jpeg)) + fake_jpeg)
    written: list[bytes] = []

    class _FakeSerial:
        def reset_input_buffer(self) -> None:
            pass

        def write(self, data: bytes) -> int:
            written.append(data)
            return len(data)

        def flush(self) -> None:
            pass

        def read(self, n: int = 1) -> bytes:
            return stream.read(n)

    decoded = _read_serial_jpeg_frame(_FakeSerial(), timeout_s=1.0)
    assert written == [b"CAPTURE\n"]
    assert decoded == fake_jpeg
