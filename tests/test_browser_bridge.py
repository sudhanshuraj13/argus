"""Unit and API integration tests for Phase 1 two-way browser bridge & confirmations."""

from __future__ import annotations

import asyncio
import pathlib
import sys
from dataclasses import replace
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
BACKEND_DIR = ROOT_DIR / "RaspberryPiBackend"
AI_DIR = ROOT_DIR / "AI_Assistance_for_ARGUS"
for p in (ROOT_DIR, BACKEND_DIR, AI_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def test_voice_bridge_progress_and_confirmation_roundtrip(monkeypatch) -> None:
    from app import main as app_main
    from app.core.config import settings
    from app.routers import voice as voice_router
    from app.services import voice as voice_svc

    monkeypatch.setenv("ARGUS_PIPECAT_ENABLED", "0")
    safe_settings = replace(settings, wake_word_enabled=False, tts_enabled=False)
    monkeypatch.setattr(app_main, "settings", safe_settings)

    spoken: list[str] = []
    monkeypatch.setattr(voice_router.voice_engine, "speak", spoken.append)
    monkeypatch.setattr(voice_svc.voice_engine, "enabled", False)

    voice_router.tasks.clear()
    voice_router.pending_queue.clear()

    app = app_main.create_app()
    with TestClient(app) as client:
        # 1. Queue browser command
        res = client.post("/voice/command", json={"command": "order toothpaste on amazon"})
        assert res.status_code == 200
        task_id = res.json()["task_id"]

        # 2. Extension claims task
        pend = client.get("/voice/pending")
        assert pend.status_code == 200
        assert pend.json()["task"]["task_id"] == task_id

        # 3. Extension posts intermediate spoken progress
        prog = client.post(
            "/voice/progress",
            json={"task_id": task_id, "step": "Searching Amazon for toothpaste.", "speak": True},
        )
        assert prog.status_code == 200
        assert "Searching Amazon for toothpaste." in spoken

        # 4. Extension requests blind-first voice confirmation before checkout
        conf_req = client.post(
            "/voice/confirm/request",
            json={
                "task_id": task_id,
                "prompt": "I found Colgate 200 grams for 110 rupees. Say yes to place the order.",
            },
        )
        assert conf_req.status_code == 200
        assert conf_req.json()["status"] == "awaiting_confirmation"
        assert "Colgate 200 grams" in spoken[-1]

        # Polling before decision returns pending decision (None)
        poll1 = client.get(f"/voice/confirm/status/{task_id}")
        assert poll1.status_code == 200
        assert poll1.json()["confirmation_approved"] is None

        # 5. User confirms by voice -> Pipecat posts decision
        dec = client.post(
            "/voice/confirm/respond",
            json={"task_id": task_id, "approved": True, "reason": "User said yes"},
        )
        assert dec.status_code == 200
        assert dec.json()["confirmation_approved"] is True
        assert dec.json()["status"] == "in_progress"

        poll2 = client.get(f"/voice/confirm/status/{task_id}")
        assert poll2.status_code == 200
        assert poll2.json()["confirmation_approved"] is True

        # 6. Extension posts final natural result
        done = client.post(
            "/voice/result",
            json={"task_id": task_id, "ok": True, "result": "Your toothpaste order is placed."},
        )
        assert done.status_code == 200
        assert spoken[-1] == "Your toothpaste order is placed."


def test_pipecat_tools_include_browser_confirmation_and_status() -> None:
    from AI_Assistance_for_ARGUS.tools import build_argus_tools
    from app.routers import voice as voice_router
    from pipecat.services.llm_service import FunctionCallParams

    voice_router.tasks.clear()
    voice_router.tasks["t-confirm"] = {
        "task_id": "t-confirm",
        "command": "send email to Rahul",
        "status": "awaiting_confirmation",
        "confirmation_prompt": "Say yes to send email to Rahul.",
        "confirmation_approved": None,
        "result": None,
        "error": None,
    }

    schemas, handlers = build_argus_tools()
    names = {s.name for s in schemas}
    assert "respond_to_browser_confirmation" in names
    assert "get_browser_task_status" in names

    captured: list[dict] = []

    async def _cb(res: object) -> None:
        captured.append(res if isinstance(res, dict) else {"result": res})

    async def run() -> None:
        params = FunctionCallParams(
            function_name="respond_to_browser_confirmation",
            tool_call_id="c1",
            arguments={"task_id": "t-confirm", "approved": True},
            llm=MagicMock(),
            pipeline_worker=MagicMock(),
            context=MagicMock(),
            result_callback=_cb,  # type: ignore[arg-type]
        )
        await handlers["respond_to_browser_confirmation"](params)

    asyncio.run(run())
    assert voice_router.tasks["t-confirm"]["confirmation_approved"] is True
    assert "confirmed" in str(captured[0]["result"]).lower()


def test_voice_websocket_pushes_queued_commands_and_accepts_results(monkeypatch) -> None:
    from app import main as app_main
    from app.core.config import settings
    from app.routers import voice as voice_router

    monkeypatch.setenv("ARGUS_PIPECAT_ENABLED", "0")
    safe_settings = replace(settings, wake_word_enabled=False, tts_enabled=False)
    monkeypatch.setattr(app_main, "settings", safe_settings)

    voice_router.tasks.clear()
    voice_router.pending_queue.clear()

    with TestClient(app_main.app) as client:
        with client.websocket_connect("/voice/ws") as ws:
            ws.send_json({"type": "ping"})
            pong = ws.receive_json()
            assert pong["type"] == "pong"

            resp = client.post("/voice/command", json={"command": "open YouTube"})
            assert resp.status_code == 200
            task_id = resp.json()["task_id"]

            pushed = ws.receive_json()
            assert pushed["type"] == "task"
            assert pushed["task"]["task_id"] == task_id
            assert pushed["task"]["command"] == "open YouTube"

            ws.send_json({"type": "result", "task_id": task_id, "ok": True, "result": "Opened YouTube."})

        status_resp = client.get(f"/voice/status/{task_id}")
        assert status_resp.status_code == 200
        assert status_resp.json()["status"] == "completed"
        assert status_resp.json()["result"] == "Opened YouTube."
