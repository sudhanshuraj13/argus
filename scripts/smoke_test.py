"""Lightweight smoke tests for ARGUS Raspberry Pi Backend & AI Assistant."""

from __future__ import annotations

import os
import py_compile
import sys
from pathlib import Path
from unittest.mock import MagicMock

ROOT_DIR = Path(__file__).resolve().parent.parent
AI_DIR = ROOT_DIR / "AI_Assistance_for_ARGUS"
BACKEND_DIR = ROOT_DIR / "RaspberryPiBackend"


def check_syntax() -> None:
    py_files = [
        p
        for folder in (AI_DIR, BACKEND_DIR)
        for p in folder.rglob("*.py")
        if "__pycache__" not in p.parts
    ]
    for path in py_files:
        py_compile.compile(str(path), doraise=True)
    print(f"[PASS] Compiled {len(py_files)} Python files cleanly")


def check_backend_app() -> None:
    os.environ["LOAD_LOCAL_MODELS"] = "0"
    os.environ["TTS_ENABLED"] = "0"
    os.environ["WAKE_WORD_ENABLED"] = "0"
    sys.path.insert(0, str(BACKEND_DIR))

    from fastapi.testclient import TestClient
    from app.core.config import settings
    from app.main import create_app

    assert settings.object_model_path.exists(), f"Missing {settings.object_model_path}"
    assert settings.currency_model_path.exists(), f"Missing {settings.currency_model_path}"

    app = create_app()
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200 and health.json()["ok"] is True

        dist = client.post("/distance", json={"distance": 45.0})
        assert dist.status_code == 200 and dist.json()["obstacle_detected"] is True

        pending = client.get("/voice/pending")
        assert pending.status_code == 200 and pending.json()["ok"] is True

        bad_trigger = client.post("/ai/trigger/invalid")
        assert bad_trigger.status_code == 400

    from unittest.mock import patch
    from PIL import Image
    import app.routers.ai_assistant as ai_router

    dummy_img = Image.new("RGB", (64, 64), (100, 100, 100))
    with TestClient(app) as client, patch.object(
        ai_router, "_capture_pil_from_glasses", return_value=dummy_img
    ):
        obj_res = client.post("/ai/trigger/object")
        assert obj_res.status_code == 200 and obj_res.json()["ok"] is True

        curr_res = client.post("/ai/trigger/currency")
        assert curr_res.status_code == 200 and curr_res.json()["ok"] is True

    print("[PASS] Backend config, /health, /distance, /voice/pending, and /ai/trigger verified")


def check_assistant_offline_fallback() -> None:
    sys.path.insert(0, str(AI_DIR))
    from assistant import AssistantEngine
    from memory import MemoryManager

    mem = MemoryManager(notes_file=str(AI_DIR / "argus_notes.json"))
    vision = MagicMock()
    vision.detect_objects.side_effect = RuntimeError("offline")
    vision.detect_currency.side_effect = RuntimeError("offline")
    vision.read_text_ocr.side_effect = RuntimeError("offline")
    vision._capture_pil.return_value = MagicMock()

    engine = AssistantEngine(memory=mem, vision=vision)
    detector = MagicMock()
    detector.object_model = object()
    detector.currency_model = object()
    detector.detect_objects.return_value = "Directly ahead: chair."
    detector.detect_currency.return_value = "You are holding a 100 rupee note."
    detector.read_text.return_value = "Text reads: EXIT"
    engine._local_detector = detector

    obj_resp, obj_intent, _ = engine._handle_object("what is ahead")
    curr_resp, curr_intent, _ = engine._handle_currency("what note is this")
    ocr_resp, ocr_intent, _ = engine._handle_ocr("read this")

    assert obj_intent == "object" and "chair" in obj_resp
    assert curr_intent == "currency" and "100 rupee" in curr_resp
    assert ocr_intent == "ocr" and "EXIT" in ocr_resp
    print("[PASS] Assistant offline YOLO/OCR string-return fallback verified")


def check_esp32_autodiscovery() -> None:
    sys.path.insert(0, str(AI_DIR))
    from unittest.mock import patch
    from vision import VisionModule

    with patch.object(VisionModule, "check_esp32", side_effect=lambda u: u == "http://argus-cam.local"):
        found = VisionModule.discover_esp32("auto")
        assert found == "http://argus-cam.local", f"Expected mDNS match, got {found}"

    print("[PASS] ESP32-CAM mDNS / auto-discovery verified")


def check_wake_word_and_vision_config() -> None:
    sys.path.insert(0, str(BACKEND_DIR))
    sys.path.insert(0, str(AI_DIR))
    from app.services.wake_word import WakeWordService, extract_wake_command
    import config as ai_cfg
    import speech as ai_speech

    matched, cmd = extract_wake_command("Hey ARGUS, describe the scene!")
    assert matched and cmd == "describe the scene!", (matched, cmd)

    matched2, cmd2 = extract_wake_command("hey august what time is it")
    assert matched2 and cmd2 == "what time is it", (matched2, cmd2)

    matched3, cmd3 = extract_wake_command("Hey Argus")
    assert matched3 and cmd3 == "", (matched3, cmd3)

    matched4, _ = extract_wake_command("hello everyone how are you")
    assert not matched4

    matched5, cmd5 = extract_wake_command("hey are gus read this")
    assert matched5 and cmd5 == "read this", (matched5, cmd5)

    matched6, cmd6 = extract_wake_command("hey argues")
    assert matched6 and cmd6 == "", (matched6, cmd6)

    matched7, cmd7 = extract_wake_command("hey our guess describe scene")
    assert matched7 and cmd7 == "describe scene", (matched7, cmd7)

    matched8, cmd8 = extract_wake_command("argus what time is it")
    assert matched8 and cmd8 == "what time is it", (matched8, cmd8)

    matched9, _ = extract_wake_command("in august the weather is warm")
    assert not matched9
    matched10, cmd10 = extract_wake_command("hey you are gust can you describe the speed")
    assert matched10 and cmd10 == "can you describe the speed", (matched10, cmd10)
    matched11, cmd11 = extract_wake_command("you are gust")
    assert matched11 and cmd11 == "", (matched11, cmd11)
    assert callable(ai_speech.listen_for_wake_command)

    # Verify zero Groq Whisper API calls happen when local Vosk rejects background speech
    fake_speech = MagicMock()
    fake_speech._vosk_model = object()
    fake_speech.transcribe_vosk.return_value = "let us talk about the weather"
    svc = WakeWordService()
    w_matched, w_cmd = svc._transcribe_wake_chunk(fake_speech, MagicMock())
    assert not w_matched and w_cmd == ""
    assert fake_speech._transcribe_groq.call_count == 0

    # Verify bare "hey argus" via Vosk triggers with 0 Groq Whisper calls
    fake_speech.transcribe_vosk.return_value = "hey argus"
    w_matched2, w_cmd2 = svc._transcribe_wake_chunk(fake_speech, MagicMock())
    assert w_matched2 and w_cmd2 == ""
    assert fake_speech._transcribe_groq.call_count == 0
    assert extract_wake_command is ai_speech.extract_wake_command

    # Verify 0-token fast-path intent classification skips router LLM
    from assistant import AssistantEngine
    from memory import MemoryManager

    engine = AssistantEngine(memory=MemoryManager(notes_file=str(AI_DIR / "argus_notes.json")), vision=None)
    engine.router_client = MagicMock(side_effect=AssertionError("Router LLM must not be called for fast-paths"))
    assert engine.classify_intent("take a note to buy milk") == "note"
    assert engine.classify_intent("which note is this in rupees") == "currency"
    assert engine.classify_intent("read this label aloud") == "ocr"
    assert engine.classify_intent("what objects are in front") == "object"
    assert engine.classify_intent("describe the scene") == "scene"

    assert ai_cfg.GROQ_VISION_MODEL == "qwen/qwen3.8-27b"
    assert ai_cfg.GROQ_TEXT_MODEL == "qwen/qwen3.8-27b"
    assert ai_cfg.GROQ_ROUTER_MODEL == "openai/gpt-oss-20b"
    assert ai_cfg.GROQ_FALLBACK_TEXT_MODEL == "openai/gpt-oss-120b"

    # Verify Piper open-source voice URL builder, Bluetooth silence pre-roll, and neural TTS routing
    import io
    import wave
    from unittest.mock import patch
    from app.services.voice import VoiceEngine

    onnx_url, json_url = ai_speech._piper_voice_urls("en_US-lessac-medium")
    assert onnx_url.endswith("/en/en_US/lessac/medium/en_US-lessac-medium.onnx"), onnx_url
    assert json_url.endswith("/en/en_US/lessac/medium/en_US-lessac-medium.onnx.json"), json_url

    raw_wav = io.BytesIO()
    with wave.open(raw_wav, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x01\x00" * 1600)
    padded = ai_speech._prepend_wav_silence(raw_wav.getvalue(), pad_ms=150)
    with wave.open(io.BytesIO(padded), "rb") as pwf:
        assert pwf.getnframes() == 1600 + 2400

    ve = VoiceEngine()
    ve.enabled = True
    fake_tts_mgr = MagicMock()
    fake_tts_mgr.synthesize_best.return_value = (padded, ".wav")
    with patch.object(ve, "_get_speech_manager", return_value=fake_tts_mgr), patch.object(
        ai_speech, "play_audio_bytes", return_value=True
    ) as mock_play:
        ve.speak("Hello friend")
        mock_play.assert_called_once()
        assert mock_play.call_args.kwargs["suffix"] == ".wav"

    # Verify short-phrase TTS cache avoids repeated synthesis overhead
    sm = ai_speech.SpeechManager()
    with patch.object(sm, "synthesize_piper", return_value=padded) as mock_piper:
        r1 = sm.synthesize_best("Yes, I'm listening.")
        r2 = sm.synthesize_best("Yes, I'm listening.")
        assert r1 == r2 and mock_piper.call_count == 1

    print("[PASS] Zero-token Vosk wake-word, Piper neural TTS, fast-path router, and model config verified")


if __name__ == "__main__":
    check_syntax()
    check_backend_app()
    check_assistant_offline_fallback()
    check_esp32_autodiscovery()
    check_wake_word_and_vision_config()
    print("VERDICT: PASS")
