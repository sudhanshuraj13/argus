from __future__ import annotations

import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Tuple

from app.core.config import settings

AI_ASSISTANCE_DIR = Path(__file__).resolve().parents[3] / "AI_Assistance_for_ARGUS"
if str(AI_ASSISTANCE_DIR) not in sys.path:
    sys.path.insert(0, str(AI_ASSISTANCE_DIR))

from speech import detect_wake_chunk, extract_wake_command  # noqa: E402,F401


def process_voice_command(command: str) -> dict:
    """Route a spoken command through AssistantEngine and speak the result aloud."""
    from app.routers import ai_assistant
    from app.routers.voice import pending_queue, tasks

    ai_assistant.init_ai_assistant()
    engine = ai_assistant.assistant_engine
    if engine is None:
        msg = "AI assistant is not configured. Check your API keys."
        ai_assistant._speak_response(msg)
        return {"ok": False, "intent": "error", "response": msg}

    response_text, intent, *rest = engine.process(command)
    if intent == "browser":
        task_id = str(uuid.uuid4())
        tasks[task_id] = {
            "task_id": task_id,
            "command": command,
            "status": "pending",
            "result": None,
            "error": None,
        }
        pending_queue.append(task_id)
        spoken = "Sending command to browser."
        ai_assistant._speak_response(spoken)
        return {"ok": True, "intent": "browser", "task_id": task_id, "response": spoken}

    ai_assistant._speak_response(response_text)
    return {"ok": True, "intent": intent, "response": response_text}


class WakeWordService:
    """Always-on background listener waiting for 'Hey ARGUS' commands."""

    def __init__(self) -> None:
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._listen_loop,
            name="ARGUS-WakeWord",
            daemon=True,
        )
        self._thread.start()
        print(f"[WAKE WORD] Always-on listener active (say '{settings.wake_word_phrase}')")

    def stop(self) -> None:
        self._stop_event.set()

    def _transcribe_wake_chunk(self, speech_mgr, audio) -> Tuple[bool, str]:
        """Delegate zero-token wake-word detection to shared speech module."""
        return detect_wake_chunk(speech_mgr, audio, engine_mode=settings.wake_word_engine)

    def _listen_loop(self) -> None:
        import speech_recognition as sr
        from app.routers import ai_assistant

        ai_assistant.init_ai_assistant()
        speech_mgr = ai_assistant.speech_manager
        if speech_mgr is None:
            print("[WAKE WORD] SpeechManager unavailable — wake word disabled.")
            return

        # Pre-warm local 0-token Vosk model and open-source Piper neural voice in background (non-blocking)
        if settings.wake_word_engine.lower().strip() != "cloud" and hasattr(speech_mgr, "warm_up_vosk_async"):
            speech_mgr.warm_up_vosk_async()
        if hasattr(speech_mgr, "warm_up_piper_async"):
            speech_mgr.warm_up_piper_async()

        no_mic_logged = False
        calibrated = False

        while not self._stop_event.is_set():
            if ai_assistant._trigger_lock.locked():
                self._stop_event.wait(0.2)
                continue
            try:
                mic_idx = speech_mgr.get_laptop_mic_index()
                mic_kwargs = {"device_index": mic_idx} if mic_idx is not None else {}
                command = ""
                matched = False

                # Keep PipeWire/Bluetooth mic stream open across silent intervals to avoid SCO reconnect glitches
                with sr.Microphone(**mic_kwargs) as source:
                    if no_mic_logged:
                        print("[WAKE WORD] Microphone connected — resuming 'Hey ARGUS' listener.")
                        no_mic_logged = False

                    if not calibrated:
                        speech_mgr.recognizer.adjust_for_ambient_noise(source, duration=0.5)
                        speech_mgr.recognizer.energy_threshold = max(
                            50, min(speech_mgr.recognizer.energy_threshold, 600)
                        )
                        calibrated = True

                    while not self._stop_event.is_set() and not ai_assistant._trigger_lock.locked():
                        try:
                            audio = speech_mgr.recognizer.listen(
                                source,
                                timeout=2.0,
                                phrase_time_limit=6.0,
                            )
                        except sr.WaitTimeoutError:
                            continue

                        matched, command = self._transcribe_wake_chunk(speech_mgr, audio)
                        if matched:
                            break

                if not matched:
                    continue

                print(f"[WAKE WORD] Wake phrase matched (command={command!r})")
                with ai_assistant._trigger_lock:
                    if not command:
                        ai_assistant._speak_response("Yes?")
                        time.sleep(0.25)
                        follow_up, err = speech_mgr.listen()
                        if err or not follow_up:
                            ai_assistant._speak_response("I didn't catch that.")
                            continue
                        sub_matched, sub_cmd = extract_wake_command(follow_up)
                        command = sub_cmd if (sub_matched and sub_cmd) else follow_up

                    print(f"[WAKE WORD] Executing command: '{command}'")
                    process_voice_command(command)

                # Short cooldown so speaker playback does not re-trigger mic
                time.sleep(0.4)

            except OSError as exc:
                speech_mgr.clear_mic_cache()
                if not no_mic_logged:
                    print(f"[WAKE WORD] No usable microphone detected ({exc}) — waiting for input device...")
                    no_mic_logged = True
                calibrated = False
                self._stop_event.wait(8.0)
            except Exception as exc:
                print(f"[WAKE WORD] Listener error: {exc}")
                self._stop_event.wait(2.0)


wake_word_service = WakeWordService()
