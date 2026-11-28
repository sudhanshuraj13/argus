from __future__ import annotations

import re
import threading
import time
import uuid
from typing import Tuple

from app.core.config import settings

# Matches "hey argus" plus common Whisper/Vosk phonetic variants
_WAKE_WORDS = (
    r"(?:argus|agus|argo|arghus|august|arkus|argos|arcus|argas|"
    r"are\s+gus|our\s+gus|our\s+guess|are\s+gas|or\s+gus)"
)
_WAKE_PATTERN = re.compile(
    rf"^\s*(?:hey|hi|ok|okay|yo|hello|a)\s*[,.!?;:\-]?\s*{_WAKE_WORDS}\b[,.!?;:\-\s]*(.*)$",
    re.IGNORECASE,
)


def extract_wake_command(transcript: str) -> Tuple[bool, str]:
    """
    Check whether transcript starts with the 'Hey ARGUS' wake phrase.
    Returns (matched, remaining_command).
    """
    if not transcript:
        return False, ""
    clean = transcript.strip()
    match = _WAKE_PATTERN.match(clean)
    if match:
        return True, match.group(1).strip()

    # Also allow wake phrase appearing slightly after leading filler noise
    inline = re.search(
        rf"\b(?:hey|hi|ok|okay)\s+{_WAKE_WORDS}\b[,.!?;:\-\s]*(.*)$",
        clean,
        re.IGNORECASE,
    )
    if inline:
        return True, inline.group(1).strip()
    return False, ""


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
        """
        Detect 'Hey ARGUS' using zero-token local offline STT (Vosk) first,
        avoiding Groq Whisper API quota burn on background noise/speech.
        Returns (wake_matched, command_text).
        """
        engine_mode = settings.wake_word_engine.lower().strip()

        # 1. Zero-token local offline Vosk wake-word detection (default)
        if engine_mode != "cloud" and hasattr(speech_mgr, "transcribe_vosk"):
            local_text = speech_mgr.transcribe_vosk(audio)
            if local_text:
                matched, cmd = extract_wake_command(local_text)
                if not matched:
                    return False, ""

                # Refine full single-breath command via Groq Whisper ONLY if extra words were spoken
                # and local-only mode wasn't explicitly forced.
                if cmd and len(cmd.split()) >= 2 and engine_mode != "local":
                    groq_text = speech_mgr._transcribe_groq(audio)
                    if groq_text:
                        g_matched, g_cmd = extract_wake_command(groq_text)
                        if g_matched and g_cmd:
                            return True, g_cmd
                return True, cmd
            # Vosk ran locally and heard no speech -> reject with 0 cloud tokens
            if speech_mgr._vosk_model is not None:
                return False, ""

        # 2. If explicitly forced to cloud mode, use Groq Whisper directly
        if engine_mode == "cloud" and getattr(speech_mgr, "groq_client", None):
            groq_text = speech_mgr._transcribe_groq(audio)
            if groq_text:
                return extract_wake_command(groq_text)

        # 3. Free fallback when Vosk isn't available yet: Google Web Speech (0 Groq tokens)
        try:
            g_text = speech_mgr.recognizer.recognize_google(audio).strip()
            return extract_wake_command(g_text)
        except Exception:
            return False, ""

    def _listen_loop(self) -> None:
        import speech_recognition as sr
        from app.routers import ai_assistant

        ai_assistant.init_ai_assistant()
        speech_mgr = ai_assistant.speech_manager
        if speech_mgr is None:
            print("[WAKE WORD] SpeechManager unavailable — wake word disabled.")
            return

        # Pre-warm local 0-token Vosk model and open-source Piper neural voice in background
        if settings.wake_word_engine.lower().strip() != "cloud" and hasattr(speech_mgr, "_get_vosk_model"):
            if speech_mgr._get_vosk_model() is not None:
                print("[WAKE WORD] Local offline Vosk detector active (0 API tokens used while listening)")
        if hasattr(speech_mgr, "warm_up_piper_async"):
            speech_mgr.warm_up_piper_async()

        no_mic_logged = False
        calibrated = False

        while not self._stop_event.is_set():
            try:
                mic_idx = speech_mgr.get_laptop_mic_index()
                mic_kwargs = {"device_index": mic_idx} if mic_idx is not None else {}

                with sr.Microphone(**mic_kwargs) as source:
                    if no_mic_logged:
                        print("[WAKE WORD] Microphone connected — resuming 'Hey ARGUS' listener.")
                        no_mic_logged = False

                    if not calibrated:
                        speech_mgr.recognizer.adjust_for_ambient_noise(source, duration=0.5)
                        if speech_mgr.recognizer.energy_threshold < 50:
                            speech_mgr.recognizer.energy_threshold = 50
                        calibrated = True

                    try:
                        audio = speech_mgr.recognizer.listen(
                            source,
                            timeout=2.0,
                            phrase_time_limit=6.0,
                        )
                    except sr.WaitTimeoutError:
                        continue

                matched, command = self._transcribe_wake_chunk(speech_mgr, audio)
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
                if not no_mic_logged:
                    print(f"[WAKE WORD] No usable microphone detected ({exc}) — waiting for input device...")
                    no_mic_logged = True
                calibrated = False
                self._stop_event.wait(8.0)
            except Exception as exc:
                print(f"[WAKE WORD] Listener error: {exc}")
                self._stop_event.wait(2.0)


wake_word_service = WakeWordService()
