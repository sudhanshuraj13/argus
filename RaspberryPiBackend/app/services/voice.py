from __future__ import annotations

import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, Callable

from app.core.config import settings

AI_ASSISTANCE_DIR = Path(__file__).resolve().parents[3] / "AI_Assistance_for_ARGUS"
if str(AI_ASSISTANCE_DIR) not in sys.path:
    sys.path.insert(0, str(AI_ASSISTANCE_DIR))


class VoiceEngine:
    """
    Thread-safe TTS engine prioritizing natural open-source neural speech:
      1. Active Pipecat streaming output pipeline (shared audio queue + echo guard)
      2. Offline open-source Piper neural voice (en_US-lessac-medium via PipeWire/ALSA)
      3. Free Edge-TTS neural fallback (en-US-AriaNeural / hi-IN-SwaraNeural)
      4. Last-resort offline eSpeak-NG / pyttsx3
    """

    def __init__(self) -> None:
        self.enabled = settings.tts_enabled
        self._lock = threading.Lock()
        self._engine = None
        self._speech_mgr: Any | None = None
        self._pipeline_speaker: Callable[[str], None] | None = None

    def set_pipeline_speaker(self, callback: Callable[[str], None] | None) -> None:
        """Route VoiceEngine.speak() through an active Pipecat output queue when running."""
        with self._lock:
            self._pipeline_speaker = callback

    def _get_speech_manager(self):
        """Reuse ai_assistant.speech_manager when available to avoid duplicate models."""
        try:
            from app.routers import ai_assistant

            if ai_assistant.speech_manager is not None:
                return ai_assistant.speech_manager
        except Exception:
            pass

        if self._speech_mgr is None:
            try:
                from speech import SpeechManager

                self._speech_mgr = SpeechManager()
            except Exception as exc:
                print(f"[VOICE] SpeechManager TTS init notice: {exc}")
                return None
        return self._speech_mgr

    def speak(self, text: str) -> None:
        if not self.enabled or not text or not text.strip():
            if text:
                print(f"[VOICE] {text}")
            return

        print(f"[VOICE] {text}")
        with self._lock:
            pipeline_cb = self._pipeline_speaker
        if pipeline_cb is not None:
            try:
                if pipeline_cb(text) is not False:
                    return
            except Exception as exc:
                print(f"[VOICE] Pipecat speaker fallback notice: {exc}")

        with self._lock:
            mgr = self._get_speech_manager()
            if mgr is not None:
                try:
                    from speech import play_audio_bytes

                    synth = mgr.synthesize_best(text)
                    if synth is not None:
                        audio_bytes, suffix = synth
                        if play_audio_bytes(audio_bytes, suffix=suffix, volume=settings.tts_volume):
                            return
                except Exception as exc:
                    print(f"[VOICE] Neural TTS playback notice: {exc}")

            if sys.platform == "linux":
                for cmd in ("espeak-ng", "espeak"):
                    try:
                        res = subprocess.run(
                            [cmd, "-s", "155", "-g", "3", "-p", "48", "-a", "180", text],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                            timeout=15,
                        )
                        if res.returncode == 0:
                            return
                    except (FileNotFoundError, subprocess.TimeoutExpired):
                        continue

            if self._engine is None and sys.platform != "linux":
                try:
                    import pyttsx3  # type: ignore

                    self._engine = pyttsx3.init()
                except Exception:
                    self._engine = None

            if self._engine is not None:
                try:
                    self._engine.say(text)
                    self._engine.runAndWait()
                    return
                except Exception as exc:
                    print(f"[VOICE] pyttsx3 fallback error: {exc}")

            print(f"[VOICE] {text}")


voice_engine = VoiceEngine()
