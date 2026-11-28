from __future__ import annotations

import subprocess
import sys
import threading

from app.core.config import settings


class VoiceEngine:
    """Thread-safe TTS engine for Raspberry Pi (espeak-ng/espeak) and desktop (pyttsx3)."""

    def __init__(self) -> None:
        self.enabled = settings.tts_enabled
        self._lock = threading.Lock()
        self._engine = None
        if self.enabled and sys.platform != "linux":
            try:
                import pyttsx3  # type: ignore

                self._engine = pyttsx3.init()
            except Exception:
                self._engine = None

    def speak(self, text: str) -> None:
        if not self.enabled or not text or not text.strip():
            if text:
                print(f"[VOICE] {text}")
            return

        with self._lock:
            if sys.platform == "linux":
                for cmd in ("espeak-ng", "espeak"):
                    try:
                        res = subprocess.run(
                            [cmd, "-s", "165", text],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                        )
                        if res.returncode == 0:
                            return
                    except FileNotFoundError:
                        continue

            if self._engine is not None:
                try:
                    self._engine.say(text)
                    self._engine.runAndWait()
                    return
                except Exception as exc:
                    print(f"[VOICE] pyttsx3 fallback error: {exc}")

            print(f"[VOICE] {text}")


voice_engine = VoiceEngine()
