from __future__ import annotations

import io
import time
from typing import Optional
import requests

from app.core.config import settings


class STTService:
    """Speech-to-Text service using Groq Whisper Large V3 Turbo."""

    def __init__(self) -> None:
        self.api_url = "https://api.groq.com/openai/v1/audio/transcriptions"

    def transcribe(self, audio_bytes: bytes, filename: str = "audio.wav") -> Optional[str]:
        """Transcribe raw audio WAV bytes to text via Groq Whisper API."""
        if not audio_bytes:
            print("[STT] Error: Received empty audio bytes")
            return None

        api_key = settings.groq_api_key
        if not api_key:
            print("[STT] Error: GROQ_API_KEY is not configured")
            return None

        headers = {
            "Authorization": f"Bearer {api_key}"
        }

        files = {
            "file": (
                filename,
                io.BytesIO(audio_bytes),
                "audio/wav"
            )
        }

        data = {
            "model": settings.whisper_model,
            "language": "en",
            "response_format": "json",
            "temperature": "0",
            "prompt": "ARGUS voice commands: open youtube, google, search, weather, scene, currency, notes, time, date, read text."
        }

        try:
            t0 = time.time()
            response = requests.post(
                self.api_url,
                headers=headers,
                files=files,
                data=data,
                timeout=30
            )

            if response.status_code != 200:
                print(f"[STT] API error ({response.status_code}): {response.text}")
                return None

            result = response.json()
            transcript = result.get("text", "").strip()
            elapsed = time.time() - t0
            print(f"[STT] Transcribed in {elapsed:.2f}s: '{transcript}'")
            return transcript

        except Exception as e:
            print(f"[STT] Exception during transcription: {e}")
            return None


stt_service = STTService()
