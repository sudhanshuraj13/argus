#!/usr/bin/env python3
"""
ARGUS Voice Bridge (PC Microphone Client)
=========================================
Captures voice from the PC microphone and sends it to the ARGUS FastAPI backend
for Groq Whisper Speech-to-Text (STT) and automated intent routing.

- Browser commands (e.g. "open YouTube", "search for laptops") are routed
  to the Chrome Extension via the /voice/pending queue.
- AI Assistant questions (e.g. "what is the date", "remember my meeting") are
  processed by the AI Assistant Engine with spoken voice output.

When the ESP32 glasses are equipped with an I2S microphone, they will POST to
the exact same backend endpoint (/voice/transcribe), requiring zero backend changes.

Usage:
    python voice_bridge.py
    python voice_bridge.py --backend http://192.168.1.50:8000
    python voice_bridge.py --duration 6
"""

from __future__ import annotations

import argparse
import io
import os
import sys
import time
import wave

try:
    import sounddevice as sd
except ImportError:
    print("❌ Error: 'sounddevice' library is required.")
    print("Install it with: pip install sounddevice")
    sys.exit(1)

try:
    import requests
except ImportError:
    print("❌ Error: 'requests' library is required.")
    print("Install it with: pip install requests")
    sys.exit(1)


# Default audio recording parameters
SAMPLE_RATE = 16000
CHANNELS = 1
DEFAULT_DURATION = 5.0
DEFAULT_BACKEND = "http://127.0.0.1:8000"


def record_audio(duration: float = DEFAULT_DURATION) -> bytes | None:
    """Record audio from the default microphone and return WAV bytes."""
    print(f"\n🎤 [LISTENING for {duration:.1f}s] Speak your command now...")
    try:
        recording = sd.rec(
            int(duration * SAMPLE_RATE),
            samplerate=SAMPLE_RATE,
            channels=CHANNELS,
            dtype="int16",
        )
        sd.wait()
        print("✓ Recording completed")

        # Convert numpy int16 array to WAV bytes
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as wav_file:
            wav_file.setnchannels(CHANNELS)
            wav_file.setsampwidth(2)  # 16-bit = 2 bytes
            wav_file.setframerate(SAMPLE_RATE)
            wav_file.writeframes(recording.tobytes())

        buffer.seek(0)
        return buffer.read()

    except Exception as e:
        print(f"❌ Microphone recording error: {e}")
        return None


def send_to_backend(backend_url: str, audio_bytes: bytes) -> dict | None:
    """POST raw WAV bytes to the ARGUS backend /voice/transcribe endpoint."""
    endpoint = f"{backend_url.rstrip('/')}/voice/transcribe"
    print(f"☁️ Sending audio to backend: {endpoint}")

    try:
        t0 = time.time()
        response = requests.post(
            endpoint,
            data=audio_bytes,
            headers={"Content-Type": "audio/wav"},
            timeout=30,
        )
        elapsed = time.time() - t0

        if response.status_code != 200:
            print(f"❌ Backend returned error {response.status_code}: {response.text}")
            return None

        result = response.json()
        print(f"✓ Backend responded in {elapsed:.2f}s")
        return result

    except requests.exceptions.ConnectionError:
        print(f"❌ Connection failed! Make sure FastAPI backend is running at: {backend_url}")
        return None
    except Exception as e:
        print(f"❌ Request error: {e}")
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description="ARGUS PC Voice Bridge Client")
    parser.add_argument(
        "--backend",
        default=os.getenv("ARGUS_BACKEND_URL", DEFAULT_BACKEND),
        help=f"ARGUS backend URL (default: {DEFAULT_BACKEND})",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=DEFAULT_DURATION,
        help=f"Recording duration in seconds (default: {DEFAULT_DURATION})",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("  ARGUS PC VOICE BRIDGE")
    print(f"  Backend: {args.backend}")
    print(f"  Duration: {args.duration}s per command")
    print("=" * 60)
    print("\nReady! Press Enter to record speech, or Ctrl+C to quit.\n")

    while True:
        try:
            input("👉 Press [ENTER] to record speech...")
            audio_bytes = record_audio(duration=args.duration)
            if not audio_bytes:
                continue

            result = send_to_backend(args.backend, audio_bytes)
            if not result:
                continue

            transcription = result.get("transcription", "")
            intent = result.get("intent", "unknown")

            print("\n" + "─" * 45)
            print(f"📝 Transcribed : \"{transcription}\"")
            print(f"🎯 Intent      : [{intent.upper()}]")

            if intent == "browser":
                print(f"🌐 Task ID     : {result.get('task_id')}")
                print(f"🚀 Status      : {result.get('message')}")
            else:
                print(f"🤖 AI Response : {result.get('response', 'N/A')}")
            print("─" * 45 + "\n")

        except (KeyboardInterrupt, EOFError):
            print("\n\n👋 Exiting ARGUS Voice Bridge. Goodbye!")
            break


if __name__ == "__main__":
    main()
