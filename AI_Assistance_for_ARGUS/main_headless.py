#!/usr/bin/env python3
"""
ARGUS — Headless Mode for Raspberry Pi
Lightweight, terminal-only entry point. No Streamlit, no browser, no GUI.

Usage:
    python main_headless.py            # Normal operation
    python main_headless.py --test     # Dry-run: verify modules load, then exit

Trigger methods (auto-detected):
    - GPIO push-button on Raspberry Pi (primary)
    - Keyboard Enter key on laptop/desktop (fallback)
"""

import sys
import os
import signal
import tempfile
import threading
import subprocess
import time
import argparse
import ctypes
from datetime import datetime

# Force UTF-8 output on Windows (prevents UnicodeEncodeError with emoji)
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# ─── Config Configuration ────────────────
import config

from memory import MemoryManager
from speech import SpeechManager, detect_wake_chunk, extract_wake_command, play_audio_bytes
from vision import VisionModule
from assistant import AssistantEngine
from yolo_detector import YOLODetector

# ─── GPIO setup (graceful fallback on non-Pi systems) ────
GPIO_AVAILABLE = False
try:
    import RPi.GPIO as GPIO
    GPIO_AVAILABLE = True
except (ImportError, RuntimeError):
    pass


# ═══════════════════════════════════════════════════════
# Audio Playback — delegates to shared speech.play_audio_bytes
# ═══════════════════════════════════════════════════════
def play_audio(audio_bytes: bytes, suffix: str = ".mp3") -> None:
    """Play WAV/MP3 audio bytes through the system speaker."""
    play_audio_bytes(audio_bytes, suffix=suffix)


def _speak_offline_espeak(text: str) -> bool:
    """Offline Linux/Pi TTS fallback using espeak-ng or espeak when neural TTS is unavailable."""
    if sys.platform != "linux" or not text.strip():
        return False
    for cmd in ("espeak-ng", "espeak"):
        try:
            res = subprocess.run(
                [cmd, "-s", "155", "-g", "3", "-p", "48", "-a", "180", text],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            if res.returncode == 0:
                return True
        except FileNotFoundError:
            continue
    return False


def speak(speech_manager: SpeechManager, text: str) -> None:
    """Synthesize text via open-source Piper neural TTS -> Edge-TTS -> eSpeak fallback."""
    print(f"  🔊 Speaking: {text[:80]}{'...' if len(text) > 80 else ''}")
    synth = speech_manager.synthesize_best(text)
    if synth:
        audio_bytes, suffix = synth
        if play_audio_bytes(audio_bytes, suffix=suffix):
            return
    if not _speak_offline_espeak(text):
        print("  ⚠️  TTS synthesis failed — text only.")


# ═══════════════════════════════════════════════════════
# Offline Physical Button Triggers (YOLO & Local Vision)
# ═══════════════════════════════════════════════════════

def trigger_button_currency(yolo: YOLODetector, vision: VisionModule, speech: SpeechManager):
    """Physical Button 1: Instant Indian currency scan with VLM fallback."""
    print("\n🔘 [Physical Button 1: CURRENCY] Triggered instant currency scan...")
    if not vision:
        speak(speech, "Camera system is not available.")
        return
    try:
        t0 = time.time()
        pil_img = vision._capture_pil()
        result = yolo.detect_currency(pil_img)
        # If offline YOLO didn't catch the note, seamlessly use Llama 3.2 Vision
        if "No currency" in result and vision:
            vlm_desc, _ = vision.detect_currency(frame=pil_img)
            if vlm_desc and not any(trig in vlm_desc.lower() for trig in ["can't assist", "cannot assist", "can't help"]):
                result = vlm_desc
        print(f"  ⚡ Currency detection took {time.time() - t0:.2f}s")
        print(f"  💬 Result: {result}")
        speak(speech, result)
    except Exception as e:
        print(f"  ❌ Currency scan error: {e}")
        speak(speech, "Sorry, I could not complete currency detection. Please check the camera.")


def trigger_button_objects(yolo: YOLODetector, vision: VisionModule, speech: SpeechManager):
    """Physical Button 2: Instant offline object & spatial navigation scan."""
    print("\n🔘 [Physical Button 2: OBJECTS] Triggered instant offline object & obstacle scan...")
    if not vision:
        speak(speech, "Camera system is not available.")
        return
    try:
        t0 = time.time()
        pil_img = vision._capture_pil()
        result = yolo.detect_objects(pil_img)
        print(f"  ⚡ Object detection took {time.time() - t0:.2f}s")
        print(f"  💬 Result: {result}")
        speak(speech, result)
    except Exception as e:
        print(f"  ❌ Object scan error: {e}")
        speak(speech, "Sorry, I could not complete object detection. Please check the camera.")


def trigger_button_ocr(yolo: YOLODetector, vision: VisionModule, speech: SpeechManager):
    """Physical Button 3: Instant Offline OCR text reader (Tesseract / EasyOCR)."""
    print("\n🔘 [Physical Button 3: OCR] Triggered instant offline text reader...")
    if not vision:
        speak(speech, "Camera system is not available.")
        return
    try:
        t0 = time.time()
        pil_img = vision._capture_pil()
        result = yolo.read_text(pil_img)
        print(f"  ⚡ Offline OCR took {time.time() - t0:.2f}s")
        print(f"  💬 Result: {result}")
        speak(speech, result)
    except Exception as e:
        print(f"  ❌ OCR scan error: {e}")
        speak(speech, "Sorry, I could not complete text reading. Please check the camera.")


# ═══════════════════════════════════════════════════════
# Multi-Button GPIO Setup (Raspberry Pi)
# ═══════════════════════════════════════════════════════
def setup_gpio():
    """Configure multiple GPIO push-buttons on the 3D glasses (pull-up, active-low)."""
    if not GPIO_AVAILABLE:
        return

    pins = [
        ("Voice/Main", getattr(config, "GPIO_BUTTON_PIN", 17)),
        ("Currency", getattr(config, "GPIO_PIN_CURRENCY", 27)),
        ("Objects", getattr(config, "GPIO_PIN_OBJECTS", 22)),
        ("OCR", getattr(config, "GPIO_PIN_OCR", 23)),
    ]
    GPIO.setmode(GPIO.BCM)
    for name, pin in pins:
        GPIO.setup(pin, GPIO.IN, pull_up_down=GPIO.PUD_UP)
        print(f"  ✅ GPIO Button '{name}' configured on pin {pin}")


def wait_for_trigger() -> str:
    """
    Block until user presses a physical glasses button or keyboard trigger.
    Returns trigger action: 'voice', 'currency', 'objects', or 'ocr'.
    """
    if GPIO_AVAILABLE:
        voice_pin = getattr(config, "GPIO_BUTTON_PIN", 17)
        curr_pin = getattr(config, "GPIO_PIN_CURRENCY", 27)
        obj_pin = getattr(config, "GPIO_PIN_OBJECTS", 22)
        ocr_pin = getattr(config, "GPIO_PIN_OCR", 23)
        bounce = getattr(config, "GPIO_BUTTON_BOUNCE_MS", 300)

        print("\n⏳ Waiting for physical glasses button press...")
        while True:
            if GPIO.input(curr_pin) == GPIO.LOW:
                time.sleep(bounce / 1000.0)
                return "currency"
            if GPIO.input(obj_pin) == GPIO.LOW:
                time.sleep(bounce / 1000.0)
                return "objects"
            if GPIO.input(ocr_pin) == GPIO.LOW:
                time.sleep(bounce / 1000.0)
                return "ocr"
            if GPIO.input(voice_pin) == GPIO.LOW:
                time.sleep(bounce / 1000.0)
                return "voice"
            time.sleep(0.05)
    else:
        print("\n" + "─" * 50)
        print("  🔘 [Enter]   -> Voice AI Agent (\"Hey ARGUS\" / LangGraph)")
        print("  🔘 'c' + Enter -> Physical Button 1: Instant Currency Scan")
        print("  🔘 'o' + Enter -> Physical Button 2: Instant Object Scan")
        print("  🔘 't' + Enter -> Physical Button 3: Instant OCR Text Scan")
        print("─" * 50)
        cmd = input("⏳ Select action or press [Enter] for Voice AI: ").strip().lower()
        if cmd == "c":
            return "currency"
        elif cmd == "o":
            return "objects"
        elif cmd == "t":
            return "ocr"
        return "voice"


# ═══════════════════════════════════════════════════════
# Voice Interaction Cycle (Full LangGraph Multi-Agent)
# ═══════════════════════════════════════════════════════
def run_interaction(assistant: AssistantEngine, speech: SpeechManager):
    """Execute one full interaction cycle: listen → process → speak."""
    print("\n🎤 Listening... Speak into your laptop microphone now!")
    # (Do not play TTS right here to avoid speaker feedback into mic)

    transcript, error = speech.listen()

    if error or not transcript:
        print(f"  ⚠️  Microphone silent/timed out: {error if error else 'No speech detected'}")
        print("  ⌨️  Fallback: Type your command below.")
        text_input = input("  💬 Type command (or press Enter for 'How are you today?'): ").strip()
        if not text_input:
            text_input = "How are you today?"
        transcript = text_input

    print(f"  🗣️  Query: \"{transcript}\"")

    # Step 2: Process through LangGraph Multi-Agent Assistant
    print("  🧠 Processing with LangGraph Multi-Agent Engine...")
    start = time.time()
    response, intent, _extra, *metrics = assistant.process(transcript)
    elapsed = time.time() - start
    print(f"  ✅ Intent: {intent} | Response time: {elapsed:.1f}s")
    print(f"  💬 Response: {response}")

    # Step 3: Speak the response
    speak(speech, response)


# ═══════════════════════════════════════════════════════
# Dry-run Test Mode
# ═══════════════════════════════════════════════════════
def run_test():
    """Test that all modules initialize correctly, then exit."""
    print("\n" + "═" * 50)
    print("  ARGUS — Dry-Run Test")
    print("═" * 50)

    errors = []

    # Config
    print("\n[1/5] Config...")
    api_key = getattr(config, "KIMI_API_KEY", "")
    if api_key:
        print(f"  ✅ API key loaded ({api_key[:10]}...)")
    else:
        errors.append("KIMI_API_KEY not set in .env")
        print("  ❌ KIMI_API_KEY missing")

    # Memory
    print("[2/5] Memory...")
    try:
        mem = MemoryManager()
        print("  ✅ MemoryManager OK")
    except Exception as e:
        errors.append(f"MemoryManager: {e}")
        print(f"  ❌ {e}")

    # Speech
    print("[3/5] Speech...")
    try:
        sp = SpeechManager()
        mic = sp.check_microphone()
        print(f"  {'✅' if mic else '⚠️ '} Microphone: {'found' if mic else 'NOT found'}")
    except Exception as e:
        errors.append(f"SpeechManager: {e}")
        print(f"  ❌ {e}")

    # Vision
    print("[4/5] Vision...")
    try:
        cam = VisionModule.check_webcam()
        print(f"  {'✅' if cam else '⚠️ '} Webcam: {'found' if cam else 'NOT found'}")
        if api_key:
            vis = VisionModule()
            print("  ✅ VisionModule API client OK")
    except Exception as e:
        errors.append(f"VisionModule: {e}")
        print(f"  ❌ {e}")

    # GPIO
    print("[5/5] GPIO...")
    if GPIO_AVAILABLE:
        print("  ✅ RPi.GPIO available")
    else:
        print("  ℹ️  RPi.GPIO not available (expected on non-Pi systems)")

    # Summary
    print("\n" + "─" * 50)
    if errors:
        print(f"  ⚠️  {len(errors)} issue(s) found:")
        for err in errors:
            print(f"    • {err}")
    else:
        print("  ✅ All modules initialized successfully!")
    print("─" * 50 + "\n")

    return len(errors) == 0


# ═══════════════════════════════════════════════════════
# Main Entry Point
# ═══════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(description="ARGUS Headless Mode")
    parser.add_argument(
        "--test", action="store_true",
        help="Dry-run: verify all modules load, then exit.",
    )
    args = parser.parse_args()

    # ── Test mode ────────────────────────────
    if args.test:
        success = run_test()
        sys.exit(0 if success else 1)

    # ── Banner ───────────────────────────────
    print("\n" + "═" * 50)
    print(f"  🕶️  ARGUS — Headless Mode")
    print(f"  {config.APP_SUBTITLE}")
    print("═" * 50)

    # ── Initialize modules ───────────────────
    print("\n🔧 Initializing modules...")

    memory = MemoryManager()
    print("  ✅ Memory")

    speech = SpeechManager()
    mic_ok = speech.check_microphone()
    print(f"  {'✅' if mic_ok else '❌'} Microphone")

    vision = None
    try:
        vision = VisionModule()
        cam_ok = vision.check_camera()
        print(f"  {'✅' if cam_ok else '⚠️ '} Vision {'+ Camera' if cam_ok else '(camera not detected yet, will retry on use)'}")
    except Exception as e:
        print(f"  ⚠️  Vision init failed: {e}")

    assistant = AssistantEngine(memory=memory, vision=vision)
    print("  ✅ Assistant Engine")

    yolo = YOLODetector()
    print("  ✅ Offline YOLO Engine")

    setup_gpio()

    # ── Background "Hey ARGUS" Wake-Word Thread (0 API tokens) ──
    stop_event = threading.Event()
    interaction_lock = threading.Lock()

    def _wake_word_loop():
        import speech_recognition as sr

        if hasattr(speech, "warm_up_vosk_async"):
            speech.warm_up_vosk_async()
        if hasattr(speech, "warm_up_piper_async"):
            speech.warm_up_piper_async()

        calibrated = False
        no_mic_logged = False
        while not stop_event.is_set():
            if interaction_lock.locked():
                stop_event.wait(0.2)
                continue
            try:
                mic_idx = speech.get_laptop_mic_index()
                mic_kwargs = {"device_index": mic_idx} if mic_idx is not None else {}
                matched = False
                command = ""

                with sr.Microphone(**mic_kwargs) as source:
                    no_mic_logged = False
                    if not calibrated:
                        speech.recognizer.adjust_for_ambient_noise(source, duration=0.5)
                        speech.recognizer.energy_threshold = max(
                            50, min(speech.recognizer.energy_threshold, 600)
                        )
                        calibrated = True

                    while not stop_event.is_set() and not interaction_lock.locked():
                        try:
                            audio = speech.recognizer.listen(source, timeout=2.0, phrase_time_limit=6.0)
                        except sr.WaitTimeoutError:
                            continue

                        matched, command = detect_wake_chunk(speech, audio)
                        if matched:
                            break

                if not matched:
                    continue

                print(f"\n🎤 [WAKE WORD] Matched 'Hey ARGUS' (command={command!r})")
                with interaction_lock:
                    if not command:
                        speak(speech, "Yes?")
                        time.sleep(0.25)
                        follow_up, err = speech.listen()
                        if err or not follow_up:
                            speak(speech, "I didn't catch that.")
                            continue
                        sub_matched, sub_cmd = extract_wake_command(follow_up)
                        command = sub_cmd if (sub_matched and sub_cmd) else follow_up

                    response, intent, _extra, *metrics = assistant.process(command)
                    print(f"  ✅ Intent: {intent} | 💬 Response: {response}")
                    speak(speech, response)
                time.sleep(0.4)
            except OSError as exc:
                speech.clear_mic_cache()
                if not no_mic_logged:
                    print(f"  ⚠️  [WAKE WORD] Microphone unavailable ({exc}) — waiting...")
                    no_mic_logged = True
                calibrated = False
                stop_event.wait(5.0)
            except Exception as exc:
                print(f"  ⚠️  [WAKE WORD] Listener notice: {exc}")
                stop_event.wait(2.0)

    threading.Thread(target=_wake_word_loop, name="ARGUS-Headless-Wake", daemon=True).start()

    # ── Ready chime ──────────────────────────
    print("\n" + "─" * 50)
    print("  🟢 ARGUS is READY (Hybrid: 'Hey ARGUS' Voice AI + Offline YOLO Buttons)")
    print(f"  Trigger: {'Pi GPIO (17/27/22/23) + Hey ARGUS' if GPIO_AVAILABLE else 'Keyboard (Enter / c / o / t) + Hey ARGUS'}")
    print("  ℹ️  ESP32 Wi-Fi buttons (GPIO 12 OCR / 13 Currency / 14 Object)? Use './run_pi.sh backend' (port 8000).")
    print(f"  Time: {datetime.now().strftime('%I:%M %p')}")
    print("  Press Ctrl+C to exit")
    print("─" * 50)

    speak(speech, "Argus is ready. Say Hey Argus or press a button.")

    # ── Graceful shutdown handler ────────────
    def shutdown(signum=None, frame=None):
        print("\n\n🔴 Shutting down ARGUS...")
        stop_event.set()
        if GPIO_AVAILABLE:
            GPIO.cleanup()
        speak(speech, "Argus is shutting down. Goodbye.")
        sys.exit(0)

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    # ── Main event loop ──────────────────────
    while True:
        try:
            action = wait_for_trigger()
            with interaction_lock:
                if action == "currency":
                    trigger_button_currency(yolo, vision, speech)
                elif action == "objects":
                    trigger_button_objects(yolo, vision, speech)
                elif action == "ocr":
                    trigger_button_ocr(yolo, vision, speech)
                else:
                    # Voice / Main AI Assistant (LangGraph Multi-Agent)
                    run_interaction(assistant, speech)
        except KeyboardInterrupt:
            shutdown()
        except Exception as e:
            print(f"\n❗ Error during interaction: {e}")
            speak(speech, "Something went wrong. Please try again.")
            time.sleep(1)


if __name__ == "__main__":
    main()
