"""
ARGUS — Raspberry Pi Optimized Configuration
Overrides default config values for lightweight headless operation.

Usage:
    import config_pi as config   (in main_headless.py)
"""

import os
from pathlib import Path
from dotenv import load_dotenv

env_path = Path(__file__).resolve().parent / ".env"
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(dotenv_path=env_path)
load_dotenv()


def _resolve_local_path(raw_path: str) -> str:
    """Resolve relative asset paths against AI_Assistance_for_ARGUS regardless of CWD."""
    p = Path(raw_path)
    return str(p if p.is_absolute() else (BASE_DIR / p))

# ──────────────────────────────────────────────
# API Configuration
# ──────────────────────────────────────────────
KIMI_API_KEY = os.getenv("KIMI_API_KEY", "")
KIMI_BASE_URL = "https://integrate.api.nvidia.com/v1"

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "whisper-large-v3-turbo")

# Zero-token local offline wake-word / STT fallback (Vosk)
WAKE_WORD_ENGINE = os.getenv("WAKE_WORD_ENGINE", "vosk")
VOSK_MODEL_NAME = os.getenv("VOSK_MODEL_NAME", "vosk-model-small-en-in-0.4")
VOSK_MODEL_DIR = _resolve_local_path(os.getenv("VOSK_MODEL_DIR", f"models/{VOSK_MODEL_NAME}"))

# ──────────────────────────────────────────────
# Model Configuration (Latest open-source free-tier models)
# ──────────────────────────────────────────────
KIMI_TEXT_MODEL = os.getenv("KIMI_TEXT_MODEL", "qwen/qwen3.8-27b")
KIMI_VISION_MODEL = os.getenv("KIMI_VISION_MODEL", "qwen/qwen3.8-27b")
GROQ_TEXT_MODEL = os.getenv("GROQ_TEXT_MODEL", "qwen/qwen3.8-27b")
GROQ_FALLBACK_TEXT_MODEL = os.getenv("GROQ_FALLBACK_TEXT_MODEL", "openai/gpt-oss-120b")
GROQ_ROUTER_MODEL = os.getenv("GROQ_ROUTER_MODEL", "openai/gpt-oss-20b")
GROQ_VISION_MODEL = os.getenv("GROQ_VISION_MODEL", "qwen/qwen3.8-27b")

# ──────────────────────────────────────────────
# Memory Configuration (reduced for lower RAM)
# ──────────────────────────────────────────────
MAX_CONVERSATION_HISTORY = 3
NOTES_FILE = _resolve_local_path(os.getenv("NOTES_FILE", "argus_notes.json"))

# ──────────────────────────────────────────────
# Speech Configuration (Optimized timeouts & sensitivity)
# ──────────────────────────────────────────────
TTS_ENGINE = os.getenv("TTS_ENGINE", "auto")  # auto (piper -> edge -> espeak) | piper | edge | espeak
PIPER_VOICE_MODEL = os.getenv("PIPER_VOICE_MODEL", "en_US-lessac-medium")
PIPER_MODEL_DIR = _resolve_local_path(os.getenv("PIPER_MODEL_DIR", "models/piper"))
TTS_VOICE = os.getenv("TTS_VOICE", "en-US-AriaNeural")
TTS_RATE = os.getenv("TTS_RATE", "+10%")
TTS_VOLUME = int(os.getenv("TTS_VOLUME", "130"))
LISTEN_TIMEOUT = int(os.getenv("LISTEN_TIMEOUT", "10"))
PHRASE_TIME_LIMIT = int(os.getenv("PHRASE_TIME_LIMIT", "12"))
ENERGY_THRESHOLD = int(os.getenv("ENERGY_THRESHOLD", "300"))
MICROPHONE_INDEX = int(os.getenv("MICROPHONE_INDEX")) if os.getenv("MICROPHONE_INDEX") and os.getenv("MICROPHONE_INDEX").isdigit() else None



# ──────────────────────────────────────────────
# ESP32-CAM Configuration
# ──────────────────────────────────────────────
# Set the IP address of your ESP32-CAM on the local network.
# The ESP32-CAM must be running the CameraWebServer sketch.
# Find its IP from the Serial Monitor after flashing.
# Example: "http://192.168.1.100"
ESP32_CAM_URL = os.getenv("ESP32_CAM_URL", "auto")
ESP32_POLL_INTERVAL = float(os.getenv("ESP32_POLL_INTERVAL", "0.4"))

# ──────────────────────────────────────────────
# Vision Configuration (smaller images for Pi)
# ──────────────────────────────────────────────
IMAGE_MAX_SIZE = (400, 300)   # ponytail: downsample image payload for fast API transmission

SCENE_PROMPT = (
    "You are smart glasses for a visually impaired user. "
    "In 1 or 2 short sentences max, describe the key objects, hazards, or path ahead. Be extremely concise."
)

CURRENCY_PROMPT = (
    "You are smart glasses assisting a visually impaired user. "
    "Identify any Indian rupee banknote or coin visible in the user's hand (e.g. ₹10, ₹20, ₹50, ₹100, ₹200, ₹500 note, or ₹1, ₹2, ₹5, ₹10, ₹20 coin). "
    "State the exact denomination and total value clearly in 1 or 2 concise spoken sentences."
)

OCR_PROMPT = (
    "You are smart glasses assisting a visually impaired user. "
    "Read out any text, signboards, product labels, medicine bottles, or document text visible in this image clearly and accurately in 1 or 2 short sentences."
)

OBJECT_PROMPT = (
    "You are smart glasses assisting a visually impaired user. "
    "Identify the key objects in the image and state their spatial positions relative to the user (e.g., to your left, directly ahead, on the table) in 1 or 2 concise sentences."
)


ASSISTANT_SYSTEM_PROMPT = (
    "You are ARGUS, a warm, empathetic AI companion integrated into smart glasses for a visually impaired user. "
    "Be supportive, conversational, and natural. Answer day-to-day life questions, offer assistance, and chat warmly. "
    "Keep spoken responses concise (1-2 friendly sentences)."
)

# ──────────────────────────────────────────────
# GPIO Multi-Button Configuration (Raspberry Pi)
# ──────────────────────────────────────────────
GPIO_BUTTON_PIN = int(os.getenv("GPIO_BUTTON_PIN", "17"))          # Main / Voice Assistant Trigger
GPIO_PIN_CURRENCY = int(os.getenv("GPIO_PIN_CURRENCY", "27"))      # Physical Button 1: Instant Currency Scan
GPIO_PIN_OBJECTS  = int(os.getenv("GPIO_PIN_OBJECTS", "22"))       # Physical Button 2: Instant Object Scan
GPIO_PIN_OCR      = int(os.getenv("GPIO_PIN_OCR", "23"))           # Physical Button 3: Instant OCR / Text Reader
GPIO_BUTTON_BOUNCE_MS = 300   # Debounce time in milliseconds

# ──────────────────────────────────────────────
# YOLO Offline Vision Configuration
# ──────────────────────────────────────────────
YOLO_OBJECT_MODEL = _resolve_local_path(os.getenv("YOLO_OBJECT_MODEL", "yolo11n.pt"))
YOLO_CURRENCY_MODEL = _resolve_local_path(os.getenv("YOLO_CURRENCY_MODEL", "best.pt"))
YOLO_CONFIDENCE = float(os.getenv("YOLO_CONFIDENCE", "0.25"))

# ──────────────────────────────────────────────
# UI Configuration (kept for compatibility)
# ──────────────────────────────────────────────
APP_TITLE = "ARGUS"
APP_SUBTITLE = "AI-Powered Responsive Glasses for Uplifting the Blind in Society"
APP_ICON = "🕶️"
