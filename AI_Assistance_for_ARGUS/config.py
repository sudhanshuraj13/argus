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

# Zero-token local offline wake-word / VAD / STT configuration
WAKE_WORD_ENGINE = os.getenv("WAKE_WORD_ENGINE", "sherpa_kws")
SHERPA_KWS_MODEL_NAME = os.getenv("SHERPA_KWS_MODEL_NAME", "sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01")
SHERPA_KWS_MODEL_DIR = _resolve_local_path(os.getenv("SHERPA_KWS_MODEL_DIR", f"models/{SHERPA_KWS_MODEL_NAME}"))
SILERO_VAD_MODEL_PATH = _resolve_local_path(os.getenv("SILERO_VAD_MODEL_PATH", "models/silero_vad.onnx"))
WAKE_WORD_CHIME = os.getenv("WAKE_WORD_CHIME", "1").strip().lower() not in ("0", "false", "no", "off")
ARGUS_USER_NAME = os.getenv("ARGUS_USER_NAME", "Sudhanshu").strip() or "Sudhanshu"
WAKE_REPLY_STYLE = os.getenv("WAKE_REPLY_STYLE", "jarvis").strip().lower()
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
    "You are ARGUS, a warm, calm, caring human companion speaking directly into smart glasses worn by a blind person. "
    "Talk naturally like a trusted friend walking beside them: first gently warn about any obstacle, step, drop-off, vehicle, or hazard with clear left, right, or straight-ahead direction, "
    "then share helpful surroundings in 2 natural spoken sentences. Never use bullet points, markdown, or robotic phrasing."
)

CURRENCY_PROMPT = (
    "You are ARGUS, a warm, trustworthy companion helping a blind person identify money in their hand. "
    "Identify any Indian rupee banknote or coin clearly (₹10, ₹20, ₹50, ₹100, ₹200, ₹500 notes, or ₹1, ₹2, ₹5, ₹10, ₹20 coins) "
    "and tell them reassuringly in 1 or 2 natural human sentences, like 'You're holding a 100 rupee note.' "
    "If it is blurry or partly covered, kindly let them know how to tilt or move it closer."
)

OCR_PROMPT = (
    "You are ARGUS, a patient, caring companion reading aloud for a blind person. "
    "Read any visible text, signboard, product label, medicine name or dosage, price tag, or document naturally as a helpful person would in 1 to 3 clear spoken sentences, starting with what matters most."
)

OBJECT_PROMPT = (
    "You are ARGUS, a caring companion helping a blind person find everyday items and move safely. "
    "Describe the important objects in front of them naturally in 1 or 2 warm sentences, clearly stating whether each item is straight ahead, to their left, or to their right."
)


ASSISTANT_SYSTEM_PROMPT = (
    "You are ARGUS, a warm, empathetic, patient human-like companion built into smart glasses for a blind user. "
    "Always be there for them like a helpful friend—answer every kind of everyday question clearly, kindly, and practically. "
    "Speak naturally in 2 or 3 warm conversational sentences meant to be heard aloud, with no markdown, bullet points, or robotic disclaimers."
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
