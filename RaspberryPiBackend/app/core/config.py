from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from AI_Assistance_for_ARGUS and current dir
AI_ASSISTANCE_DIR = Path(__file__).resolve().parents[3] / "AI_Assistance_for_ARGUS"
if (AI_ASSISTANCE_DIR / ".env").exists():
    load_dotenv(AI_ASSISTANCE_DIR / ".env")
load_dotenv(Path(__file__).resolve().parents[2] / ".env")
load_dotenv()

DEFAULT_OBJECT_MODEL = AI_ASSISTANCE_DIR / "yolo11n.pt"
DEFAULT_CURRENCY_MODEL = AI_ASSISTANCE_DIR / "best.pt"


@dataclass(frozen=True)
class Settings:
    host: str = os.getenv("HOST", "0.0.0.0")
    port: int = int(os.getenv("PORT", "8000"))
    object_model_path: Path = Path(os.getenv("OBJECT_MODEL_PATH", str(DEFAULT_OBJECT_MODEL)))
    currency_model_path: Path = Path(os.getenv("CURRENCY_MODEL_PATH", str(DEFAULT_CURRENCY_MODEL)))
    load_local_models: bool = os.getenv("LOAD_LOCAL_MODELS", "1") not in {"0", "false", "False"}
    yolo_imgsz: int = int(os.getenv("YOLO_IMGSZ", "320"))
    currency_imgsz: int = int(os.getenv("CURRENCY_IMGSZ", "640"))
    yolo_conf: float = float(os.getenv("YOLO_CONFIDENCE", "0.25"))
    save_annotations: bool = os.getenv("SAVE_ANNOTATIONS", "0") in {"1", "true", "True"}
    tts_enabled: bool = os.getenv("TTS_ENABLED", "1") not in {"0", "false", "False"}
    tts_engine: str = os.getenv("TTS_ENGINE", "auto")
    tts_volume: int = int(os.getenv("TTS_VOLUME", "130"))
    piper_voice_model: str = os.getenv("PIPER_VOICE_MODEL", "en_US-lessac-medium")
    wake_word_enabled: bool = os.getenv("WAKE_WORD_ENABLED", "1") not in {"0", "false", "False"}
    wake_word_phrase: str = os.getenv("WAKE_WORD_PHRASE", "hey argus")
    wake_word_engine: str = os.getenv("WAKE_WORD_ENGINE", "sherpa_kws")
    vosk_model_name: str = os.getenv("VOSK_MODEL_NAME", "vosk-model-small-en-in-0.4")
    obstacle_distance_cm: float = float(os.getenv("OBSTACLE_DISTANCE_CM", "80"))
    groq_api_key: str = os.getenv("GROQ_API_KEY", "")
    whisper_model: str = os.getenv("WHISPER_MODEL", "whisper-large-v3-turbo")


settings = Settings()
