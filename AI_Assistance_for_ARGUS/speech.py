"""
ARGUS Speech Module
Handles speech-to-text (STT) and text-to-speech (TTS) functionality.

STT: Google Web Speech API via SpeechRecognition library.
TTS: Microsoft Edge TTS for natural-sounding voice output.
"""

from __future__ import annotations

import asyncio
import ctypes
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import wave
import zipfile
from pathlib import Path
from typing import Any, Optional, Tuple

try:
    import speech_recognition as sr  # type: ignore
except ImportError:  # pragma: no cover - optional legacy dependency removed cleanly
    sr = None  # type: ignore[assignment]

try:
    import edge_tts  # type: ignore
except ImportError:  # pragma: no cover - optional fallback if installed
    edge_tts = None  # type: ignore[assignment]

from openai import OpenAI

from config import (
    TTS_ENGINE, TTS_VOICE, TTS_RATE, TTS_VOLUME, LISTEN_TIMEOUT, PHRASE_TIME_LIMIT,
    ENERGY_THRESHOLD, GROQ_API_KEY, GROQ_BASE_URL, WHISPER_MODEL,
    WAKE_WORD_ENGINE, VOSK_MODEL_DIR, VOSK_MODEL_NAME, PIPER_MODEL_DIR, PIPER_VOICE_MODEL,
)

# Matches "hey argus" plus common Whisper/Vosk Indian-English phonetic variants
_WAKE_EXACT = (
    r"(?:argus|agus|argo|arghus|arkus|argos|arcus|argas|aargus|orgus|argust|"
    r"(?:you\s+)?(?:are|r|our|your)\s+gust)"
)
_WAKE_WORDS = (
    rf"(?:{_WAKE_EXACT}|august|augustus|argues|argue|are\s+gus|our\s+gus|"
    r"our\s+guess|are\s+guess|i\s+guess|a\s+guess|are\s+gas|or\s+gus|(?:or|a)\s+gust)"
)
_WAKE_PATTERN = re.compile(
    rf"^\s*(?:(?:you|hey|hi|he|ok|okay|yo|hello|a)\s*[,.!?;:\-]?\s*)+{_WAKE_WORDS}\b[,.!?;:\-\s]*(.*)$",
    re.IGNORECASE,
)
_BARE_WAKE_PATTERN = re.compile(
    rf"^\s*{_WAKE_EXACT}\b[,.!?;:\-\s]*(.*)$",
    re.IGNORECASE,
)


def extract_wake_command(transcript: str) -> Tuple[bool, str]:
    """
    Check whether transcript starts with (or contains) 'Hey ARGUS' / bare 'ARGUS'.
    Returns (matched, remaining_command).
    """
    if not transcript:
        return False, ""
    clean = transcript.strip()
    match = _WAKE_PATTERN.match(clean) or _BARE_WAKE_PATTERN.match(clean)
    if match:
        return True, match.group(1).strip()

    # Also allow wake phrase appearing after leading noise/words
    inline = re.search(
        rf"\b(?:hey|hi|he|ok|okay|you)\s+{_WAKE_WORDS}\b[,.!?;:\-\s]*(.*)$",
        clean,
        re.IGNORECASE,
    ) or re.search(
        rf"\b{_WAKE_EXACT}\b[,.!?;:\-\s]*(.*)$",
        clean,
        re.IGNORECASE,
    )
    if inline:
        return True, inline.group(1).strip()
    return False, ""


def detect_wake_chunk(speech_mgr, audio, engine_mode: str = WAKE_WORD_ENGINE) -> Tuple[bool, str]:
    """
    Detect 'Hey ARGUS' using zero-token local offline STT (Vosk) first,
    avoiding Groq Whisper API quota burn on background noise/speech.
    Returns (wake_matched, command_text).
    """
    mode = (engine_mode or "vosk").lower().strip()

    # 1. Zero-token local offline Vosk wake-word detection (default)
    if mode != "cloud" and hasattr(speech_mgr, "transcribe_vosk"):
        local_text = speech_mgr.transcribe_vosk(audio)
        if local_text:
            print(f"[WAKE WORD] Vosk heard: {local_text!r}")
            matched, cmd = extract_wake_command(local_text)
            if not matched:
                return False, ""

            if cmd and len(cmd.split()) >= 2 and mode != "local":
                groq_text = speech_mgr._transcribe_groq(audio)
                if groq_text:
                    g_matched, g_cmd = extract_wake_command(groq_text)
                    if g_matched and g_cmd:
                        return True, g_cmd
            return True, cmd
        if getattr(speech_mgr, "_vosk_model", None) is not None:
            return False, ""

    # 2. Explicit cloud mode (Groq Whisper directly)
    if mode == "cloud" and getattr(speech_mgr, "groq_client", None):
        groq_text = speech_mgr._transcribe_groq(audio)
        if groq_text:
            return extract_wake_command(groq_text)

    # 3. Free fallback when Vosk isn't available yet: Google Web Speech (0 Groq tokens)
    try:
        g_text = speech_mgr.recognizer.recognize_google(audio).strip()
        if g_text:
            print(f"[WAKE WORD] Google STT heard: {g_text!r}")
        return extract_wake_command(g_text)
    except Exception:
        return False, ""


def _open_mic_stream(mic_idx: Optional[int]):
    """Open sr.Microphone preferring 16kHz native rate, falling back to device default."""
    mic_kwargs = {"device_index": mic_idx} if mic_idx is not None else {}
    try:
        return sr.Microphone(sample_rate=16000, **mic_kwargs)
    except Exception:
        return sr.Microphone(**mic_kwargs)


def listen_for_wake_command(
    speech_mgr,
    stop_event: threading.Event,
    is_busy_fn,
    engine_mode: str = WAKE_WORD_ENGINE,
    detect_fn=None,
) -> Tuple[bool, str]:
    """
    Listen continuously for 'Hey ARGUS' using streaming Vosk PCM when ready
    (zero energy-threshold clipping and zero cloud API tokens), or SpeechRecognition fallback.
    """
    mode = (engine_mode or "vosk").lower().strip()
    mic_idx = speech_mgr.get_laptop_mic_index()
    vosk_model = speech_mgr._get_vosk_model(allow_download=False) if mode != "cloud" else None
    if vosk_model is None and mode != "cloud" and hasattr(speech_mgr, "warm_up_vosk_async"):
        speech_mgr.warm_up_vosk_async()

    # Path A: Continuous raw-PCM streaming through Vosk KaldiRecognizer (never clips wake word)
    if vosk_model is not None and mode != "cloud":
        from vosk import KaldiRecognizer  # type: ignore

        rec = KaldiRecognizer(vosk_model, 16000)
        with _open_mic_stream(mic_idx) as source:
            chunk_frames = max(1024, int(source.SAMPLE_RATE * 0.16))
            need_convert = (source.SAMPLE_RATE != 16000) or (source.SAMPLE_WIDTH != 2)
            pcm_chunks = []
            recent_texts = []  # Rolling (ts, text) window so 'hey' + 'you are gust' merge across splits
            wake_seen_at = 0.0
            last_partial = ""
            last_partial_change = 0.0

            def _combine_window(extra: str = "") -> str:
                cutoff = time.monotonic() - 3.0
                parts = [t for ts, t in recent_texts if ts >= cutoff and t]
                if extra:
                    parts.append(extra)
                return " ".join(parts).strip()

            def _finish_wake(candidate_text: str) -> Tuple[bool, str]:
                matched, cmd = extract_wake_command(candidate_text)
                if not matched:
                    return False, ""
                if cmd and len(cmd.split()) >= 2 and mode != "local" and getattr(speech_mgr, "groq_client", None):
                    groq_text = speech_mgr._transcribe_groq(
                        sr.AudioData(b"".join(pcm_chunks), 16000, 2)
                    )
                    if groq_text:
                        gm, gc = extract_wake_command(groq_text)
                        if gm and gc:
                            return True, gc
                return True, cmd

            while not stop_event.is_set() and not is_busy_fn():
                raw = source.stream.read(chunk_frames)
                if not raw:
                    continue
                pcm16 = (
                    sr.AudioData(raw, source.SAMPLE_RATE, source.SAMPLE_WIDTH).get_raw_data(
                        convert_rate=16000, convert_width=2
                    )
                    if need_convert
                    else raw
                )
                pcm_chunks.append(pcm16)
                if len(pcm_chunks) > 38:
                    pcm_chunks.pop(0)

                done = rec.AcceptWaveform(pcm16)
                now = time.monotonic()
                recent_texts = [(ts, t) for ts, t in recent_texts if (now - ts) <= 3.0]

                if wake_seen_at:
                    partial = str(json.loads(rec.PartialResult() or "{}").get("partial", "")).strip()
                    if done:
                        res_text = str(json.loads(rec.Result() or "{}").get("text", "")).strip()
                        if res_text:
                            print(f"[WAKE WORD] Vosk heard: {res_text!r}")
                            recent_texts.append((now, res_text))
                            last_partial_change = now
                    elif partial and partial != last_partial:
                        last_partial = partial
                        last_partial_change = now

                    if (now - last_partial_change) >= 0.45 or (now - wake_seen_at) >= 2.2:
                        tail_extra = "" if done else str(json.loads(rec.FinalResult() or "{}").get("text", "")).strip() or last_partial
                        combined = _combine_window(tail_extra)
                        res_ok, res_cmd = _finish_wake(combined)
                        if res_ok:
                            return True, res_cmd
                        wake_seen_at = 0.0
                        last_partial = ""
                    continue

                if done:
                    text = str(json.loads(rec.Result() or "{}").get("text", "")).strip()
                    if text:
                        print(f"[WAKE WORD] Vosk heard: {text!r}")
                        recent_texts.append((now, text))
                        combined = _combine_window()
                        matched, cmd = extract_wake_command(combined)
                        if matched:
                            if cmd and len(cmd.split()) >= 2:
                                return _finish_wake(combined)
                            wake_seen_at = now
                            last_partial_change = now
                            last_partial = ""
                    else:
                        if not recent_texts and len(pcm_chunks) > 8:
                            pcm_chunks = pcm_chunks[-8:]
                else:
                    partial = str(json.loads(rec.PartialResult() or "{}").get("partial", "")).strip()
                    if partial and partial != last_partial:
                        last_partial = partial
                        if extract_wake_command(_combine_window(partial))[0]:
                            wake_seen_at = now
                            last_partial_change = now
        return False, ""

    # Path B: Bounded SpeechRecognition fallback while Vosk downloads or in cloud mode
    checker = detect_fn or (lambda mgr, aud: detect_wake_chunk(mgr, aud, engine_mode=mode))
    mic_kwargs = {"device_index": mic_idx} if mic_idx is not None else {}
    with sr.Microphone(**mic_kwargs) as source:
        speech_mgr.recognizer.dynamic_energy_threshold = False
        speech_mgr.recognizer.non_speaking_duration = 0.8
        speech_mgr.recognizer.adjust_for_ambient_noise(source, duration=0.35)
        speech_mgr.recognizer.energy_threshold = max(60, min(speech_mgr.recognizer.energy_threshold, 400))

        while not stop_event.is_set() and not is_busy_fn():
            try:
                audio = speech_mgr.recognizer.listen(source, timeout=2.0, phrase_time_limit=5.0)
            except sr.WaitTimeoutError:
                continue
            matched, command = checker(speech_mgr, audio)
            if matched:
                return True, command
            if mode != "cloud" and speech_mgr._get_vosk_model(allow_download=False) is not None:
                # Upgrade seamlessly to streaming Vosk as soon as background download finishes
                return False, ""
    return False, ""


def _piper_voice_urls(voice_id: str) -> Tuple[str, str]:
    """Build HuggingFace rhasspy/piper-voices .onnx and .onnx.json URLs for a voice ID."""
    parts = voice_id.strip().split("-")
    if len(parts) >= 3:
        locale, name, quality = parts[0], "-".join(parts[1:-1]), parts[-1]
        lang = locale.split("_")[0]
        rel = f"{lang}/{locale}/{name}/{quality}/{voice_id}"
    else:
        rel = f"en/en_US/lessac/medium/{voice_id}"
    base = f"https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/{rel}"
    return f"{base}.onnx", f"{base}.onnx.json"


def _prepend_wav_silence(wav_bytes: bytes, pad_ms: int = 60) -> bytes:
    """Prepend short silence so Bluetooth headsets wake cleanly without clipping the first word."""
    if not wav_bytes or pad_ms <= 0:
        return wav_bytes
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as src:
            params = src.getparams()
            frames = src.readframes(src.getnframes())
        silent_frames = int(params.framerate * (pad_ms / 1000.0)) * params.nchannels * params.sampwidth
        out = io.BytesIO()
        with wave.open(out, "wb") as dst:
            dst.setparams(params)
            dst.writeframes((b"\x00" * silent_frames) + frames)
        return out.getvalue()
    except Exception:
        return wav_bytes


def play_audio_bytes(audio_bytes: bytes, suffix: str = ".wav", volume: int = TTS_VOLUME) -> bool:
    """Play WAV/MP3 audio bytes through PipeWire/ALSA/macOS/Windows speakers."""
    if not audio_bytes:
        return False

    tmp_path = os.path.join(tempfile.gettempdir(), f"argus_tts_{int(time.time() * 1000)}{suffix}")
    try:
        with open(tmp_path, "wb") as f:
            f.write(audio_bytes)

        if sys.platform == "linux":
            vol_norm = max(0.2, min(2.0, volume / 100.0))
            players = []
            if suffix == ".wav":
                players.append(["pw-play", f"--volume={vol_norm:.2f}"])
                players.append(["paplay", f"--volume={int(65536 * min(1.5, vol_norm))}"])
            players.extend([
                ["mpv", "--no-video", "--really-quiet", f"--volume={volume}"],
                ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet"],
            ])
            if suffix == ".wav":
                players.append(["aplay", "-q"])
            else:
                players.append(["mpg123", "-q"])

            for cmd in players:
                try:
                    res = subprocess.run([*cmd, tmp_path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=20)
                    if res.returncode == 0:
                        return True
                except (FileNotFoundError, subprocess.TimeoutExpired):
                    continue
        elif sys.platform == "win32":
            if suffix == ".wav":
                try:
                    import winsound

                    winsound.PlaySound(tmp_path, winsound.SND_FILENAME)
                    return True
                except Exception:
                    pass
            abs_path = os.path.abspath(tmp_path).replace("/", "\\")
            alias_name = f"argus_audio_{int(time.time() * 1000)}"
            try:
                ctypes.windll.winmm.mciSendStringW(f'open "{abs_path}" type mpegvideo alias {alias_name}', None, 0, 0)
                ctypes.windll.winmm.mciSendStringW(f"play {alias_name} wait", None, 0, 0)
                ctypes.windll.winmm.mciSendStringW(f"close {alias_name}", None, 0, 0)
                return True
            except Exception as e:
                print(f"[Audio] Native Windows playback failed: {e}")
        elif sys.platform == "darwin":
            res = subprocess.run(["afplay", tmp_path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return res.returncode == 0
    except Exception as e:
        print(f"[Audio] Playback failed: {e}")
    finally:
        try:
            time.sleep(0.08)
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except OSError:
            pass
    return False


class SpeechManager:
    """Manages microphone input and audio output for the ARGUS system."""

    def __init__(
        self,
        tts_voice: str = TTS_VOICE,
        tts_rate: str = TTS_RATE,
        listen_timeout: int = LISTEN_TIMEOUT,
        phrase_time_limit: int = PHRASE_TIME_LIMIT,
    ):
        self.tts_voice = tts_voice
        self.tts_rate = tts_rate
        self.listen_timeout = listen_timeout
        self.phrase_time_limit = phrase_time_limit
        self.recognizer = sr.Recognizer() if sr is not None else None
        if self.recognizer is not None:
            # Audio sensitivity & noise tuning (disable upward drift so Bluetooth mics stay responsive)
            self.recognizer.energy_threshold = ENERGY_THRESHOLD
            self.recognizer.dynamic_energy_threshold = False
            self.recognizer.pause_threshold = 0.55
            self.recognizer.non_speaking_duration = 0.55

        # Initialize ultra-fast Groq Whisper client if key available (ponytail: reuse OpenAI client)
        self.groq_client = None
        if GROQ_API_KEY:
            try:
                self.groq_client = OpenAI(base_url=GROQ_BASE_URL, api_key=GROQ_API_KEY)
            except Exception as e:
                print(f"[SpeechManager] Groq Whisper init notice: {e}")

        # Shared lazy local Vosk state (0-token offline wake word & STT fallback)
        self._vosk_lock = threading.Lock()
        self._vosk_model = None
        self._vosk_last_fail = 0.0
        self._vosk_downloading = False

        # Shared lazy open-source Piper neural TTS state (offline human-like voice) + phrase cache
        self._piper_lock = threading.Lock()
        self._piper_voice = None
        self._piper_last_fail = 0.0
        self._piper_downloading = False
        self._tts_cache: dict[str, Tuple[bytes, str]] = {}

    # ── Speech-to-Text ───────────────────────────────────

    _mic_cache_idx: Optional[int] = None
    _mic_cache_ts: float = 0.0

    @classmethod
    def clear_mic_cache(cls) -> None:
        cls._mic_cache_idx = None
        cls._mic_cache_ts = 0.0

    @classmethod
    def get_laptop_mic_index(cls) -> Optional[int]:
        """
        Find the index of an active input-capable microphone (USB, Bluetooth/PipeWire, or built-in).
        Only considers devices with maxInputChannels > 0 so output-only speakers are never selected.
        Cached briefly so PortAudio doesn't re-probe ALSA PCM aliases every listen cycle.
        """
        from config import MICROPHONE_INDEX
        if MICROPHONE_INDEX is not None:
            return MICROPHONE_INDEX

        if cls._mic_cache_idx is not None and (time.time() - cls._mic_cache_ts) < 15.0:
            return cls._mic_cache_idx

        try:
            import pyaudio
            p = pyaudio.PyAudio()
            try:
                chosen: Optional[int] = None
                try:
                    info = p.get_default_input_device_info()
                    if info and int(info.get("maxInputChannels", 0)) > 0 and "index" in info:
                        chosen = int(info["index"])
                except Exception:
                    pass

                if chosen is None:
                    input_devices = []
                    for idx in range(p.get_device_count()):
                        try:
                            dev = p.get_device_info_by_index(idx)
                            if int(dev.get("maxInputChannels", 0)) > 0:
                                input_devices.append((idx, str(dev.get("name", "")).lower()))
                        except Exception:
                            continue

                    for kw in ("usb", "pnp", "headset", "bluetooth", "bluez", "microphone", "pulse", "pipewire", "default"):
                        for idx, name_lower in input_devices:
                            if kw in name_lower:
                                chosen = idx
                                break
                        if chosen is not None:
                            break

                    if chosen is None and input_devices:
                        chosen = input_devices[0][0]

                if chosen is not None:
                    cls._mic_cache_idx = chosen
                    cls._mic_cache_ts = time.time()
                    return chosen
            finally:
                p.terminate()
        except Exception:
            pass

        return 1 if sys.platform == "win32" else None


    # ── Local Offline Vosk STT (0 Tokens) ───────────────────

    def warm_up_vosk_async(self) -> None:
        """Download and load the offline Vosk model in a background thread without blocking wake word."""
        if self._vosk_model is not None or self._vosk_downloading:
            return
        if (time.time() - self._vosk_last_fail) < 300.0:
            return
        self._vosk_downloading = True

        def _worker():
            try:
                if self._get_vosk_model(allow_download=True) is not None:
                    print("[WAKE WORD] Local offline Vosk detector active (0 API tokens used while listening)")
            finally:
                self._vosk_downloading = False

        threading.Thread(target=_worker, name="ARGUS-Vosk-Warmup", daemon=True).start()

    def _get_vosk_model(self, allow_download: bool = False):
        """Load the lightweight local Vosk model (downloading only when allow_download=True)."""
        if self._vosk_model is not None:
            return self._vosk_model

        with self._vosk_lock:
            if self._vosk_model is not None:
                return self._vosk_model
            if (time.time() - self._vosk_last_fail) < 300.0:
                return None

            try:
                from vosk import Model, SetLogLevel  # type: ignore

                SetLogLevel(-1)
            except ImportError:
                self._vosk_last_fail = time.time()
                return None

            model_dir = Path(VOSK_MODEL_DIR)
            if not (model_dir / "conf").exists():
                if not allow_download:
                    return None
                models_root = model_dir.parent
                models_root.mkdir(parents=True, exist_ok=True)
                url = f"https://alphacephei.com/vosk/models/{VOSK_MODEL_NAME}.zip"
                tmp_zip = models_root / f"{VOSK_MODEL_NAME}.zip.tmp"
                try:
                    print(f"[SpeechManager] Downloading local 0-token Vosk model ({VOSK_MODEL_NAME})...")
                    req = urllib.request.Request(url, headers={"User-Agent": "ARGUS/1.0"})
                    with urllib.request.urlopen(req, timeout=180) as resp, open(tmp_zip, "wb") as out:
                        shutil.copyfileobj(resp, out, length=65536)
                    with zipfile.ZipFile(tmp_zip, "r") as zf:
                        zf.extractall(models_root)
                    print(f"[SpeechManager] Vosk offline model ready at {model_dir}")
                except Exception as exc:
                    print(f"[SpeechManager] Vosk model download skipped ({exc})")
                    self._vosk_last_fail = time.time()
                    return None
                finally:
                    try:
                        if tmp_zip.exists():
                            tmp_zip.unlink()
                    except OSError:
                        pass

            if not (model_dir / "conf").exists():
                self._vosk_last_fail = time.time()
                return None

            try:
                self._vosk_model = Model(str(model_dir))
                return self._vosk_model
            except Exception as exc:
                print(f"[SpeechManager] Vosk model load notice: {exc}")
                self._vosk_last_fail = time.time()
                return None

    def transcribe_vosk(self, audio: sr.AudioData) -> Optional[str]:
        """Transcribe AudioData 100% locally using Vosk (0 API tokens / 0 internet)."""
        model = self._get_vosk_model(allow_download=False)
        if model is None:
            self.warm_up_vosk_async()
            return None

        try:
            from vosk import KaldiRecognizer  # type: ignore

            pcm16 = audio.get_raw_data(convert_rate=16000, convert_width=2)
            rec = KaldiRecognizer(model, 16000)
            rec.AcceptWaveform(pcm16)
            result = json.loads(rec.FinalResult() or "{}")
            text = str(result.get("text", "")).strip()
            return text or None
        except Exception as exc:
            print(f"[SpeechManager] Vosk transcription notice: {exc}")
            return None

    def _transcribe_groq(self, audio: sr.AudioData) -> Optional[str]:
        """Transcribe audio using Groq Whisper Large V3 Turbo (only when command active)."""
        if not self.groq_client:
            return None
        try:
            t0 = time.time()
            wav_bytes = audio.get_wav_data()
            audio_buffer = io.BytesIO(wav_bytes)
            audio_buffer.name = "voice.wav"

            res = self.groq_client.audio.transcriptions.create(
                file=audio_buffer,
                model=WHISPER_MODEL,
                language="en",
                prompt="ARGUS smart glasses voice commands: scene, currency, rupees, OCR, text, obstacle, objects, notes, time, date.",
                temperature=0.0,
                timeout=5.0,
            )
            elapsed = time.time() - t0
            transcript = res.text.strip()
            if transcript:
                print(f"  ⚡ Groq Whisper transcribed in {elapsed:.2f}s: \"{transcript}\"")
                return transcript
        except Exception as e:
            print(f"[SpeechManager] Groq Whisper failed ({e}), falling back...")
        return None


    def listen(self) -> Tuple[Optional[str], Optional[str]]:
        """
        Listen for speech via the system microphone.
        Returns (transcript, error_message). One will always be None.
        """
        if sr is None or self.recognizer is None:
            return None, "Microphone fallback requires the Pipecat runtime or SpeechRecognition."
        try:
            mic_idx = self.get_laptop_mic_index()
            mic_kwargs = {"device_index": mic_idx} if mic_idx is not None else {}

            with sr.Microphone(**mic_kwargs) as source:
                # Quick ambient noise check and threshold clamp so noise spikes cannot deafen speech
                self.recognizer.dynamic_energy_threshold = False
                self.recognizer.adjust_for_ambient_noise(source, duration=0.18)
                self.recognizer.energy_threshold = max(60, min(self.recognizer.energy_threshold, 450))

                audio = self.recognizer.listen(
                    source,
                    timeout=self.listen_timeout,
                    phrase_time_limit=self.phrase_time_limit,
                )

            # Step 1: Ultra-fast Groq Whisper Turbo
            groq_text = self._transcribe_groq(audio)
            if groq_text:
                return groq_text, None

            # Step 2: Free offline local Vosk fallback (0 API tokens, works offline)
            vosk_text = self.transcribe_vosk(audio)
            if vosk_text:
                return vosk_text, None

            # Step 3: Fallback to Google Web Speech API
            transcript = self.recognizer.recognize_google(audio)
            return transcript.strip(), None

        except OSError:
            return None, "Microphone not found. Please check your audio input device."
        except Exception as e:
            err_name = type(e).__name__
            if err_name == "WaitTimeoutError":
                return None, "No speech detected. Please try again."
            if err_name == "UnknownValueError":
                return None, "Could not understand the audio. Please speak clearly."
            if err_name == "RequestError":
                return None, f"Speech recognition service error: {e}"
            return None, f"Unexpected speech error: {e}"

    def check_microphone(self) -> bool:
        """Check whether a microphone is available."""
        try:
            if sr is not None:
                mic_list = sr.Microphone.list_microphone_names()
                return len(mic_list) > 0
            import pyaudio  # type: ignore

            pa = pyaudio.PyAudio()
            try:
                return pa.get_device_count() > 0
            finally:
                pa.terminate()
        except Exception:
            return False

    # ── Text-to-Speech (Open-Source Piper Neural -> Edge-TTS Fallback) ──

    def warm_up_piper_async(self) -> None:
        """Download and load the Piper neural voice in a background daemon thread without blocking TTS."""
        if self._piper_voice is not None or self._piper_downloading:
            return
        if (time.time() - self._piper_last_fail) < 300.0:
            return
        self._piper_downloading = True

        def _worker():
            try:
                if self._get_piper_voice(allow_download=True) is not None:
                    self.synthesize_best("Yes, I'm listening.")
            finally:
                self._piper_downloading = False

        threading.Thread(target=_worker, name="ARGUS-Piper-Warmup", daemon=True).start()

    def _get_piper_voice(self, allow_download: bool = False):
        """Load the MIT-licensed Piper neural ONNX voice (downloading only when allow_download=True)."""
        if self._piper_voice is not None:
            return self._piper_voice

        with self._piper_lock:
            if self._piper_voice is not None:
                return self._piper_voice
            if (time.time() - self._piper_last_fail) < 300.0:
                return None

            try:
                from piper import PiperVoice  # type: ignore
            except ImportError:
                self._piper_last_fail = time.time()
                return None

            model_dir = Path(PIPER_MODEL_DIR)
            onnx_path = model_dir / f"{PIPER_VOICE_MODEL}.onnx"
            json_path = model_dir / f"{PIPER_VOICE_MODEL}.onnx.json"

            if not (onnx_path.exists() and json_path.exists()):
                if not allow_download:
                    return None
                model_dir.mkdir(parents=True, exist_ok=True)
                onnx_url, json_url = _piper_voice_urls(PIPER_VOICE_MODEL)
                try:
                    print(f"[SpeechManager] Downloading open-source Piper voice ({PIPER_VOICE_MODEL})...")
                    for url, dest in ((json_url, json_path), (onnx_url, onnx_path)):
                        tmp = Path(f"{dest}.tmp")
                        req = urllib.request.Request(url, headers={"User-Agent": "ARGUS/1.0"})
                        with urllib.request.urlopen(req, timeout=240) as resp, open(tmp, "wb") as out:
                            shutil.copyfileobj(resp, out, length=65536)
                        tmp.replace(dest)
                    print(f"[SpeechManager] Open-source neural voice ready: {onnx_path.name}")
                except Exception as exc:
                    print(f"[SpeechManager] Piper voice download skipped ({exc})")
                    self._piper_last_fail = time.time()
                    return None

            try:
                self._piper_voice = PiperVoice.load(str(onnx_path))
                return self._piper_voice
            except Exception as exc:
                print(f"[SpeechManager] Piper voice load notice: {exc}")
                self._piper_last_fail = time.time()
                return None

    def synthesize_piper(self, text: str) -> Optional[bytes]:
        """Synthesize natural offline speech as normalized WAV bytes via open-source Piper."""
        if not text or not text.strip():
            return None
        # Piper English voice models cannot pronounce Devanagari script; let Edge-TTS handle Hindi
        if any("\u0900" <= char <= "\u097f" for char in text):
            return None

        voice = self._get_piper_voice(allow_download=False)
        if voice is None:
            self.warm_up_piper_async()
            return None

        try:
            buf = io.BytesIO()
            with wave.open(buf, "wb") as wav_file:
                try:
                    from piper import SynthesisConfig  # type: ignore

                    syn_cfg = SynthesisConfig(
                        volume=max(0.8, min(1.8, TTS_VOLUME / 100.0)),
                        length_scale=1.0,
                        noise_scale=0.667,
                        noise_w_scale=0.8,
                        normalize_audio=True,
                    )
                    voice.synthesize_wav(text, wav_file, syn_config=syn_cfg)
                except ImportError:
                    voice.synthesize_wav(text, wav_file)
            return _prepend_wav_silence(buf.getvalue(), pad_ms=60)
        except Exception as exc:
            print(f"[SpeechManager] Piper synthesis notice: {exc}")
            return None

    def synthesize_best(self, text: str) -> Optional[Tuple[bytes, str]]:
        """
        Synthesize speech using the cleanest available neural TTS engine.
        Caches frequent short prompts (e.g. 'Yes, I'm listening.') for 0ms reply latency.
        Returns (audio_bytes, file_extension) or None if all neural engines fail.
        """
        if not text or not text.strip():
            return None

        clean_key = text.strip()
        cached = self._tts_cache.get(clean_key)
        if cached is not None:
            return cached

        engine = TTS_ENGINE.lower().strip()
        if engine == "espeak":
            return None

        result: Optional[Tuple[bytes, str]] = None
        if engine in {"auto", "piper"}:
            wav_bytes = self.synthesize_piper(text)
            if wav_bytes:
                result = (wav_bytes, ".wav")
            elif engine == "piper":
                return None

        if result is None and engine in {"auto", "edge"}:
            mp3_bytes = self.synthesize(text)
            if mp3_bytes:
                result = (mp3_bytes, ".mp3")

        if result is not None and len(clean_key) <= 64 and len(self._tts_cache) < 32:
            self._tts_cache[clean_key] = result
        return result
        return None

    def synthesize(self, text: str) -> Optional[bytes]:
        """
        Convert text to speech audio bytes (MP3 format via Edge-TTS).
        Returns raw MP3 bytes or None on failure.
        """
        if not text or not text.strip():
            return None

        try:
            # Run the async edge-tts in a sync context
            audio_bytes = self._run_tts(text)
            return audio_bytes
        except Exception as e:
            print(f"[SpeechManager] TTS synthesis failed: {e}")
            return None

    def _run_tts(self, text: str) -> bytes:
        """Run edge-tts synthesis, handling event loop safely."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop and loop.is_running():
            # We're inside an existing event loop — run in a thread
            result = [None]
            exception = [None]

            def _worker():
                try:
                    result[0] = asyncio.run(self._async_synthesize(text))
                except Exception as e:
                    exception[0] = e

            thread = threading.Thread(target=_worker)
            thread.start()
            thread.join(timeout=30)
            if exception[0]:
                raise exception[0]
            return result[0]
        else:
            return asyncio.run(self._async_synthesize(text))

    async def _async_synthesize(self, text: str) -> bytes:
        """Async edge-tts synthesis returning MP3 bytes when edge_tts is installed."""
        if edge_tts is None:
            raise RuntimeError("edge_tts package not installed; using local Piper TTS")
        # Detect Devanagari / Hindi characters and use natural Indian Hindi voice
        selected_voice = self.tts_voice
        if any('\u0900' <= char <= '\u097f' for char in text):
            selected_voice = "hi-IN-SwaraNeural"

        communicate = edge_tts.Communicate(
            text=text,
            voice=selected_voice,
            rate=self.tts_rate,
        )
        audio_data = b""
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                audio_data += chunk["data"]
        return audio_data
