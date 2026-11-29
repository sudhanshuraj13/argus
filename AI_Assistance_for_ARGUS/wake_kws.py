"""Zero-token local wake-word spotter and Silero VAD front-end using sherpa-onnx.

Replaces Vosk's generic full-vocabulary decoder and speech_recognition energy
thresholds with an INT8 Zipformer KWS model tuned specifically for "Hey ARGUS"
/ "ARGUS" (~0.6% CPU on Pi 4, 0 API tokens while idle) paired with Silero VAD
so mic reads never hang or misclassify phrases like "you are gust".
"""

from __future__ import annotations

import io
import os
import pathlib
import tarfile
import tempfile
import urllib.request
import wave
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
import sherpa_onnx

try:
    from . import config as argus_config
except ImportError:  # pragma: no cover - direct sys.path import in RaspberryPiBackend
    import config as argus_config  # type: ignore[no-redef]


KWS_MODEL_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/kws-models/"
    "sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01.tar.bz2"
)
SILERO_VAD_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx"
)
SILERO_VAD_FALLBACK_URL = (
    "https://raw.githubusercontent.com/snakers4/silero-vad/master/src/silero_vad/data/silero_vad.onnx"
)

DEFAULT_SAMPLE_RATE = 16000
DEFAULT_KEYWORDS: tuple[tuple[str, float, float, str], ...] = (
    ("HEY ARGUS", 1.5, 0.20, "@HEY_ARGUS"),
    ("OKAY ARGUS", 1.5, 0.22, "@OKAY_ARGUS"),
    ("HI ARGUS", 1.5, 0.22, "@HI_ARGUS"),
    ("ARGUS", 1.2, 0.25, "@ARGUS"),
)


@dataclass(frozen=True, slots=True)
class KeywordSpec:
    """Normalized sherpa-onnx keyword entry."""

    phrase: str
    bpe_tokens: str
    boosting_score: float
    trigger_threshold: float
    tag: str


def generate_chime_wav(sample_rate: int = DEFAULT_SAMPLE_RATE, duration_ms: int = 55) -> bytes:
    """Synthesize a crisp two-tone rising acknowledgement chime (55ms WAV)."""
    total_samples = max(1, int(sample_rate * (duration_ms / 1000.0)))
    half = total_samples // 2
    t1 = np.arange(half, dtype=np.float32) / sample_rate
    t2 = np.arange(total_samples - half, dtype=np.float32) / sample_rate

    tone1 = np.sin(2.0 * np.pi * 880.0 * t1)
    tone2 = np.sin(2.0 * np.pi * 1318.5 * t2)
    wave_f32 = np.concatenate([tone1, tone2])

    # Smooth fade-in and fade-out to avoid Bluetooth codec clicks
    fade_len = min(len(wave_f32) // 4, max(8, int(sample_rate * 0.008)))
    if fade_len > 0:
        ramp = np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
        wave_f32[:fade_len] *= ramp
        wave_f32[-fade_len:] *= ramp[::-1]

    pcm16 = np.clip(wave_f32 * 0.28 * 32767.0, -32768.0, 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def _load_vocab(tokens_path: pathlib.Path) -> set[str]:
    """Read token symbols from sherpa-onnx tokens.txt."""
    if not tokens_path.exists():
        raise FileNotFoundError(f"Missing KWS tokens file: {tokens_path}")
    vocab: set[str] = set()
    for line in tokens_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if parts:
            vocab.add(parts[0])
    return vocab


def encode_bpe_keyword(phrase: str, tokens_path: pathlib.Path) -> str:
    """Encode an uppercase English phrase into space-separated BPE symbols."""
    vocab = _load_vocab(tokens_path)
    encoded_pieces: list[str] = []
    words = [w for w in phrase.strip().upper().split() if w]
    if not words:
        raise ValueError("Keyword phrase must contain at least one word")

    for word in words:
        surface = "\u2581" + word
        idx = 0
        while idx < len(surface):
            match: str | None = None
            for end in range(len(surface), idx, -1):
                candidate = surface[idx:end]
                if candidate in vocab:
                    match = candidate
                    break
            if match is None:
                raise ValueError(
                    f"Cannot encode substring {surface[idx:]!r} of {phrase!r} with {tokens_path}"
                )
            encoded_pieces.append(match)
            idx += len(match)
    return " ".join(encoded_pieces)


def build_argus_keywords_file(
    model_dir: pathlib.Path,
    phrases: Sequence[tuple[str, float, float, str]] = DEFAULT_KEYWORDS,
    out_path: pathlib.Path | None = None,
) -> pathlib.Path:
    """Generate a sherpa-onnx keywords file for ARGUS wake phrases."""
    tokens_path = model_dir / "tokens.txt"
    vocab = _load_vocab(tokens_path)
    target = out_path or (model_dir / "keywords_argus.txt")

    lines: list[str] = []
    seen_lines: set[str] = set()
    for phrase, boost, threshold, tag in phrases:
        bpe = encode_bpe_keyword(phrase, tokens_path)
        entry = f"{bpe} :{boost:.2f}:{threshold:.2f} {tag}"
        if entry not in seen_lines:
            lines.append(entry)
            seen_lines.add(entry)
        # Alternate split (`▁ AR G US`) improves recall for varied accents when tokens exist
        if "ARGUS" in phrase.upper() and all(sym in vocab for sym in ("\u2581", "AR", "G", "US")):
            alt = bpe.replace("\u2581A R G US", "\u2581 AR G US")
            alt_entry = f"{alt} :{boost:.2f}:{threshold:.2f} {tag}_ALT"
            if alt != bpe and alt_entry not in seen_lines:
                lines.append(alt_entry)
                seen_lines.add(alt_entry)

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target


def _download_file(url: str, destination: pathlib.Path, retries: int = 3) -> None:
    """Download a binary file atomically over HTTPS with retries and periodic progress."""
    import time

    destination.parent.mkdir(parents=True, exist_ok=True)
    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        fd, tmp_name = tempfile.mkstemp(prefix=".argus_dl_", dir=str(destination.parent))
        os.close(fd)
        tmp_path = pathlib.Path(tmp_name)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "ARGUS/1.0"})
            with urllib.request.urlopen(req, timeout=180) as resp, tmp_path.open("wb") as out:
                total = int(resp.headers.get("Content-Length") or 0)
                downloaded = 0
                next_report = 0.1
                print(
                    f"[ARGUS] Downloading {destination.name} ({total / (1024 * 1024):.1f} MB)..."
                    if total
                    else f"[ARGUS] Downloading {destination.name}..."
                )
                while chunk := resp.read(65536):
                    out.write(chunk)
                    downloaded += len(chunk)
                    if total > 0 and (downloaded / total) >= next_report:
                        pct = min(100, int((downloaded * 100) / total))
                        print(f"[ARGUS]   {destination.name}: {pct}% ({downloaded / (1024 * 1024):.1f}/{total / (1024 * 1024):.1f} MB)")
                        next_report += 0.2
            os.replace(tmp_path, destination)
            print(f"[ARGUS] Downloaded {destination.name}")
            return
        except Exception as exc:
            last_exc = exc
            tmp_path.unlink(missing_ok=True)
            if attempt < retries:
                print(f"[ARGUS] Download retry {attempt}/{retries - 1} for {destination.name}: {exc}")
                time.sleep(2.0)
    if last_exc is not None:
        raise last_exc


def _resolve_kws_onnx_paths(model_dir: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path, pathlib.Path]:
    """Find required Zipformer INT8 ONNX files inside the extracted KWS model directory."""
    tokens = model_dir / "tokens.txt"
    encoders = sorted(model_dir.glob("encoder-*.int8.onnx")) or sorted(model_dir.glob("encoder-*.onnx"))
    decoders = sorted(model_dir.glob("decoder-*.int8.onnx")) or sorted(model_dir.glob("decoder-*.onnx"))
    joiners = sorted(model_dir.glob("joiner-*.int8.onnx")) or sorted(model_dir.glob("joiner-*.onnx"))
    if not tokens.exists() or not encoders or not decoders or not joiners:
        raise FileNotFoundError(
            f"Incomplete KWS model files in {model_dir}; expected tokens.txt and encoder/decoder/joiner ONNX files"
        )
    return tokens, encoders[0], decoders[0], joiners[0]


def ensure_sherpa_models(
    model_dir: pathlib.Path | None = None,
    vad_path: pathlib.Path | None = None,
) -> tuple[pathlib.Path, pathlib.Path]:
    """Ensure KWS Zipformer INT8 model directory and Silero VAD ONNX exist locally."""
    kws_dir = pathlib.Path(model_dir or argus_config.SHERPA_KWS_MODEL_DIR)
    vad_file = pathlib.Path(vad_path or argus_config.SILERO_VAD_MODEL_PATH)

    if not vad_file.exists() or vad_file.stat().st_size < 100_000:
        try:
            _download_file(SILERO_VAD_URL, vad_file)
        except Exception as exc:
            print(f"[ARGUS] Primary Silero VAD download failed ({exc}), trying mirror...")
            _download_file(SILERO_VAD_FALLBACK_URL, vad_file)

    try:
        _resolve_kws_onnx_paths(kws_dir)
    except FileNotFoundError:
        archive_path = kws_dir.parent / f"{kws_dir.name}.tar.bz2"
        _download_file(KWS_MODEL_URL, archive_path)
        try:
            with tarfile.open(archive_path, "r:bz2") as tf:
                tf.extractall(kws_dir.parent)
        finally:
            archive_path.unlink(missing_ok=True)
        _resolve_kws_onnx_paths(kws_dir)

    return kws_dir, vad_file


class SherpaWakeDetector:
    """Zero-token local wake-word spotter and Silero VAD utterance trimmer."""

    def __init__(
        self,
        model_dir: pathlib.Path | str | None = None,
        vad_path: pathlib.Path | str | None = None,
        keywords_file: pathlib.Path | str | None = None,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        num_threads: int = 2,
        vad_threshold: float = 0.5,
        min_silence_duration: float = 0.35,
        min_speech_duration: float = 0.15,
        max_speech_duration: float = 15.0,
    ) -> None:
        resolved_dir, resolved_vad = ensure_sherpa_models(
            pathlib.Path(model_dir) if model_dir else None,
            pathlib.Path(vad_path) if vad_path else None,
        )
        tokens, encoder, decoder, joiner = _resolve_kws_onnx_paths(resolved_dir)
        kw_path = (
            pathlib.Path(keywords_file)
            if keywords_file
            else build_argus_keywords_file(resolved_dir)
        )

        self.sample_rate = sample_rate
        self.kws = sherpa_onnx.KeywordSpotter(
            tokens=str(tokens),
            encoder=str(encoder),
            decoder=str(decoder),
            joiner=str(joiner),
            keywords_file=str(kw_path),
            num_threads=num_threads,
            sample_rate=int(sample_rate),
            feature_dim=80,
        )
        self._kws_stream = self.kws.create_stream()

        silero_cfg = sherpa_onnx.SileroVadModelConfig(
            model=str(resolved_vad),
            threshold=vad_threshold,
            min_silence_duration=min_silence_duration,
            min_speech_duration=min_speech_duration,
            window_size=512,
            max_speech_duration=max_speech_duration,
        )
        vad_cfg = sherpa_onnx.VadModelConfig(
            silero_vad=silero_cfg,
            sample_rate=sample_rate,
            num_threads=1,
            provider="cpu",
            debug=False,
        )
        self.vad = sherpa_onnx.VoiceActivityDetector(vad_cfg, buffer_size_in_seconds=30)
        self._vad_offset = 0
        self._vad_window = 512

    @property
    def vad_speech_active(self) -> bool:
        """Return True when Silero VAD currently detects active speech."""
        return bool(self.vad.is_speech_detected())

    def reset(self) -> None:
        """Reset KWS stream and Silero VAD buffers."""
        self.kws.reset_stream(self._kws_stream)
        self.vad.reset()

    def _feed_vad(self, samples_f32: np.ndarray) -> None:
        """Feed audio into Silero VAD in 512-sample frames required by ONNX state."""
        idx = 0
        step = self._vad_window
        total = len(samples_f32)
        while idx + step <= total:
            self.vad.accept_waveform(samples_f32[idx : idx + step])
            idx += step
        if idx < total:
            padded = np.zeros(step, dtype=np.float32)
            padded[: total - idx] = samples_f32[idx:]
            self.vad.accept_waveform(padded)

    def process_pcm16(self, pcm_bytes: bytes, run_vad: bool = True) -> str | None:
        """Feed 16kHz mono PCM16 bytes through local KWS (and optionally Silero VAD).

        Returns the matched wake tag (e.g. '@HEY_ARGUS') or None.
        """
        if not pcm_bytes:
            return None
        samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        if run_vad:
            self._feed_vad(samples)

        self._kws_stream.accept_waveform(self.sample_rate, samples)
        detected: str | None = None
        while self.kws.is_ready(self._kws_stream):
            self.kws.decode_stream(self._kws_stream)
            result = self.kws.get_result(self._kws_stream)
            if result:
                detected = result.strip()
                self.kws.reset_stream(self._kws_stream)
                break
        return detected

    def pop_vad_segments(self) -> list[np.ndarray]:
        """Drain completed Silero VAD speech segments from the internal queue."""
        segments: list[np.ndarray] = []
        while not self.vad.empty():
            seg = self.vad.front
            segments.append(np.asarray(seg.samples, dtype=np.float32))
            self.vad.pop()
        return segments

    def detect_and_capture_from_chunks(
        self,
        chunks: Iterable[bytes],
        max_post_wake_secs: float = 10.0,
    ) -> tuple[str, bytes] | None:
        """Process finite PCM16 chunks, trigger on wake keyword, and capture post-wake speech."""
        self.reset()
        max_post_bytes = int(self.sample_rate * 2 * max_post_wake_secs)
        detected_kw: str | None = None
        post_wake = bytearray()
        saw_post_speech = False
        trailing_silence_chunks = 0

        for chunk in chunks:
            if not chunk:
                continue
            hit = self.process_pcm16(chunk)
            if detected_kw is None:
                if hit:
                    detected_kw = hit
                    self.pop_vad_segments()
                continue

            post_wake.extend(chunk)
            if self.vad_speech_active:
                saw_post_speech = True
                trailing_silence_chunks = 0
            elif saw_post_speech:
                trailing_silence_chunks += 1
                if trailing_silence_chunks >= 3:
                    break

            if len(post_wake) >= max_post_bytes:
                break

        if detected_kw is None:
            return None
        return detected_kw, bytes(post_wake)
