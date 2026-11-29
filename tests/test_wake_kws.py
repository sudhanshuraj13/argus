"""Unit tests for Phase 1 zero-token sherpa-onnx KWS + Silero VAD front-end."""

from __future__ import annotations

import io
import os
import pathlib
import sys
import wave

import numpy as np
import pytest

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
AI_DIR = ROOT_DIR / "AI_Assistance_for_ARGUS"
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(AI_DIR) not in sys.path:
    sys.path.insert(0, str(AI_DIR))


def _load_wav_pcm16(path: pathlib.Path) -> bytes:
    """Read a WAV file and resample/downmix to 16kHz mono PCM16 bytes."""
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
    if ch > 1:
        samples = samples.reshape(-1, ch).mean(axis=1)
    if sr != 16000:
        n_out = int(len(samples) * 16000 / sr)
        samples = np.interp(
            np.linspace(0, max(len(samples) - 1, 0), n_out),
            np.arange(len(samples)),
            samples,
        )
    return np.clip(samples, -32768, 32767).astype(np.int16).tobytes()


def test_generate_chime_wav_is_valid_55ms_pcm16() -> None:
    from AI_Assistance_for_ARGUS.wake_kws import generate_chime_wav

    wav_bytes = generate_chime_wav(sample_rate=16000, duration_ms=55)
    assert wav_bytes[:4] == b"RIFF"
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getframerate() == 16000
        assert wf.getsampwidth() == 2
        duration_ms = (wf.getnframes() / wf.getframerate()) * 1000.0
        assert 45.0 <= duration_ms <= 65.0


def test_encode_bpe_keyword_matches_model_vocab() -> None:
    from AI_Assistance_for_ARGUS.wake_kws import encode_bpe_keyword

    model_dir = AI_DIR / "models" / "sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01"
    tokens_path = model_dir / "tokens.txt"
    assert tokens_path.exists(), f"Missing model tokens file: {tokens_path}"

    assert encode_bpe_keyword("HELLO WORLD", tokens_path) == "▁HE LL O ▁WORLD"
    assert encode_bpe_keyword("HEY ARGUS", tokens_path) == "▁HE Y ▁A R G US"
    assert encode_bpe_keyword("ARGUS", tokens_path) == "▁A R G US"


def test_build_argus_keywords_file_creates_valid_keywords(tmp_path: pathlib.Path) -> None:
    from AI_Assistance_for_ARGUS.wake_kws import build_argus_keywords_file

    model_dir = AI_DIR / "models" / "sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01"
    out_file = tmp_path / "keywords_argus.txt"
    created = build_argus_keywords_file(model_dir=model_dir, out_path=out_file)

    assert created == out_file
    content = out_file.read_text(encoding="utf-8")
    assert "@HEY_ARGUS" in content
    assert "@ARGUS" in content
    assert "▁HE Y ▁A R G US" in content


def test_sherpa_wake_detector_fires_on_hey_argus_and_ignores_negative() -> None:
    from AI_Assistance_for_ARGUS.wake_kws import SherpaWakeDetector

    detector = SherpaWakeDetector()

    # Pure silence -> no wake trigger
    silence_chunk = b"\x00\x00" * 1600
    for _ in range(5):
        assert detector.process_pcm16(silence_chunk) is None
    assert detector.vad_speech_active is False

    # Feed real synthesized test WAVs if created, or synthesize via Windows SAPI if needed
    temp_dir = pathlib.Path(os.environ.get("TEMP", str(ROOT_DIR)))
    pos_wav = temp_dir / "test_hey_argus.wav"
    neg_wav = temp_dir / "test_negative.wav"
    if not pos_wav.exists() or not neg_wav.exists():
        pytest.skip("Synthesized SAPI test WAVs not present in TEMP")

    # Negative sample should never wake
    neg_pcm = _load_wav_pcm16(neg_wav) + (b"\x00\x00" * 8000)
    neg_hits = []
    for i in range(0, len(neg_pcm), 3200):
        hit = detector.process_pcm16(neg_pcm[i : i + 3200])
        if hit:
            neg_hits.append(hit)
    assert neg_hits == []

    # Positive sample ("Hey Argus, describe what is in front of me") must wake + keep post-wake speech
    pos_pcm = _load_wav_pcm16(pos_wav) + (b"\x00\x00" * 12800)
    chunks = [pos_pcm[i : i + 3200] for i in range(0, len(pos_pcm), 3200)]
    captured = detector.detect_and_capture_from_chunks(chunks, max_post_wake_secs=6.0)
    assert captured is not None
    keyword, post_wake_pcm = captured
    assert "ARGUS" in keyword
    # Post-wake utterance ("describe what is in front of me") must contain significant trimmed audio
    assert len(post_wake_pcm) >= 16000
