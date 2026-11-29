"""Pipecat streaming voice pipeline and half-duplex Bluetooth echo gate for ARGUS.

Combines:
  - Zero-token local sherpa-onnx KWS + Silero VAD wake gate (`WakeGateProcessor`)
  - Silero VAD utterance boundary detection (`VADProcessor`)
  - Streaming Groq Whisper STT -> Groq Qwen 3 tool-calling LLM -> sentence-by-sentence Piper TTS
  - Half-duplex echo suppression (`BotStartedSpeakingFrame` / `BotStoppedSpeakingFrame` + cooldown)
"""

from __future__ import annotations

import asyncio
import io
import os
import pathlib
import sys
import threading
import time
import wave
from typing import Any, Callable, Sequence

import numpy as np
from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    CancelFrame,
    EndFrame,
    Frame,
    InputAudioRawFrame,
    InterruptionFrame,
    LLMMessagesAppendFrame,
    OutputAudioRawFrame,
    TTSSpeakFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import WorkerRunner
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.processors.audio.vad_processor import VADProcessor
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.groq.llm import GroqLLMService
from pipecat.services.groq.stt import GroqSTTService
from pipecat.services.piper.tts import PiperTTSService
from pipecat.transports.local.audio import LocalAudioTransport, LocalAudioTransportParams

AI_ASSISTANCE_DIR = pathlib.Path(__file__).resolve().parents[3] / "AI_Assistance_for_ARGUS"
if str(AI_ASSISTANCE_DIR) not in sys.path:
    sys.path.insert(0, str(AI_ASSISTANCE_DIR))

import config as ai_config  # noqa: E402
from speech import _piper_voice_urls  # noqa: E402
from wake_kws import SherpaWakeDetector, _download_file, generate_chime_wav  # noqa: E402


ARGUS_BLIND_SYSTEM_PROMPT = (
    f"You are ARGUS, a warm, calm, human-like companion built into smart glasses for {ai_config.ARGUS_USER_NAME}, "
    "who is blind. Speak like a trusted friend and Jarvis-style assistant walking beside them: use natural contractions, "
    "lead with any immediate safety hazard or obstacle first, give plain directions like 'to your left', 'on your right', "
    "or 'straight ahead', and answer concisely in 1 to 3 natural spoken sentences. Never use markdown, bullet points, "
    "numbered lists, emojis, or robotic phrasing. When visual information, currency, text reading, obstacle distance, or "
    "Chrome assistant actions are needed, use your tools instead of guessing."
)


def _wav_to_pcm16(wav_bytes: bytes) -> tuple[bytes, int, int]:
    """Extract raw PCM16 frames, sample rate, and channel count from a WAV buffer."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        return wf.readframes(wf.getnframes()), wf.getframerate(), wf.getnchannels()


def _resample_pcm16(pcm_bytes: bytes, src_rate: int, dst_rate: int) -> bytes:
    """Resample mono PCM16 bytes linearly from src_rate to dst_rate."""
    if src_rate == dst_rate or not pcm_bytes:
        return pcm_bytes
    src = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32)
    if src.size == 0:
        return pcm_bytes
    dst_len = max(1, int(round(src.size * (dst_rate / float(src_rate)))))
    x_old = np.linspace(0.0, 1.0, num=src.size, endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=dst_len, endpoint=False)
    resampled = np.interp(x_new, x_old, src)
    return np.clip(resampled, -32768.0, 32767.0).astype(np.int16).tobytes()


def build_wake_greeting_phrases(user_name: str | None = None) -> list[str]:
    """Return natural Jarvis / Hey Google style personalized wake acknowledgments."""
    name = (user_name or ai_config.ARGUS_USER_NAME or "there").strip()
    return [
        f"Hey {name}, how may I help you?",
        f"Yes {name}, I'm listening.",
        f"Hey {name}, what can I do for you?",
        f"Right here, {name}. What's up?",
    ]


def synthesize_wake_greetings(
    user_name: str | None = None,
    piper_dir: pathlib.Path | None = None,
    voice_name: str | None = None,
    target_sample_rate: int = 24000,
) -> list[tuple[bytes, int, int, float]]:
    """Pre-synthesize personalized wake replies in RAM for zero-latency playback."""
    resolved_dir = piper_dir or pathlib.Path(ai_config.PIPER_MODEL_DIR)
    resolved_voice = voice_name or ai_config.PIPER_VOICE_MODEL
    onnx_path = resolved_dir / f"{resolved_voice}.onnx"
    if not onnx_path.exists():
        return []

    try:
        from piper import PiperVoice
    except ImportError:
        return []

    try:
        voice = PiperVoice.load(str(onnx_path))
    except Exception as exc:
        print(f"[WAKE GREETING] Could not load PiperVoice for pre-cache: {exc}")
        return []

    cached: list[tuple[bytes, int, int, float]] = []
    for phrase in build_wake_greeting_phrases(user_name):
        try:
            buf = io.BytesIO()
            with wave.open(buf, "wb") as wf:
                voice.synthesize_wav(phrase, wf)
            pcm, sr, ch = _wav_to_pcm16(buf.getvalue())
            if sr != target_sample_rate:
                pcm = _resample_pcm16(pcm, sr, target_sample_rate)
                sr = target_sample_rate
            duration_secs = len(pcm) / float(max(1, sr * ch * 2))
            cached.append((pcm, sr, ch, duration_secs))
        except Exception as exc:
            print(f"[WAKE GREETING] Failed to synthesize '{phrase}': {exc}")
    return cached


class WakeGateProcessor(FrameProcessor):
    """Gate raw microphone frames behind local KWS wake word and Bluetooth half-duplex lock."""

    def __init__(
        self,
        detector: Any | None = None,
        wake_window_secs: float = 10.0,
        follow_up_secs: float = 6.0,
        echo_cooldown_secs: float = 0.30,
        bot_speaking_timeout_secs: float = 12.0,
        play_chime: bool = True,
        out_sample_rate: int = 24000,
        wake_greetings: Sequence[tuple[bytes, int, int, float]] | None = None,
        clock: Callable[[], float] | None = None,
        on_wake: Callable[[str], None] | None = None,
    ) -> None:
        super().__init__()
        self._detector = detector
        self._wake_window_secs = wake_window_secs
        self._follow_up_secs = follow_up_secs
        self._echo_cooldown_secs = echo_cooldown_secs
        self._bot_speaking_timeout_secs = bot_speaking_timeout_secs
        self._play_chime = play_chime
        self._out_sample_rate = out_sample_rate
        self._wake_greetings = list(wake_greetings) if wake_greetings else []
        self._greeting_cursor = 0
        self._clock = clock or time.monotonic
        self._on_wake = on_wake

        self._awake = False
        self._awake_until = 0.0
        self._bot_speaking = False
        self._bot_speaking_since = 0.0
        self._echo_cooldown_until = 0.0

    @property
    def is_awake(self) -> bool:
        """Return True while the gate is allowing user speech downstream to STT."""
        if self._awake and self._clock() >= self._awake_until and not self._bot_speaking:
            self._awake = False
            self._awake_until = 0.0
            if self._detector is not None and hasattr(self._detector, "reset"):
                self._detector.reset()
            print("[WAKE GATE] Wake window expired -> sleeping (KWS reset)")
        return self._awake

    @property
    def bot_speaking(self) -> bool:
        """Return True while TTS playback is active."""
        return self._bot_speaking

    def debug_state(self) -> dict[str, Any]:
        """Expose live gate state for /health diagnostics."""
        now = self._clock()
        return {
            "awake": self.is_awake,
            "bot_speaking": self._bot_speaking,
            "echo_cooldown_remaining_secs": round(max(0.0, self._echo_cooldown_until - now), 2),
            "cached_greetings": len(self._wake_greetings),
        }

    def set_wake_greetings(self, greetings: Sequence[tuple[bytes, int, int, float]]) -> None:
        """Install pre-synthesized PCM16 wake greetings."""
        self._wake_greetings = list(greetings)
        self._greeting_cursor = 0

    def open_wake_window(self, duration_secs: float | None = None, reason: str = "external") -> None:
        """Open the speech gate for `duration_secs` (or default wake window)."""
        ttl = duration_secs if duration_secs is not None else self._wake_window_secs
        self._awake = True
        self._awake_until = self._clock() + ttl
        if self._on_wake and reason.startswith("kws:"):
            self._on_wake(reason.split(":", 1)[1])

    def close_wake_window(self) -> None:
        """Immediately return the gate to zero-token local KWS sleep."""
        self._awake = False
        self._awake_until = 0.0
        if self._detector is not None and hasattr(self._detector, "reset"):
            self._detector.reset()

    def _get_detector(self) -> Any:
        if self._detector is None:
            self._detector = SherpaWakeDetector()
        return self._detector

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)

        if isinstance(frame, BotStartedSpeakingFrame):
            self._bot_speaking = True
            self._bot_speaking_since = self._clock()
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, BotStoppedSpeakingFrame):
            self._bot_speaking = False
            self._bot_speaking_since = 0.0
            now = self._clock()
            self._echo_cooldown_until = now + self._echo_cooldown_secs
            if self._awake:
                self._awake_until = max(self._awake_until, now + self._follow_up_secs)
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, (CancelFrame, InterruptionFrame)):
            if self._bot_speaking:
                self._bot_speaking = False
                self._bot_speaking_since = 0.0
                self._echo_cooldown_until = self._clock() + self._echo_cooldown_secs
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, (UserStartedSpeakingFrame, UserStoppedSpeakingFrame)) and self._awake:
            self._awake_until = max(self._awake_until, self._clock() + self._follow_up_secs)
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, InputAudioRawFrame) and direction == FrameDirection.DOWNSTREAM:
            now = self._clock()
            if (
                self._bot_speaking
                and self._bot_speaking_since > 0.0
                and (now - self._bot_speaking_since) >= self._bot_speaking_timeout_secs
            ):
                print("[WAKE GATE] Watchdog cleared stuck _bot_speaking lock")
                self._bot_speaking = False
                self._bot_speaking_since = 0.0

            # Half-duplex guard for Bluetooth HFP/A2DP speaker output on Pi 4
            if self._bot_speaking or now < self._echo_cooldown_until:
                return

            if not self.is_awake:
                detector = self._get_detector()
                try:
                    keyword = detector.process_pcm16(frame.audio, run_vad=False)
                except TypeError:
                    keyword = detector.process_pcm16(frame.audio)
                if not keyword:
                    return

                self.open_wake_window(duration_secs=self._wake_window_secs, reason=f"kws:{keyword}")
                print(f"[WAKE WORD] sherpa-onnx heard: '{keyword}'")
                if self._play_chime:
                    if self._wake_greetings:
                        pcm, greet_sr, channels, dur_secs = self._wake_greetings[
                            self._greeting_cursor % len(self._wake_greetings)
                        ]
                        self._greeting_cursor += 1
                        self._echo_cooldown_until = now + dur_secs + 0.30
                        self._awake_until = max(self._awake_until, now + dur_secs + self._wake_window_secs)
                        await self.push_frame(
                            OutputAudioRawFrame(audio=pcm, sample_rate=greet_sr, num_channels=channels),
                            FrameDirection.DOWNSTREAM,
                        )
                    else:
                        pcm, chime_sr, channels = _wav_to_pcm16(
                            generate_chime_wav(sample_rate=self._out_sample_rate, duration_ms=55)
                        )
                        await self.push_frame(
                            OutputAudioRawFrame(audio=pcm, sample_rate=chime_sr, num_channels=channels),
                            FrameDirection.DOWNSTREAM,
                        )
                return

            await self.push_frame(frame, direction)
            return

        await self.push_frame(frame, direction)


def _ensure_piper_voice_atomic(voice_name: str, piper_dir: pathlib.Path) -> None:
    """Ensure Piper ONNX and JSON config exist completely before PiperTTSService loads them."""
    piper_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = piper_dir / f"{voice_name}.onnx"
    json_path = piper_dir / f"{voice_name}.onnx.json"
    onnx_url, json_url = _piper_voice_urls(voice_name)

    if onnx_path.exists() and onnx_path.stat().st_size < 1_000_000:
        onnx_path.unlink(missing_ok=True)
    if json_path.exists() and json_path.stat().st_size < 100:
        json_path.unlink(missing_ok=True)

    if not onnx_path.exists():
        _download_file(onnx_url, onnx_path)
    if not json_path.exists():
        _download_file(json_url, json_path)


def _create_default_tts() -> FrameProcessor:
    """Create PiperTTSService for local offline sentence-streaming TTS."""
    piper_dir = pathlib.Path(ai_config.PIPER_MODEL_DIR)
    _ensure_piper_voice_atomic(ai_config.PIPER_VOICE_MODEL, piper_dir)
    return PiperTTSService(
        download_dir=piper_dir,
        settings=PiperTTSService.Settings(voice=ai_config.PIPER_VOICE_MODEL),
    )


def trim_context_messages(context: LLMContext, max_messages: int = 16) -> None:
    """Keep a bounded sliding window of recent messages without splitting tool pairs."""
    messages = context.get_messages() if hasattr(context, "get_messages") else getattr(context, "messages", None)
    if not isinstance(messages, list) or len(messages) <= max_messages:
        return
    start_idx = len(messages) - max_messages
    while start_idx < len(messages) and messages[start_idx].get("role") == "tool":
        start_idx += 1
    if start_idx > 0:
        del messages[:start_idx]


class ContextTrimProcessor(FrameProcessor):
    """Trim LLMContext before each LLM turn so multi-command sessions never bloat."""

    def __init__(self, context: LLMContext, max_messages: int = 16) -> None:
        super().__init__()
        self._context = context
        self._max_messages = max_messages

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if direction == FrameDirection.DOWNSTREAM:
            trim_context_messages(self._context, max_messages=self._max_messages)
        await self.push_frame(frame, direction)


class PipecatVoiceRuntime:
    """Orchestrates the Pipecat audio pipeline cleanly inside FastAPI lifespan or CLI."""

    def __init__(
        self,
        groq_api_key: str | None = None,
        detector: Any | None = None,
        tools: Sequence[FunctionSchema] | None = None,
        tool_handlers: dict[str, Callable[..., Any]] | None = None,
        system_prompt: str = ARGUS_BLIND_SYSTEM_PROMPT,
        input_device_index: int | None = None,
        output_device_index: int | None = None,
        input_processor: FrameProcessor | None = None,
        output_processor: FrameProcessor | None = None,
        stt_processor: FrameProcessor | None = None,
        llm_processor: FrameProcessor | None = None,
        tts_processor: FrameProcessor | None = None,
        use_vad: bool = True,
    ) -> None:
        self._groq_api_key = groq_api_key or ai_config.GROQ_API_KEY or os.getenv("GROQ_API_KEY", "")
        self._detector = detector
        self._tools = list(tools) if tools else []
        self._tool_handlers = dict(tool_handlers) if tool_handlers else {}
        self._system_prompt = system_prompt
        self._input_device_index = input_device_index if input_device_index is not None else ai_config.MICROPHONE_INDEX
        self._output_device_index = output_device_index

        self._input_processor = input_processor
        self._output_processor = output_processor
        self._stt_processor = stt_processor
        self._llm_processor = llm_processor
        self._tts_processor = tts_processor
        self._use_vad = use_vad

        self.wake_gate: WakeGateProcessor | None = None
        self.context: LLMContext | None = None
        self.task: PipelineWorker | None = None
        self._runner: WorkerRunner | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._stop_requested = False

    @property
    def is_running(self) -> bool:
        """Return True when the Pipecat background runtime thread is active."""
        return bool(self._thread and self._thread.is_alive() and not self._stop_requested)

    def build_task(self) -> PipelineWorker:
        """Assemble the Pipecat pipeline and wrap it in a non-expiring PipelineWorker."""
        if not self._groq_api_key and (self._stt_processor is None or self._llm_processor is None):
            raise ValueError("GROQ_API_KEY is required when using real GroqSTTService / GroqLLMService")

        transport: LocalAudioTransport | None = None
        if self._input_processor is None or self._output_processor is None:
            transport = LocalAudioTransport(
                LocalAudioTransportParams(
                    audio_in_enabled=(self._input_processor is None),
                    audio_in_sample_rate=16000,
                    audio_in_channels=1,
                    audio_out_enabled=(self._output_processor is None),
                    audio_out_sample_rate=24000,
                    audio_out_channels=1,
                    input_device_index=self._input_device_index,
                    output_device_index=self._output_device_index,
                )
            )

        audio_in = self._input_processor or transport.input()  # type: ignore[union-attr]
        audio_out = self._output_processor or transport.output()  # type: ignore[union-attr]

        boot_t0 = time.monotonic()
        tts = self._tts_processor or _create_default_tts()
        cached_greetings: list[tuple[bytes, int, int, float]] = []
        if self._tts_processor is None and ai_config.WAKE_REPLY_STYLE == "jarvis":
            cached_greetings = synthesize_wake_greetings(
                user_name=ai_config.ARGUS_USER_NAME,
                piper_dir=pathlib.Path(ai_config.PIPER_MODEL_DIR),
                voice_name=ai_config.PIPER_VOICE_MODEL,
                target_sample_rate=24000,
            )
            if cached_greetings:
                print(
                    f"[WAKE GREETING] Pre-cached {len(cached_greetings)} Jarvis replies "
                    f"for '{ai_config.ARGUS_USER_NAME}' in {time.monotonic() - boot_t0:.2f}s"
                )

        self.wake_gate = WakeGateProcessor(
            detector=self._detector,
            play_chime=bool(ai_config.WAKE_WORD_CHIME),
            out_sample_rate=24000,
            wake_greetings=cached_greetings,
        )
        if self._detector is None and self._stt_processor is None:
            t_kws = time.monotonic()
            print("[PIPECAT] Loading sherpa-onnx KWS + Silero VAD...")
            self.wake_gate._get_detector()
            print(f"[PIPECAT] sherpa-onnx KWS + Silero VAD ready in {time.monotonic() - t_kws:.2f}s.")

        stt = self._stt_processor or GroqSTTService(
            api_key=self._groq_api_key,
            settings=GroqSTTService.Settings(model=ai_config.WHISPER_MODEL),
        )
        llm = self._llm_processor or GroqLLMService(
            api_key=self._groq_api_key,
            settings=GroqLLMService.Settings(
                model=ai_config.GROQ_TEXT_MODEL,
                system_instruction=self._system_prompt,
                temperature=0.4,
            ),
        )
        for name, handler in self._tool_handlers.items():
            if hasattr(llm, "register_function"):
                llm.register_function(name, handler)

        tools_schema: ToolsSchema | Any = (
            ToolsSchema(standard_tools=self._tools) if self._tools else []
        )
        context_kwargs: dict[str, Any] = {
            "messages": [],
        }
        if self._tools:
            context_kwargs["tools"] = tools_schema
        self.context = LLMContext(**context_kwargs)

        user_params = LLMUserAggregatorParams(
            user_turn_stop_timeout=8.0,
            empty_user_turn=None,
        )
        context_pair = LLMContextAggregatorPair(self.context, user_params=user_params)
        context_trim = ContextTrimProcessor(self.context, max_messages=16)

        stages: list[FrameProcessor] = [audio_in, self.wake_gate]
        if self._use_vad:
            stages.append(
                VADProcessor(
                    vad_analyzer=SileroVADAnalyzer(
                        params=VADParams(confidence=0.6, start_secs=0.15, stop_secs=0.2)
                    )
                )
            )
        stages.extend(
            [
                stt,
                context_pair.user(),
                context_trim,
                llm,
                tts,
                audio_out,
                context_pair.assistant(),
            ]
        )

        pipeline = Pipeline(stages)
        self.task = PipelineWorker(
            pipeline,
            params=PipelineParams(
                allow_interruptions=True,
                enable_metrics=False,
                enable_usage_metrics=False,
            ),
            idle_timeout_secs=None,
            cancel_on_idle_timeout=False,
        )
        return self.task

    async def run(self) -> None:
        """Run the assembled pipeline until stopped or cancelled."""
        self._loop = asyncio.get_running_loop()
        try:
            if self.task is None:
                self.build_task()
            assert self.task is not None
            self._runner = WorkerRunner(handle_sigint=False)
            await self._runner.add_workers(self.task)
            print("[PIPECAT] Voice pipeline live — listening for 'Hey ARGUS' (0 API tokens while idle)")
            await self._runner.run()
        finally:
            self._loop = None

    def start_background(self, on_exit: Callable[[], None] | None = None) -> None:
        """Start the Pipecat pipeline on a dedicated daemon thread."""
        if self._thread and self._thread.is_alive():
            return
        self._stop_requested = False

        def _worker() -> None:
            try:
                asyncio.run(self.run())
            except Exception as exc:
                if not self._stop_requested:
                    print(f"[PIPECAT] Runtime exited with error: {exc}")
            finally:
                if on_exit is not None:
                    try:
                        on_exit()
                    except Exception:
                        pass

        self._thread = threading.Thread(target=_worker, daemon=True, name="argus-pipecat")
        self._thread.start()

    async def speak_text(self, text: str, interrupt: bool = True) -> None:
        """Enqueue direct spoken TTS text onto the live Pipecat output pipeline."""
        if self.task is None or not text or not text.strip():
            return
        frames: list[Frame] = []
        if interrupt:
            frames.append(InterruptionFrame())
        frames.append(TTSSpeakFrame(text=text.strip()))
        await self.task.queue_frames(frames)

    def speak_text_threadsafe(self, text: str, interrupt: bool = False) -> bool:
        """Submit direct TTS speech from synchronous FastAPI handlers or sensor threads."""
        if not self.is_running or self._loop is None or self.task is None or self._loop.is_closed():
            return False
        fut = asyncio.run_coroutine_threadsafe(self.speak_text(text, interrupt=interrupt), self._loop)
        fut.result(timeout=15.0)
        return True

    async def inject_user_prompt(self, prompt: str, interrupt: bool = True) -> None:
        """Push an instruction prompt directly into LLM context (for ESP32 button presses)."""
        if self.task is None or not prompt.strip():
            return
        frames: list[Frame] = []
        if interrupt:
            frames.append(InterruptionFrame())
        frames.append(
            LLMMessagesAppendFrame(
                messages=[{"role": "user", "content": prompt.strip()}],
                run_llm=True,
            )
        )
        await self.task.queue_frames(frames)

    def open_listen_window(self, duration_secs: float = 10.0) -> None:
        """Temporarily open the wake gate without waiting for voice wake word."""
        if self.wake_gate is not None:
            self.wake_gate.open_wake_window(duration_secs=duration_secs, reason="button")

    async def stop(self) -> None:
        """Gracefully terminate the Pipecat pipeline task."""
        self._stop_requested = True
        if self.task is None:
            return
        try:
            await self.task.queue_frame(EndFrame())
        except Exception:
            await self.task.cancel()

    def stop_background(self, timeout: float = 5.0) -> None:
        """Stop the background runtime thread cleanly during FastAPI shutdown."""
        self._stop_requested = True
        if self._loop is not None and not self._loop.is_closed() and self.task is not None:
            try:
                fut = asyncio.run_coroutine_threadsafe(self.stop(), self._loop)
                fut.result(timeout=timeout)
            except Exception:
                pass
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)
