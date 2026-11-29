"""Unit and pipeline tests for Phase 2 Pipecat core, WakeGateProcessor, and echo suppression."""

from __future__ import annotations

import asyncio
import pathlib
import sys
from typing import Any
from unittest.mock import MagicMock

import pytest

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
BACKEND_DIR = ROOT_DIR / "RaspberryPiBackend"
AI_DIR = ROOT_DIR / "AI_Assistance_for_ARGUS"
for p in (ROOT_DIR, BACKEND_DIR, AI_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    CancelFrame,
    EndFrame,
    Frame,
    InputAudioRawFrame,
    OutputAudioRawFrame,
    StartFrame,
    TTSSpeakFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import WorkerRunner
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor


class _FrameCollector(FrameProcessor):
    """Test helper capturing downstream and upstream frames."""

    def __init__(self) -> None:
        super().__init__()
        self.downstream: list[Frame] = []
        self.upstream: list[Frame] = []

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if direction == FrameDirection.DOWNSTREAM:
            self.downstream.append(frame)
        else:
            self.upstream.append(frame)
        await self.push_frame(frame, direction)


def test_wake_gate_drops_idle_audio_and_wakes_with_chime() -> None:
    from app.services.pipecat_agent import WakeGateProcessor

    fake_detector = MagicMock()
    # First chunk: no wake word; second chunk: wake hit!
    fake_detector.process_pcm16.side_effect = [None, "@HEY_ARGUS", None]

    gate = WakeGateProcessor(
        detector=fake_detector,
        wake_window_secs=5.0,
        follow_up_secs=5.0,
        echo_cooldown_secs=0.25,
        play_chime=True,
    )
    collector = _FrameCollector()

    async def scenario() -> None:
        worker = PipelineWorker(
            Pipeline([gate, collector]),
            params=PipelineParams(enable_metrics=False, enable_usage_metrics=False),
            idle_timeout_secs=None,
            cancel_on_idle_timeout=False,
        )
        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(worker)
        run_task = asyncio.create_task(runner.run())
        await asyncio.sleep(0.05)

        pcm = b"\x01\x00" * 1600
        # 1. Idle audio must be blocked downstream (0 API tokens)
        await worker.queue_frame(InputAudioRawFrame(audio=pcm, sample_rate=16000, num_channels=1))
        await asyncio.sleep(0.03)
        assert not any(isinstance(f, InputAudioRawFrame) for f in collector.downstream)
        assert gate.is_awake is False

        # 2. Wake keyword detected -> emits 55ms OutputAudioRawFrame chime at 24kHz + opens gate
        await worker.queue_frame(InputAudioRawFrame(audio=pcm, sample_rate=16000, num_channels=1))
        await asyncio.sleep(0.03)
        assert gate.is_awake is True
        chime_frames = [f for f in collector.downstream if isinstance(f, OutputAudioRawFrame)]
        assert chime_frames and chime_frames[0].sample_rate == 24000

        # 3. Post-wake audio flows downstream
        collector.downstream.clear()
        await worker.queue_frame(InputAudioRawFrame(audio=pcm, sample_rate=16000, num_channels=1))
        await asyncio.sleep(0.03)
        assert any(isinstance(f, InputAudioRawFrame) for f in collector.downstream)

        await worker.queue_frame(EndFrame())
        await asyncio.wait_for(run_task, timeout=2.0)

    asyncio.run(scenario())


def test_wake_gate_suppresses_mic_while_bot_speaks_and_keeps_followup() -> None:
    from app.services.pipecat_agent import WakeGateProcessor

    fake_detector = MagicMock()
    fake_detector.process_pcm16.return_value = None
    now = [100.0]

    gate = WakeGateProcessor(
        detector=fake_detector,
        wake_window_secs=5.0,
        follow_up_secs=6.0,
        echo_cooldown_secs=0.3,
        play_chime=False,
        clock=lambda: now[0],
    )
    gate.open_wake_window(reason="test")
    collector = _FrameCollector()

    async def scenario() -> None:
        worker = PipelineWorker(
            Pipeline([gate, collector]),
            params=PipelineParams(enable_metrics=False, enable_usage_metrics=False),
            idle_timeout_secs=None,
            cancel_on_idle_timeout=False,
        )
        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(worker)
        run_task = asyncio.create_task(runner.run())
        await asyncio.sleep(0.05)

        pcm = b"\x02\x00" * 1600
        # Bot starts speaking (upstream notification from output transport -> gate)
        await collector.push_frame(BotStartedSpeakingFrame(), FrameDirection.UPSTREAM)
        await asyncio.sleep(0.03)
        assert gate.bot_speaking is True

        # Mic audio during TTS playback MUST be suppressed (not pushed downstream, not fed to KWS)
        collector.downstream.clear()
        await worker.queue_frame(InputAudioRawFrame(audio=pcm, sample_rate=16000, num_channels=1))
        await asyncio.sleep(0.03)
        assert not any(isinstance(f, InputAudioRawFrame) for f in collector.downstream)
        fake_detector.process_pcm16.assert_not_called()

        # Bot stops speaking -> echo cooldown 0.3s, still suppresses during cooldown
        await collector.push_frame(BotStoppedSpeakingFrame(), FrameDirection.UPSTREAM)
        await asyncio.sleep(0.03)
        assert gate.bot_speaking is False
        now[0] = 100.15
        await worker.queue_frame(InputAudioRawFrame(audio=pcm, sample_rate=16000, num_channels=1))
        await asyncio.sleep(0.03)
        assert not any(isinstance(f, InputAudioRawFrame) for f in collector.downstream)

        # Past cooldown, follow-up window stays awake so blind user can reply naturally
        now[0] = 100.50
        await worker.queue_frame(InputAudioRawFrame(audio=pcm, sample_rate=16000, num_channels=1))
        await asyncio.sleep(0.03)
        assert any(isinstance(f, InputAudioRawFrame) for f in collector.downstream)

        # Past follow-up window -> returns to zero-token sleep
        now[0] = 110.0
        collector.downstream.clear()
        await worker.queue_frame(InputAudioRawFrame(audio=pcm, sample_rate=16000, num_channels=1))
        await asyncio.sleep(0.03)
        assert not any(isinstance(f, InputAudioRawFrame) for f in collector.downstream)
        assert gate.is_awake is False

        await worker.queue_frame(EndFrame())
        await asyncio.wait_for(run_task, timeout=2.0)

    asyncio.run(scenario())


def test_pipecat_runtime_builds_and_stops_cleanly_with_injected_mocks() -> None:
    from app.services.pipecat_agent import ARGUS_BLIND_SYSTEM_PROMPT, PipecatVoiceRuntime

    assert "blind" in ARGUS_BLIND_SYSTEM_PROMPT.lower()
    assert "left" in ARGUS_BLIND_SYSTEM_PROMPT.lower()

    class _DummyPassThrough(FrameProcessor):
        async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
            await super().process_frame(frame, direction)
            await self.push_frame(frame, direction)

    fake_detector = MagicMock()
    fake_detector.process_pcm16.return_value = None
    in_proc = _DummyPassThrough()
    out_collector = _FrameCollector()

    runtime = PipecatVoiceRuntime(
        groq_api_key="test-key",
        detector=fake_detector,
        input_processor=in_proc,
        output_processor=out_collector,
        stt_processor=_DummyPassThrough(),
        llm_processor=_DummyPassThrough(),
        tts_processor=_DummyPassThrough(),
        use_vad=False,
    )

    async def scenario() -> None:
        task = runtime.build_task()
        assert runtime.task is task
        runner_task = asyncio.create_task(runtime.run())
        await asyncio.sleep(0.05)
        await runtime.speak_text("Path ahead looks clear.")
        await asyncio.sleep(0.05)
        await runtime.stop()
        await asyncio.wait_for(runner_task, timeout=2.0)

        assert any(
            isinstance(f, TTSSpeakFrame) and f.text == "Path ahead looks clear."
            for f in out_collector.downstream
        )
        assert any(isinstance(f, (EndFrame, CancelFrame)) for f in out_collector.downstream)

    asyncio.run(scenario())


def test_voice_engine_delegates_to_registered_pipeline_speaker() -> None:
    from app.services.voice import VoiceEngine

    spoken: list[str] = []
    engine = VoiceEngine()
    engine.enabled = True
    engine.set_pipeline_speaker(spoken.append)
    try:
        engine.speak("Careful, step down ahead.")
    finally:
        engine.set_pipeline_speaker(None)

    assert spoken == ["Careful, step down ahead."]


def test_voice_engine_falls_back_when_pipeline_speaker_returns_false(monkeypatch) -> None:
    import speech as ai_speech
    from app.services.voice import VoiceEngine

    engine = VoiceEngine()
    engine.enabled = True
    fake_mgr = MagicMock()
    fake_mgr.synthesize_best.return_value = (b"RIFF_FAKE_WAV", ".wav")
    played: list[tuple[bytes, str]] = []

    monkeypatch.setattr(engine, "_get_speech_manager", lambda: fake_mgr)
    monkeypatch.setattr(
        ai_speech,
        "play_audio_bytes",
        lambda b, suffix=".wav", volume=100: played.append((b, suffix)) or True,
    )

    engine.set_pipeline_speaker(lambda _text: False)
    try:
        engine.speak("This is a 100 rupee note.")
    finally:
        engine.set_pipeline_speaker(None)

    assert played == [(b"RIFF_FAKE_WAV", ".wav")]


def test_wake_gate_resets_kws_on_timeout_and_recovers_stuck_bot_speaking() -> None:
    from pipecat.frames.frames import BotStartedSpeakingFrame, OutputAudioRawFrame
    from app.services.pipecat_agent import WakeGateProcessor

    now = [10.0]
    detector = MagicMock()
    detector.process_pcm16.side_effect = ["@HEY_ARGUS", None, "@HEY_ARGUS"]
    gate = WakeGateProcessor(
        detector=detector,
        wake_window_secs=5.0,
        bot_speaking_timeout_secs=8.0,
        play_chime=True,
        wake_greetings=[(b"\x01\x00" * 240, 24000, 1, 0.01)],
        clock=lambda: now[0],
    )
    collector = _FrameCollector()

    async def scenario() -> None:
        pipeline = Pipeline([gate, collector])
        worker = PipelineWorker(
            pipeline,
            params=PipelineParams(allow_interruptions=True, enable_metrics=False, enable_usage_metrics=False),
            idle_timeout_secs=None,
            cancel_on_idle_timeout=False,
        )
        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(worker)
        run_task = asyncio.create_task(runner.run())
        await asyncio.sleep(0.05)

        pcm = b"\x01\x00" * 1600
        # 1. Trigger wake word -> should emit personalized PCM greeting
        await worker.queue_frame(InputAudioRawFrame(audio=pcm, sample_rate=16000, num_channels=1))
        await asyncio.sleep(0.03)
        assert gate.is_awake is True
        assert any(isinstance(f, OutputAudioRawFrame) and f.audio == b"\x01\x00" * 240 for f in collector.downstream)

        # 2. Simulate bot speaking without BotStoppedSpeakingFrame, then advance past watchdog
        await collector.push_frame(BotStartedSpeakingFrame(), FrameDirection.UPSTREAM)
        await asyncio.sleep(0.03)
        assert gate.bot_speaking is True

        now[0] += 9.0  # past 8s watchdog AND past 5s wake window
        await worker.queue_frame(InputAudioRawFrame(audio=pcm, sample_rate=16000, num_channels=1))
        await asyncio.sleep(0.03)

        # Watchdog cleared _bot_speaking, expired wake window reset detector, and KWS is ready again!
        assert gate.bot_speaking is False
        assert detector.reset.call_count >= 1

        # 3. Subsequent wake word triggers again cleanly
        await worker.queue_frame(InputAudioRawFrame(audio=pcm, sample_rate=16000, num_channels=1))
        await asyncio.sleep(0.03)
        assert gate.is_awake is True

        await worker.queue_frame(EndFrame())
        await asyncio.wait_for(run_task, timeout=2.0)

    asyncio.run(scenario())


def test_wake_greeting_phrases_and_context_trimming() -> None:
    from pipecat.processors.aggregators.llm_context import LLMContext
    from app.services.pipecat_agent import build_wake_greeting_phrases, trim_context_messages

    phrases = build_wake_greeting_phrases("Sudhanshu")
    assert len(phrases) == 4
    assert any("Sudhanshu" in p for p in phrases)
    assert any("how may I help you" in p for p in phrases)

    msgs = [{"role": "user", "content": f"u{i}"} for i in range(18)]
    msgs.append({"role": "assistant", "content": "", "tool_calls": [{"id": "1"}]})
    msgs.append({"role": "tool", "content": "ok", "tool_call_id": "1"})
    msgs.append({"role": "assistant", "content": "done"})
    ctx = LLMContext(messages=msgs)
    trim_context_messages(ctx, max_messages=4)
    kept = ctx.get_messages()
    assert len(kept) <= 4
    assert kept[0]["role"] != "tool"
