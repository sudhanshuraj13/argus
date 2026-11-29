# ARGUS Pipecat + Sherpa-ONNX Migration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `apex-engineering`, `gravitas`, `gravitas-python`, `gravitas-highstakes`, and `subagent-driven-development` / `executing-plans` task-by-task. Steps use checkbox (`- [ ]`) syntax.

**Goal:** Migrate ARGUS from `SpeechRecognition` + `Vosk` + `LangGraph` turn-by-turn blocking loops to a low-latency, blind-first **Pipecat (`1.17.0`) + Silero VAD + `sherpa-onnx` (`2.0.3`) Keyword Spotter + Piper Streaming TTS** voice agent while pruning unused legacy files and `.venv` package bloat.

**Architecture:** `LocalAudioTransport` streams 16 kHz PCM from `KDM-99 BigBang` (PipeWire) through `SileroVAD` and a custom `SherpaWakeGateProcessor` (0 API tokens while idle). On `"Hey ARGUS"`, a 50 ms chime plays, Groq Whisper transcribes only the trimmed speech segment, `GroqLLMService` (`qwen/qwen3.8-27b`) dispatches specialist tools (`VisionScene`, `Currency`, `OCR`, `Objects`, `Notes`, `Browser`, `LiDARState`), and Piper speaks sentence-by-sentence with half-duplex Bluetooth echo protection and button/LiDAR frame injection from FastAPI.

**Tech Stack:** Python 3.13 (`arm64` Linux & `win_amd64`), `pipecat-ai[local,groq,piper]>=1.17.0`, `sherpa-onnx>=2.0.3`, `onnxruntime>=1.24.3`, `fastapi`, `ultralytics` (`yolo11n.pt`, `best.pt`), `pytesseract`.

**Spec:** `.apex/artifacts/02-contracts.md`

## Global Constraints
- Raspberry Pi 4 ARM64 + Python 3.13 compatibility mandatory (prebuilt `aarch64` / `py3-none` wheels only).
- Push target is strictly `argus-pi` (`pi-lightweight -> main`); never push to `origin`.
- Do NOT use `pipecat-ai-flows==1.4.0` (pins `pipecat-ai<1.5.0`); use `pipecat-ai 1.17.0` native tool calling + custom `FrameProcessor`s.
- Zero cloud API calls while waiting for `"Hey ARGUS"`.
- Preserve all ESP32 camera (`ESP32_Glasses/`), LiDAR/button (`ESP32_LiDAR/`), Chrome extension (`Voice Agent/`), and offline YOLO/OCR endpoints.

## Review Focus
- Bluetooth HFP self-interruption (`KDM-99 BigBang` mic picks up Piper speaker output and loops).
- Single-breath commands (`"Hey ARGUS, what's ahead?"`) losing the post-wake clause when transitioning from Wake Gate to STT.
- First-boot cold start when `sherpa-onnx` (~5.3 MB) or Piper voice (~60 MB) is still downloading over slow Wi-Fi.
- Button trigger race (`/ai/trigger/ocr`) colliding with an active voice conversation on PipeWire audio output.
- Offline fallback when Wi-Fi disconnects mid-walk (`YOLOv11n`, `best.pt`, `pytesseract`, local time/date/notes, Piper TTS).

---

### Phase 0: Checkpoint & Repository/Venv Cleanup (`gravitas-highstakes` Gate)
**Files audited for removal (pending explicit confirmation):**
- Unused files: `RaspberryPiBackend/app.py`, `RaspberryPiBackend/voice_bridge.py`, `AI_Assistance_for_ARGUS/run_headless.bat`, outdated docs (`AI_Assistance_for_ARGUS/ARGUS_SYSTEM_ARCHITECTURE.md`, `AI_Assistance_for_ARGUS/ARGUS_Technical_Report.md`, `AI_Assistance_for_ARGUS/README.md`), `RaspberryPiBackend/postman.json` (if unused), downloaded `models/vosk-*` cache after Phase 1 passes.
- Unused `.venv` packages (`easyocr`-only leftovers; keep `scipy`, `matplotlib`, `pandas`, `opencv-python` because `ultralytics` requires them): `easyocr`, `scikit-image`, `python-bidi`, `shapely`, `pyclipper`, `ninja`, `polars`, `polars-runtime-32`.

- [ ] **Step 1:** Obtain explicit user confirmation per `gravitas-highstakes`.
- [ ] **Step 2:** Remove confirmed unused files and uninstall bloated `.venv` packages (`pip uninstall -y ...`).
- [ ] **Step 3:** Verify `scripts/smoke_test.py` passes (`VERDICT: PASS`) after cleanup.

---

### Phase 1: Audio Front-End (`Silero VAD` + `sherpa-onnx` KWS Wake Gate + `50ms` Chime)
**Files:**
- Create: `AI_Assistance_for_ARGUS/wake_kws.py`
- Modify: `AI_Assistance_for_ARGUS/requirements.txt`, `AI_Assistance_for_ARGUS/config.py`, `setup_pi.sh`
- Test: `tests/test_wake_kws.py` + `scripts/smoke_test.py`

**Interfaces:**
- Produces: `SherpaWakeDetector.accept_pcm16(pcm: bytes) -> Optional[str]` and `SileroEndpointDetector` framing cleanly at 16 kHz.

- [ ] **Step 1:** Add `sherpa-onnx>=2.0.3` and `pipecat-ai[local,groq,piper]>=1.17.0` to `requirements.txt` (deferred removal of old libs until Phase 3 passes).
- [ ] **Step 2:** Write unit tests mocking PCM wake phrases (`"Hey ARGUS"`, `"Hey ARGUS describe the scene"`, background noise) -> run to verify failure (`RED`).
- [ ] **Step 3:** Implement `SherpaWakeDetector` loading `silero_vad.onnx` + `sherpa-onnx-kws-zipformer-en-gigaspeech-3.3M` with `keywords.txt` phoneme boost for `HEY ARGUS` / `ARGUS` (`0` API tokens).
- [ ] **Step 4:** Verify offline WAV/PCM unit tests pass (`GREEN`) + run `apex_ctl.py verify`.

---

### Phase 2: Pipecat Streaming Core + Half-Duplex Bluetooth Guard + Piper Sentence TTS
**Files:**
- Create: `RaspberryPiBackend/app/services/pipecat_agent.py`
- Modify: `RaspberryPiBackend/app/services/voice.py`, `RaspberryPiBackend/app/core/config.py`
- Test: `tests/test_pipecat_pipeline.py`

**Interfaces:**
- Consumes: `SherpaWakeDetector`, `SpeechManager` (`Piper` WAV synthesis / cached `chime.wav`).
- Produces: `PipecatVoiceRuntime.start()`, `stop()`, `speak_text(text: str)`, `inject_command(text: str)` with `tts_active` mic suppression flag.

- [ ] **Step 1:** Write async pipeline tests validating wake-gate frame filtering (non-wake `AudioRawFrame`s dropped before STT), 50 ms chime injection, sentence splitting, and echo-suppression guard during TTS (`RED`).
- [ ] **Step 2:** Build `PipecatVoiceRuntime` (`LocalAudioTransport` -> `SileroVADAnalyzer` -> `WakeGateProcessor` -> `GroqSTTService` -> LLM/Tools -> `PiperStreamingTTS` -> `LocalAudioTransport.output()`).
- [ ] **Step 3:** Run pipeline tests (`GREEN`) + verify `tts_active` stops self-interruption loops.

---

### Phase 3: Unified Blind-First Multi-Agent Tools, LiDAR Context & Hardware Button Bridge
**Files:**
- Create: `AI_Assistance_for_ARGUS/tools.py`
- Modify: `RaspberryPiBackend/app/routers/ai_assistant.py`, `RaspberryPiBackend/app/routers/distance.py`, `RaspberryPiBackend/app/routers/voice.py`, `RaspberryPiBackend/app/main.py`
- Remove: `AI_Assistance_for_ARGUS/agent_graph.py`, `RaspberryPiBackend/app/services/wake_word.py` (replaced cleanly), legacy `vosk`/`langchain-*`/`langgraph`/`SpeechRecognition` deps.

**Interfaces:**
- Produces: Registered specialist tools (`describe_scene_tool`, `identify_currency_tool`, `read_text_ocr_tool`, `locate_objects_tool`, `manage_notes_tool`, `browser_action_tool`, `get_lidar_distance_tool`) plus shared `WorldState` (latest LiDAR cm + timestamp).

- [ ] **Step 1:** Write FastAPI TestClient + tool-dispatch tests verifying `POST /ai/trigger/{ocr,currency,object,scene,voice}`, `POST /distance` updating `WorldState`, offline YOLO/Tesseract fallback, and `/voice/pending` queueing (`RED`).
- [ ] **Step 2:** Wire tools cleanly into `PipecatVoiceRuntime` and FastAPI lifespan (`main.py`), preserving instant offline button behavior without waiting for LLM.
- [ ] **Step 3:** Remove superseded `agent_graph.py` / `langgraph` / `vosk` / `SpeechRecognition` / `edge-tts` dependencies, update `README.md`, re-run full `scripts/smoke_test.py` + `pytest` + `apex_ctl.py verify`, and push to `argus-pi/main`.

---

### Phase 4: Raspberry Pi Live Hardware Validation (`KDM-99 BigBang` + `ESP32-CAM` + `ESP32_LiDAR`)
- [ ] **Step 1:** Pull on Pi, run `./setup_pi.sh` (or clean `.venv` install), verify `pip check`.
- [ ] **Step 2:** Test `"Hey ARGUS"` wake precision in quiet & noisy rooms, time wake-to-first-word latency (`target < 1.2s`), test all 3 ESP32 GPIO `12/13/14` buttons, LiDAR `"Careful..."` obstacle alerts, and Chrome extension browser commands.
