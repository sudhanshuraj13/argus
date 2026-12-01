# A.R.G.U.S. Technical Architecture

This document describes the end-to-end architecture, hardware protocols, streaming voice pipeline, REST/WebSocket contracts, and Chrome browser automation design of **A.R.G.U.S.**

---

## 1. High-Level System Architecture

A.R.G.U.S. uses a **hybrid edge–cloud architecture** that keeps safety-critical alerts and frequent visual tasks on local hardware, while invoking cloud vision-language and speech-to-text APIs only on demand.

```mermaid
flowchart TB
    subgraph Edge["Wearable Edge Hardware"]
        CAM["ESP32-CAM (OV2640)\nESP32_Glasses.ino"]
        LIDAR["ESP32 DevKit + TFMini Plus / TF-Luna\nESP32_LiDAR.ino"]
        GPIO["4 Physical Buttons\nGPIO 17, 27, 22, 23 (300 ms debounce)"]
        BUZ["Buzzer / Vibration Motor\nGPIO 4 (<=30 cm / <=80 cm)"]
        LIDAR --> BUZ
    end

    subgraph Hub["Raspberry Pi 4B Hub (RaspberryPiBackend + AI_Assistance_for_ARGUS)"]
        MAIN["app/main.py\nFastAPI + Uvicorn + argus-model-loader"]
        VIS["vision.py\nUSB-Serial AGJP Ring Buffer + 400x300 Resize"]
        YOLO["yolo_detector.py\nYOLO11n | best.pt | Tesseract/EasyOCR"]
        PIPE["pipecat_agent.py (Pipecat 1.17.0)\nsherpa-onnx -> WakeGateProcessor -> SileroVADAnalyzer\n-> ContextTrimProcessor -> GroqSTT/LLM -> PiperTTSService"]
        CAM -->|"USB-Serial 115200 baud (AGJP)"| VIS
        LIDAR -->|"HTTP POST /distance"| MAIN
        GPIO --> YOLO
        VIS --> YOLO
        VIS --> PIPE
        PIPE <--> MAIN
    end

    subgraph Cloud["Cloud Inference (HTTPS, On-Demand)"]
        GROQ["Groq API\nWhisper Large V3 Turbo + LLM"]
        NIM["qwen/qwen3.8-27b\n(Llama 3.2 Vision fallback)"]
    end

    subgraph Ext["Chrome Manifest V3 Extension (Voice Agent/)"]
        BG["background.ts\nchrome.alarms 24s Keepalive"]
        BR["BackendBridge.ts\n/voice/ws + 20s Ping"]
        PL["SitePlaybooks.ts + HttpAIProvider.ts\n+ RiskClassifier.ts"]
        CDP["CdpBrowserDriver.ts\nchrome.debugger AXTree + Trusted Input"]
        MAIN <-->|"WS /voice/ws"| BR
        BG --> BR --> PL --> CDP
    end

    PIPE --> GROQ
    VIS --> NIM
```

---

## 2. Hardware & Firmware Subsystems

### 2.1 ESP32-CAM (`ESP32_Glasses/`)
- **Primary Transport (USB-Serial):** Streams JPEG frames over `115200` baud serial using a framed `AGJP` packet (`"AGJP"` magic header + 4-byte little-endian `uint32` payload length + JPEG bytes).
- **CH340 Reset Protection:** `vision.py` opens the serial port with an RTS-before-DTR safe probe so opening `/dev/ttyUSB*` on the Raspberry Pi does not reset the ESP32-CAM.
- **In-Memory Ring Buffer:** Background reader keeps the latest valid JPEG frame in RAM, making trigger-time capture `0.00 s`.
- **Wi-Fi Toggle:** HTTP `/capture` remains available behind the compile-time `ENABLE_WIFI` flag in `ESP32_Glasses/config.h`.

### 2.2 ESP32 LiDAR Obstacle Node (`ESP32_LiDAR/`)
- Reads TFMini Plus / TF-Luna distance frames over UART2 (`GPIO16` RX2, `GPIO17` TX2, `115200` baud).
- Drives a local buzzer/vibration motor on `GPIO4`:
  - `1–30 cm`: Continuous alert (`*** CRITICAL DANGER ***`).
  - `31–80 cm`: Proportional pulsed alert (`80 ms` to `350 ms`, `*** OBSTACLE WARNING ***`).
  - `> 80 cm`: Alert off (`CLEAR`).
- Publishes distance telemetry to `POST /distance` on the Raspberry Pi backend independently of the alert loop.

---

## 3. Raspberry Pi Hub & Pipecat Voice Pipeline

### 3.1 Non-Blocking Startup (`RaspberryPiBackend/app/main.py`)
- FastAPI and the Pipecat pipeline start immediately on boot (`argus.service` via `systemd`).
- Heavy vision models (`yolo11n.pt`, `best.pt`, OCR engines) load asynchronously on a background daemon thread (`argus-model-loader`).
- `GET /health` exposes server readiness alongside `wake_gate` diagnostics.

### 3.2 Streaming Audio Pipeline (`pipecat_agent.py`)
1. **Wake-Word Gate:** `sherpa-onnx` keyword spotting listens locally for `"Hey Argus"` (`212.88 ms` mean decode). `WakeGateProcessor` opens the active gate, plays a rotating pre-cached Piper PCM16 greeting, and enforces a `12 s` `_bot_speaking` watchdog so multi-turn sessions recover cleanly.
2. **Voice Activity Detection:** `SileroVADAnalyzer` (`stop_secs=0.2`) segments spoken utterances.
3. **Speech-to-Text & Context:** Groq Whisper Large V3 Turbo transcribes speech; `ContextTrimProcessor` caps conversational history at `16` messages to stay within API limits.
4. **Routing & Vision Fallback:**
   - **Objects:** `yolo11n.pt` maps bounding boxes to `left` (`0–35%`), `ahead` (`35–65%`), and `right` (`65–100%`), escalating empty/ambiguous scenes to `qwen/qwen3.8-27b`.
   - **Currency:** `best.pt` (`mAP@50 = 0.936`, `mAP@50-95 = 0.826`, `P = 0.957`, `R = 0.858`, 8 classes) classifies Indian notes/coins locally at `conf = 0.18` and escalates uncertain frames to `qwen/qwen3.8-27b`.
   - **OCR:** Tesseract / EasyOCR extracts printed text locally, falling back to `qwen/qwen3.8-27b` for handwritten or low-contrast text.
   - **Scene Description:** `vision.py` downscales the latest `AGJP` frame to `400 x 300` and prompts `qwen/qwen3.8-27b` for a 1–2 sentence summary.
5. **Local TTS:** `PiperTTSService` synthesises PCM16 speech locally (`142.27 ms` mean), requiring zero cloud TTS calls.

---

## 4. Backend REST & WebSocket Endpoints

| Endpoint | Method | Purpose |
| :--- | :--- | :--- |
| `/health` | `GET` | Service status and `wake_gate` diagnostics |
| `/distance` | `POST` | Receives LiDAR readings and evaluates `≤ 80 cm` / `≤ 30 cm` alert flags |
| `/ai/trigger/{mode}` | `POST` | Triggers `objects`, `currency`, `ocr`, or `scene` pipeline and speaks result |
| `/voice/transcribe` | `POST` | Accepts audio upload and returns Groq Whisper transcript |
| `/voice/command` | `POST` | Enqueues a voice command for browser automation |
| `/voice/status/{task_id}` | `GET` | Returns task state (`404` for unknown IDs) |
| `/voice/confirm/{task_id}` | `POST` | Delivers user Approve/Deny decision for high-risk actions |
| `/voice/ws` | `WS` | Persistent bidirectional bridge to the Chrome MV3 extension |

---

## 5. Chrome MV3 Voice Agent (`Voice Agent/`)

- **Persistent Connection (`BackendBridge.ts` & `background.ts`):** Maintains `/voice/ws` with a `20 s` WebSocket ping and a `24 s` `chrome.alarms` keepalive so Chrome Manifest V3 service workers do not drop commands while idle.
- **Deterministic + LLM Planning (`SitePlaybooks.ts` & `HttpAIProvider.ts`):** Matches common workflows on YouTube, Amazon, Flipkart, Gmail, and Page Reader deterministically before falling back to LLM planning (sanitised with `stripThinkingTags`).
- **Safety Gating (`RiskClassifier.ts`):** Blocks forbidden actions (OTP/2FA/banking transfers) and pauses sensitive actions (purchases, sending emails, deletions) for explicit voice/UI confirmation.
- **Trusted Execution (`CdpBrowserDriver.ts`):** Attaches `chrome.debugger`, queries the Accessibility Tree (AXTree), and dispatches trusted `Input.dispatchMouseEvent` and `Input.insertText` events inside the user's live logged-in session.

---

## 6. Verification Summary

Verified via `pytest tests/` (`18 passed, 0 failed`), `npx tsc --noEmit` (`PASS`), boundary-value & fault-injection suites, and live Raspberry Pi + ESP32 hardware runs. Full numbers and trial logs are recorded in [REPORT_TEST_RESULTS.md](REPORT_TEST_RESULTS.md).
