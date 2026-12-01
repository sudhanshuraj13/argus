# A.R.G.U.S. — AI-Powered Responsive Glasses for Uplifting the Blind in Society

A.R.G.U.S. is a wearable, hybrid edge–cloud assistive platform built on **Raspberry Pi 4B**, **ESP32-CAM**, and **ESP32-LiDAR**. It combines offline obstacle sensing, on-device object/currency/OCR detection, a streaming **Pipecat** voice assistant (**sherpa-onnx** wake word + **Silero VAD** + **Groq Whisper** + **Piper ONNX TTS**), **Qwen3.8 27B** cloud vision reasoning, and a **Chrome Manifest V3** voice-controlled browser automation agent.

---

## System Architecture

A.R.G.U.S. separates safety-critical, low-latency tasks on the edge from on-demand cloud reasoning:

```mermaid
flowchart LR
    subgraph Wearable["Smart Glasses & Edge Nodes"]
        CAM["ESP32-CAM (OV2640)\nUSB-Serial AGJP @ 115200 baud\n(Wi-Fi /capture optional)"]
        LIDAR["TFMini Plus / TF-Luna LiDAR\n+ ESP32 DevKit (UART 115200)"]
        BTN["4 GPIO Push-Buttons\nVoice | Currency | Objects | OCR"]
        BUZ["Local Buzzer / Vibration\n<=30 cm Danger | <=80 cm Warning"]
        LIDAR --> BUZ
    end

    subgraph Pi["Raspberry Pi 4B Hub (argus.service / FastAPI)"]
        VIS["vision.py\nRing-buffer capture + 400x300 resize"]
        YOLO["yolo_detector.py\nYOLO11n | best.pt (Currency) | Tesseract/EasyOCR"]
        PIPE["pipecat_agent.py (Pipecat 1.17.0)\nsherpa-onnx KWS -> WakeGate -> Silero VAD\n-> Groq STT/LLM -> Piper ONNX TTS"]
        API["app/main.py (FastAPI + Uvicorn)\n/health | /distance | /ai/trigger/* | /voice/ws"]
        CAM -->|"USB-Serial AGJP"| VIS
        BTN -->|"GPIO 17,27,22,23"| YOLO
        LIDAR -->|"POST /distance"| API
        VIS --> YOLO
        VIS --> PIPE
        PIPE <--> API
    end

    subgraph Cloud["Cloud AI Services (On Demand)"]
        GROQ["Groq API\nWhisper Large V3 Turbo + LLM"]
        VLM["qwen/qwen3.8-27b Vision\n(Llama 3.2 Vision fallback)"]
    end

    subgraph Browser["Chrome MV3 Voice Agent"]
        WS["BackendBridge.ts\n/voice/ws + 20s ping + chrome.alarms"]
        PLAN["SitePlaybooks.ts + HttpAIProvider.ts\n+ RiskClassifier.ts"]
        CDP["CdpBrowserDriver.ts\nchrome.debugger AXTree + Trusted Input"]
        API <-->|"WebSocket /voice/ws"| WS
        WS --> PLAN --> CDP
    end

    PIPE -->|"HTTPS"| GROQ
    VIS -->|"HTTPS"| VLM
```

For full protocol details, module diagrams, and API contracts, see [docs/TECHNICAL_ARCHITECTURE.md](docs/TECHNICAL_ARCHITECTURE.md).

---

## Key Capabilities

- **Autonomous Obstacle Alerts:** TFMini Plus / TF-Luna LiDAR on a dedicated ESP32 DevKit triggers proportional buzzer/vibration alerts (`≤ 80 cm` warning, `≤ 30 cm` critical) independently of the Pi or network.
- **Zero-Wait Camera Capture:** ESP32-CAM streams `AGJP`-framed JPEGs over wired USB-Serial (`115200` baud) into an in-memory ring buffer (`0.00 s` read time at trigger), with Wi-Fi HTTP `/capture` retained as a compile-time `ENABLE_WIFI` toggle.
- **Offline Visual Perception:**
  - **Objects:** `YOLO11n` reports detected objects by spatial sector (`left`, `ahead`, `right`).
  - **Indian Currency:** Custom-trained `best.pt` (`mAP@50 = 0.936` across 8 classes) with automatic `qwen/qwen3.8-27b` fallback for folded or blurry notes.
  - **OCR:** Local `Tesseract` / `EasyOCR` with VLM fallback for handwritten text.
- **Local-First Streaming Voice Pipeline:** `sherpa-onnx` wake-word spotting (`"Hey Argus"`, `212.88 ms`) and `SileroVADAnalyzer` gate audio before Groq Whisper/LLM, while `PiperTTSService` synthesises speech locally (`142.27 ms`) with zero idle API token burn.
- **Voice-Controlled Chrome Automation:** `BackendBridge.ts` maintains a persistent `/voice/ws` WebSocket to the Pi (`chrome.alarms` 24 s keepalive) and executes tasks via `CdpBrowserDriver` (`chrome.debugger` AXTree + trusted input events), deterministic `SitePlaybooks` (YouTube, Amazon, Flipkart, Gmail, Page Reader), and `RiskClassifier` confirmation gating.

---

## Repository Layout

| Directory / File | Description |
| :--- | :--- |
| `AI_Assistance_for_ARGUS/` | Vision capture (`vision.py`), offline YOLO/OCR (`yolo_detector.py`), `best.pt`, `yolo11n.pt`, and `argus.service`. |
| `RaspberryPiBackend/` | FastAPI + Uvicorn server (`app/main.py`), Pipecat pipeline (`pipecat_agent.py`), routers, and `postman.json`. |
| `ESP32_Glasses/` | ESP32-CAM firmware (`ESP32_Glasses.ino`, `config.h`) supporting USB-Serial `AGJP` streaming and optional `ENABLE_WIFI`. |
| `ESP32_LiDAR/` | ESP32-WROOM-32 + TFMini Plus / TF-Luna UART firmware with local buzzer alerts and `/distance` reporting. |
| `Voice Agent/` | Plasmo Chrome Manifest V3 extension (`CdpBrowserDriver.ts`, `SitePlaybooks.ts`, `BackendBridge.ts`, `RiskClassifier.ts`). |
| `tests/` | Automated `pytest` suite (`18` unit, integration, boundary-value, and fault-injection tests). |
| `scripts/` | Benchmark and report verification runner (`run_report_suite.py`). |
| `docs/` | Technical architecture (`TECHNICAL_ARCHITECTURE.md`) and verified test results (`REPORT_TEST_RESULTS.md`). |
| `setup_pi.sh` / `run_pi.sh` | Raspberry Pi / Linux setup and service launcher scripts. |

---

## Quick Start (Raspberry Pi 4 / Linux)

```bash
chmod +x setup_pi.sh run_pi.sh
./setup_pi.sh
```

1. Copy `.env.example` to `.env` inside `AI_Assistance_for_ARGUS/` (never commit `.env`):
   ```env
   KIMI_API_KEY=your_nvidia_nim_or_vision_api_key
   GROQ_API_KEY=your_groq_api_key
   ENABLE_SERIAL_CAM=1
   ```
2. Launch the backend and Pipecat voice pipeline:
   ```bash
   ./run_pi.sh backend
   ```
3. Load the Chrome extension from `Voice Agent/`:
   ```bash
   cd "Voice Agent"
   npm install
   npm run build
   ```
   Load `Voice Agent/build/chrome-mv3-prod` (or `dev`) as an unpacked extension in `chrome://extensions`, then set the Pi WebSocket URL in the extension settings.

---

## Verification

Run the automated Python suite and TypeScript typecheck:

```bash
pytest tests/
cd "Voice Agent" && npx tsc --noEmit
```

Measured benchmarks and live hardware trial logs are documented in [docs/REPORT_TEST_RESULTS.md](docs/REPORT_TEST_RESULTS.md).

---

## Auto-Start on Boot (Raspberry Pi `systemd`)

Update `User=` and paths in `AI_Assistance_for_ARGUS/argus.service`, then enable the service:

```bash
sudo cp AI_Assistance_for_ARGUS/argus.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now argus
```
