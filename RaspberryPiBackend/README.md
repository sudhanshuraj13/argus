# ARGUS Raspberry Pi Backend

Lightweight FastAPI server for the ARGUS smart glasses project.

## What It Does

- Receives JPEG images from the ESP32-CAM over HTTP
- Runs YOLOv11n (`yolo11n.pt`) object detection on `POST /detect/object`
- Runs custom Indian currency YOLO (`best.pt`) on `POST /detect/currency`
- Provides `POST /assist` for scene assistance
- Accepts obstacle distance updates on `POST /distance`
- Exposes LangGraph AI assistant & notes endpoints on `/ai/query`, `/ai/scene`, `/ai/notes`
- Bridges speech-to-text (`/voice/transcribe`) and browser commands (`/voice/pending`, `/voice/result`)
- Speaks responses using `espeak-ng`/`espeak` on Linux/Pi or `pyttsx3` on desktop

## Environment Variables

- `HOST` — default `0.0.0.0`
- `PORT` — default `8000`
- `OBJECT_MODEL_PATH` — default `../AI_Assistance_for_ARGUS/yolo11n.pt`
- `CURRENCY_MODEL_PATH` — default `../AI_Assistance_for_ARGUS/best.pt`
- `LOAD_LOCAL_MODELS` — default `1` (set `0` for cloud-only ultra-low-RAM mode)
- `YOLO_IMGSZ` — default `320` (fast CPU inference on Raspberry Pi 4)
- `SAVE_ANNOTATIONS` — default `0` (set `1` to save annotated JPEGs under `app/outputs/`)
- `TTS_ENABLED` — default `1`
- `OBSTACLE_DISTANCE_CM` — default `80`

## Run on Raspberry Pi 4 / Linux

From the repository root:

```bash
./setup_pi.sh
./run_pi.sh backend
```

Or manually from `RaspberryPiBackend/`:

```bash
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

> **Note:** `voice_bridge.py` (optional PC microphone test client) requires `sounddevice` (`pip install sounddevice`) on the PC running the mic.
