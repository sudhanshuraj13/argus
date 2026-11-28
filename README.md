# ARGUS — Smart Glasses for the Visually Impaired

Lightweight, Raspberry Pi 4 & Linux-ready AI smart glasses platform combining **ESP32-CAM**, **ESP32 LiDAR**, **YOLOv11n / Indian Currency YOLO**, **Tesseract + Qwen3.8 27B Vision**, **0-Token Local Vosk Wake Word (`Hey ARGUS`) + Groq Whisper STT**, **Edge-TTS / eSpeak-NG**, and the **Voice Agent** Chrome extension.

## Repository Layout

- `AI_Assistance_for_ARGUS/` — LangGraph multi-agent brain, offline YOLO/OCR engine (`yolo11n.pt`, `best.pt`), speech/TTS, and `main_headless.py` GPIO runner.
- `RaspberryPiBackend/` — FastAPI companion server (`/detect/object`, `/detect/currency`, `/assist`, `/distance`, `/ai/*`, `/voice/*`).
- `ESP32_Glasses/` — AI-Thinker ESP32-CAM HTTP capture & MJPEG stream firmware (`ESP32_Glasses.ino`).
- `ESP32_LiDAR/` — ESP32-WROOM-32 + TFmini Plus / TF-Luna LiDAR obstacle & haptic buzzer firmware.
- `Voice Agent/` — Plasmo Chrome Extension for voice-controlled browser automation.
- `setup_pi.sh` / `run_pi.sh` — One-command Raspberry Pi 4 / Linux installer and launcher.

## Quick Start on Raspberry Pi 4 / Linux

```bash
chmod +x setup_pi.sh run_pi.sh
./setup_pi.sh
```

1. Edit `AI_Assistance_for_ARGUS/.env` with your keys and ESP32-CAM IP:
   ```env
   KIMI_API_KEY=your_nvidia_nim_api_key
   GROQ_API_KEY=your_groq_api_key
   ESP32_CAM_URL=http://<ESP32_CAM_IP>
   ```
2. Run the system:
   - **FastAPI Backend (recommended with ESP32 glasses & Voice Agent):**
     ```bash
     ./run_pi.sh backend
     ```
   - **Headless GPIO Glasses Mode (physical buttons on Pi + voice):**
     ```bash
     ./run_pi.sh headless
     ```
   - **Smoke Test:**
     ```bash
     ./run_pi.sh test
     ```

## Auto-Start on Raspberry Pi Boot (Optional)

Update `User=` and paths in `AI_Assistance_for_ARGUS/argus.service` if your username is not `pi`, then:

```bash
sudo cp AI_Assistance_for_ARGUS/argus.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now argus
```
