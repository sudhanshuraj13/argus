#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

echo "=== ARGUS Raspberry Pi 4 / Linux Lightweight Setup ==="

if command -v apt-get >/dev/null 2>&1; then
  echo "[1/4] Installing minimal system packages..."
  sudo apt-get update
  sudo apt-get install -y --no-install-recommends \
    python3-venv python3-pip python3-dev gcc \
    portaudio19-dev python3-pyaudio \
    tesseract-ocr espeak-ng mpv alsa-utils libopenblas0
else
  echo "[1/4] Skipping apt-get (not Debian/Raspberry Pi OS). Ensure python3-dev, gcc, portaudio, tesseract-ocr, espeak-ng, and mpv are installed."
fi

echo "[2/4] Creating Python virtual environment (.venv)..."
python3 -m venv --system-site-packages .venv
# shellcheck disable=SC1091
source .venv/bin/activate

echo "[3/4] Installing CPU-only PyTorch & lightweight dependencies (no CUDA/NVIDIA, no pip cache)..."
pip install --upgrade pip --no-cache-dir
pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch torchvision
pip install --no-cache-dir -r RaspberryPiBackend/requirements.txt

echo "[4/4] Checking .env configuration..."
if [ ! -f "AI_Assistance_for_ARGUS/.env" ] && [ -f "AI_Assistance_for_ARGUS/.env.example" ]; then
  cp AI_Assistance_for_ARGUS/.env.example AI_Assistance_for_ARGUS/.env
  echo "Created AI_Assistance_for_ARGUS/.env — please edit it with your API keys and ESP32_CAM_URL."
fi

chmod +x "$ROOT_DIR/run_pi.sh"

echo ""
echo "Setup complete!"
echo "  1. Edit keys:     nano AI_Assistance_for_ARGUS/.env"
echo "  2. Start server:  ./run_pi.sh backend"
echo "  3. Or headless:   ./run_pi.sh headless"
echo "  4. Smoke test:    ./run_pi.sh test"
