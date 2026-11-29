#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

if [ -f ".venv/bin/activate" ]; then
  # shellcheck disable=SC1091
  source ".venv/bin/activate"
fi

# Tune thread count for Raspberry Pi 4 quad-core Cortex-A72
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
export PYTHONUNBUFFERED=1

MODE="${1:-backend}"

case "$MODE" in
  backend|--backend)
    echo "Starting ARGUS FastAPI Backend on http://0.0.0.0:${PORT:-8000} ..."
    cd "$ROOT_DIR/RaspberryPiBackend"
    exec uvicorn app.main:app --host "${HOST:-0.0.0.0}" --port "${PORT:-8000}"
    ;;
  headless|--headless)
    echo "Starting ARGUS Headless Glasses Mode (GPIO + Voice + Offline YOLO)..."
    cd "$ROOT_DIR/AI_Assistance_for_ARGUS"
    exec python main_headless.py
    ;;
  test|--test)
    echo "Running ARGUS Raspberry Pi smoke tests..."
    python "$ROOT_DIR/scripts/smoke_test.py"
    ;;
  *)
    echo "Usage: ./run_pi.sh [backend|headless|test]"
    exit 1
    ;;
esac
