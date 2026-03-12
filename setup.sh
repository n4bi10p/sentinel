#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_DIR"

echo "[1/7] Updating system packages"
sudo apt update && sudo apt upgrade -y

echo "[2/7] Installing dependencies"
sudo apt install -y python3-pip python3-venv libopencv-dev python3-opencv libatlas-base-dev libjpeg-dev

echo "[3/7] Creating virtual environment"
python3 -m venv venv
source venv/bin/activate


echo "[4/7] Installing python requirements"
pip install --upgrade pip
pip install -r requirements.txt

echo "[5/7] Creating required directories"
mkdir -p logs snapshots clips

echo "[6/7] Ensuring .env exists"
if [ ! -f .env ]; then
  cp .env.example .env
  echo "Created .env from template. Fill it before first run."
fi

echo "[7/7] Installing systemd service"
sudo cp systemd/sentinel.service /etc/systemd/system/sentinel.service
sudo systemctl daemon-reload
sudo systemctl enable sentinel

echo "Setup complete."
echo "Next:"
echo "1) Edit .env"
echo "2) sudo systemctl start sentinel"
echo "3) sudo systemctl status sentinel"
