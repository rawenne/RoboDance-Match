#!/usr/bin/env bash
# RoboDance Match - launcher for macOS / Linux
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  echo "[1/3] Creating the Python environment..."
  python3 -m venv .venv || { echo "ERROR: Python 3 is required."; exit 1; }
fi
echo "[2/3] Checking the dependencies..."
.venv/bin/python -m pip install --disable-pip-version-check -q -r requirements.txt || exit 1
echo "[3/3] Starting RoboDance Match... Show an OPEN PALM to the camera to start!"
.venv/bin/python main.py
