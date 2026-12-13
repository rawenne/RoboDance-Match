@echo off
REM ==========================================================================
REM  RoboDance Match - one-click launcher (Windows)
REM  1. Creates a local Python environment (.venv) the first time
REM  2. Installs the dependencies (pygame-ce, OpenCV, MediaPipe, NumPy)
REM  3. Opens the webcam and starts the game
REM ==========================================================================
cd /d "%~dp0"
title RoboDance Match

if not exist ".venv\Scripts\python.exe" (
    echo [1/3] Creating the Python environment...
    py -3 -m venv .venv 2>nul || python -m venv .venv
    if not exist ".venv\Scripts\python.exe" (
        echo.
        echo ERROR: Python 3 was not found. Install it from https://www.python.org/downloads/
        echo        and tick "Add python.exe to PATH" during the installation.
        pause
        exit /b 1
    )
)

echo [2/3] Checking the dependencies (the first time takes a few minutes)...
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -q -r requirements.txt
if errorlevel 1 (
    echo.
    echo ERROR: the dependencies could not be installed. Check the internet connection.
    pause
    exit /b 1
)

echo [3/3] Starting RoboDance Match... Show an OPEN PALM to the camera to start!
".venv\Scripts\python.exe" main.py
if errorlevel 1 pause
