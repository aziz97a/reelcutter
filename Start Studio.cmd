@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Complete the Python environment setup in README.md first.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" studio.py
if errorlevel 1 pause
