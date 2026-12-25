@echo off
cd /d "%~dp0" || exit /b 1
if not exist "%~dp0.venv\Scripts\pythonw.exe" (
    echo [ERROR] .venv\Scripts\pythonw.exe not found.
    pause
    exit /b 1
)
start "" "%~dp0.venv\Scripts\pythonw.exe" "%~dp0src\dictate.py"
