@echo off
cd /d "%~dp0"

if exist ".venv\Scripts\activate.bat" (
    call ".venv\Scripts\activate.bat"
) else (
    if exist "..\.venv\Scripts\activate.bat" (
        call "..\.venv\Scripts\activate.bat"
        set "FISH_SPEECH_ROOT=%~dp0.."
    )
)

pip show faster-whisper >nul 2>&1 || pip install faster-whisper

echo.
echo ============================================================
echo  Starting 12 Labs. Loading the model takes about a minute.
echo  Your browser opens automatically at http://127.0.0.1:7860
echo  KEEP THIS WINDOW OPEN. Closing it stops the server.
echo ============================================================
echo.

set PYTHONUTF8=1
python app.py

echo.
echo === Server stopped. If there was an error, scroll up. ===
pause
