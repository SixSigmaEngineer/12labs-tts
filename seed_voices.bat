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

echo Generating built-in 12 Labs voices (one-time, uses the model)...
set PYTHONUTF8=1
python seed_voices.py

echo.
echo Done. Restart 12 Labs to use the new voices.
pause
