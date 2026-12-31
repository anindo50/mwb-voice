@echo off
cd /d "%~dp0"
set "PIP_CACHE_DIR=%~dp0.cache\pip"
if not exist ".venv\Scripts\python.exe" py -3.11 -m venv .venv || goto failed
".venv\Scripts\python.exe" -m pip install --upgrade pip || goto failed
".venv\Scripts\python.exe" -m pip install torch==2.6.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu126 || goto failed
".venv\Scripts\python.exe" -m pip install chatterbox-tts==0.1.7 bnnumerizer bnunicodenormalizer || goto failed
echo.
echo Setup finished. Run START.bat.
pause
exit /b 0
:failed
echo.
echo Setup failed. Python 3.11 is required. See the error above.
pause
exit /b 1
