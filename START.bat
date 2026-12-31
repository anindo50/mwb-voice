@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Not set up yet. Run SETUP.bat first.
    goto end
)
".venv\Scripts\python.exe" server.py
:end
pause
