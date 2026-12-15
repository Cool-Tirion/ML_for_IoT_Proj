@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" "apps\monitor.py"
) else (
  python "apps\monitor.py"
)
if errorlevel 1 pause
