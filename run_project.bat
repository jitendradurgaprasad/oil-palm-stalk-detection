@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
  echo Runtime is not installed. Run setup_project.bat first.
  pause
  exit /b 1
)

if not exist "runs\palm_stalk_baseline_v2\weights\best.pt" (
  echo Baseline V2 model was not found:
  echo runs\palm_stalk_baseline_v2\weights\best.pt
  pause
  exit /b 1
)

".venv\Scripts\python.exe" app.py
if errorlevel 1 (
  echo The local detector stopped with an error.
  pause
  exit /b 1
)
