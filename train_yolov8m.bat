@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv-training\Scripts\python.exe" (
  echo Training environment not found. Run setup_training.bat first.
  pause
  exit /b 1
)
".venv-training\Scripts\python.exe" train_yolov8m.py
if errorlevel 1 (
  echo YOLOv8m training stopped with an error.
  pause
  exit /b 1
)
