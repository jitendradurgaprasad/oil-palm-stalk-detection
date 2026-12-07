@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv-training\Scripts\python.exe" py -3.11 -m venv .venv-training
if errorlevel 1 (echo Python 3.11 is required.& exit /b 1)
".venv-training\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 exit /b 1
".venv-training\Scripts\python.exe" -m pip install -r requirements-training.txt
if errorlevel 1 (echo Training dependencies failed to install.& exit /b 1)
echo YOLOv8m training environment setup complete.
