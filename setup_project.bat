@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" py -3.11 -m venv .venv
if errorlevel 1 (echo Python 3.11 is required.& exit /b 1)
".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 exit /b 1
".venv\Scripts\python.exe" -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 (echo CPU-only PyTorch installation failed.& exit /b 1)
".venv\Scripts\python.exe" -m pip install -r requirements-runtime.txt
if errorlevel 1 exit /b 1
if exist "runs\palm_stalk_baseline_v2\weights\best.pt" (
  ".venv\Scripts\python.exe" -c "import torch; from ultralytics import YOLO; YOLO(r'runs/palm_stalk_baseline_v2/weights/best.pt',task='detect').to('cpu'); print('Baseline V2 checkpoint loaded on CPU; CUDA available:',torch.cuda.is_available())"
  if errorlevel 1 (echo Checkpoint CPU validation failed.& exit /b 1)
) else echo No trained checkpoint present. Training must be done separately on the GPU computer.
if not exist "reports" mkdir reports
echo CPU runtime setup complete. CUDA is not required.
