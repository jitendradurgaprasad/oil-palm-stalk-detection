"""GPU-only YOLO26n training. Normal app inference is in app.py and CPU-only."""
from pathlib import Path
import os, subprocess
import msvcrt
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "dataset/data.yaml"
_LOCK_HANDLE = None

def main():
    global _LOCK_HANDLE
    os.chdir(ROOT)
    _LOCK_HANDLE = (ROOT / ".training.lock").open("a+")
    _LOCK_HANDLE.seek(0)
    if _LOCK_HANDLE.tell() == 0:
        _LOCK_HANDLE.write("0")
        _LOCK_HANDLE.flush()
    _LOCK_HANDLE.seek(0)
    try:
        msvcrt.locking(_LOCK_HANDLE.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        raise SystemExit("Another training job is already running.")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable in this Python environment. Training will not fall back to CPU.")
    print("GPU:", torch.cuda.get_device_name(0), flush=True)
    try:
        r = subprocess.run(["nvidia-smi"], check=True, capture_output=True, text=True)
        print(r.stdout.splitlines()[0], flush=True)
    except Exception as exc:
        raise SystemExit(f"nvidia-smi check failed: {exc}")
    # Ensure split manifests and labels pass before training.
    from validate_dataset import validate
    report = validate(write_previews=False)
    if report["errors"]:
        raise SystemExit("Dataset validation failed; see reports/dataset_validation.json")
    try:
        model = YOLO("yolo26n.pt")
    except Exception as exc:
        raise SystemExit(f"Installed Ultralytics cannot load YOLO26n: {exc}")
    print("Architecture: YOLO26n; Ultralytics:", __import__("ultralytics").__version__, flush=True)
    model.train(data=str(DATA), device=0, epochs=150, patience=30, imgsz=512,
        batch=4, workers=2, amp=True, project=str(ROOT / "runs"),
        name="palm_stalk_baseline_v2", exist_ok=False, plots=True, save=True,
        degrees=0, translate=0.05, scale=0.3, fliplr=0.5, flipud=0,
        mosaic=0.3, mixup=0, copy_paste=0, cache=False, seed=42)
    print("Training completed.", flush=True)

if __name__ == "__main__":
    main()
