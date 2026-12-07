"""Fine-tune v2 on original plus v3-augmented training data using CUDA."""
from pathlib import Path
import os
import subprocess
import msvcrt
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "dataset" / "data.yaml"
START = ROOT / "backup" / "palm_stalk_baseline_v2_20261012" / "weights" / "best.pt"
RUN_DIR = ROOT / "runs" / "palm_stalk_v3"
LOCK = None


def main():
    global LOCK
    os.chdir(ROOT)
    if not START.is_file():
        raise SystemExit(f"Protected v2 checkpoint is missing: {START}")
    if RUN_DIR.exists():
        raise SystemExit(f"Refusing to overwrite existing v3 run: {RUN_DIR}")

    LOCK = (ROOT / ".training.lock").open("a+b")
    LOCK.seek(0)
    try:
        msvcrt.locking(LOCK.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        raise SystemExit("Another training job is already running.")

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable. v3 training will not fall back to CPU.")
    print("GPU:", torch.cuda.get_device_name(0), flush=True)
    props = torch.cuda.get_device_properties(0)
    print(f"GPU memory: {props.total_memory / (1024**3):.2f} GiB", flush=True)
    try:
        result = subprocess.run(["nvidia-smi"], check=True, capture_output=True, text=True)
        print(result.stdout.splitlines()[0], flush=True)
    except Exception as exc:
        raise SystemExit(f"nvidia-smi check failed: {exc}")

    from validate_dataset import validate
    report = validate(write_previews=False)
    if report["errors"]:
        raise SystemExit("Dataset validation failed; see reports/dataset_validation.json")
    print("Validated train images:", report["splits"]["train"]["images"], flush=True)
    print("Starting checkpoint:", START, flush=True)
    print("Architecture: YOLO26n; Ultralytics:", __import__("ultralytics").__version__, flush=True)

    model = YOLO(str(START), task="detect")
    model.train(
        data=str(DATA), device=0, epochs=150, patience=25, imgsz=512,
        batch=4, workers=2, amp=True, project=str(ROOT / "runs"),
        name="palm_stalk_v3", exist_ok=False, plots=True, save=True,
        degrees=0, translate=0.05, scale=0.25, fliplr=0.5, flipud=0,
        mosaic=0.2, mixup=0, copy_paste=0, hsv_h=0.01, hsv_s=0.35,
        hsv_v=0.25, close_mosaic=10, cache=False, seed=43, lr0=0.001,
    )
    print("Training completed. Checkpoints:", RUN_DIR / "weights", flush=True)


if __name__ == "__main__":
    main()
