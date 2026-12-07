"""Train a pretrained YOLOv8m stalk detector in this isolated project copy."""
from pathlib import Path
import os
import msvcrt
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "dataset" / "data.yaml"
LOCK_HANDLE = None


def main() -> None:
    global LOCK_HANDLE
    os.chdir(ROOT)
    LOCK_HANDLE = (ROOT / ".training_yolov8m.lock").open("a+")
    LOCK_HANDLE.seek(0)
    if LOCK_HANDLE.read(1) == "":
        LOCK_HANDLE.seek(0)
        LOCK_HANDLE.write("0")
        LOCK_HANDLE.flush()
    LOCK_HANDLE.seek(0)
    try:
        msvcrt.locking(LOCK_HANDLE.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError as exc:
        raise SystemExit("A YOLOv8m training job is already running.") from exc

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable. Training will not fall back to CPU.")
    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
    print(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GiB", flush=True)

    from validate_dataset import validate
    report = validate(write_previews=False)
    if report["errors"]:
        raise SystemExit("Dataset validation failed; see reports/dataset_validation.json")
    print("Validated splits:", report["splits"], flush=True)

    model = YOLO("yolov8m.pt")  # Official pretrained weights; downloaded on first run if needed.
    print(f"Architecture: YOLOv8m; Ultralytics: {__import__('ultralytics').__version__}", flush=True)
    model.train(
        data=str(DATA), device=0, epochs=100, patience=25, imgsz=512,
        batch=4, workers=2, amp=True, project=str(ROOT / "runs"),
        name="palm_stalk_yolov8m", exist_ok=False, plots=True, save=True,
        degrees=0, translate=0.05, scale=0.3, fliplr=0.5, flipud=0,
        mosaic=0.3, mixup=0, copy_paste=0, cache=False, seed=42,
    )
    print("YOLOv8m training completed.", flush=True)


if __name__ == "__main__":
    main()
