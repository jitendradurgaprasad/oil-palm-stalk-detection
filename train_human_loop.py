"""Fine-tune YOLOv8m on reviewed human-loop examples plus the original train split."""
from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
LOOP = ROOT / "human_loop"
IMAGES = LOOP / "images"
LABELS = LOOP / "labels"
ITERATIONS = LOOP / "iterations"
STATUS_PATH = LOOP / "training_status.json"


def write_status(**values: object) -> None:
    status = {}
    try:
        status = json.loads(STATUS_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        pass
    status.update(values)
    STATUS_PATH.write_text(json.dumps(status, indent=2), encoding="utf-8")


def images_from_list(path: Path, split_root: Path) -> list[Path]:
    return [(split_root / line.strip()).resolve() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable in the training environment. Training will not fall back to CPU.")
    manifest = LOOP / "reviewed.jsonl"
    entries = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    reviewed_images = [ROOT / entry["image"] for entry in entries]
    if not reviewed_images:
        raise SystemExit("No reviewed images have been saved yet.")
    if any(not image.is_file() for image in reviewed_images):
        raise SystemExit("A reviewed image is missing. Check human_loop/reviewed.jsonl.")

    train_root = ROOT / "dataset" / "train"
    train_images = images_from_list(train_root / "train.txt", train_root)
    if not train_images or any(not image.is_file() for image in train_images):
        raise SystemExit("The original training image list is missing or invalid.")
    val_root = ROOT / "dataset" / "val"
    val_images = images_from_list(val_root / "train.txt", val_root)
    if not val_images or any(not image.is_file() for image in val_images):
        raise SystemExit("The validation split is missing or invalid.")

    previous = []
    if ITERATIONS.exists():
        for directory in ITERATIONS.glob("iteration_*"):
            match = re.fullmatch(r"iteration_(\d+)", directory.name)
            if match:
                previous.append(int(match.group(1)))
    iteration = max(previous, default=0) + 1
    iteration_dir = ITERATIONS / f"iteration_{iteration:04d}"
    iteration_dir.mkdir(parents=True, exist_ok=False)
    combined_train = train_images + reviewed_images
    train_list = iteration_dir / "train.txt"
    val_list = iteration_dir / "val.txt"
    train_list.write_text("\n".join(p.as_posix() for p in combined_train) + "\n", encoding="utf-8")
    val_list.write_text("\n".join(p.as_posix() for p in val_images) + "\n", encoding="utf-8")
    data_yaml = iteration_dir / "data.yaml"
    data_yaml.write_text(
        "path: .\n"
        f"train: {train_list.as_posix()}\n"
        f"val: {val_list.as_posix()}\n"
        "names:\n  0: stalk\n",
        encoding="utf-8",
    )

    current_file = LOOP / "current_model.txt"
    current = current_file.read_text(encoding="utf-8").strip() if current_file.exists() else ""
    initial = ROOT / current if current else ROOT / "runs" / "palm_stalk_yolov8m" / "weights" / "best.pt"
    if not initial.is_file():
        raise SystemExit(f"Starting YOLOv8m checkpoint not found: {initial}")

    write_status(
        state="running",
        iteration=iteration,
        progress="Preparing YOLOv8m fine-tuning",
        reviewed_count=len(reviewed_images),
        training_images=len(combined_train),
        validation_images=len(val_images),
        test_split_used=False,
        started_at=datetime.now().isoformat(timespec="seconds"),
    )
    model = YOLO(str(initial), task="detect")
    result = model.train(
        data=str(data_yaml), device=0, epochs=50, patience=12, imgsz=512,
        batch=4, workers=2, amp=True, project=str(ROOT / "runs" / "human_loop"),
        name=f"iteration_{iteration:04d}", exist_ok=False, plots=True, save=True,
        degrees=0, translate=0.05, scale=0.3, fliplr=0.5, flipud=0,
        mosaic=0.3, mixup=0, copy_paste=0, cache=False, seed=42,
    )
    save_dir = Path(result.save_dir)
    best = save_dir / "weights" / "best.pt"
    if not best.is_file():
        raise SystemExit(f"Training finished without producing a best checkpoint: {best}")
    relative = best.resolve().relative_to(ROOT).as_posix()
    current_file.write_text(relative + "\n", encoding="utf-8")
    metrics = getattr(result, "results_dict", {})
    report = {
        "iteration": iteration,
        "checkpoint": relative,
        "reviewed_images": len(reviewed_images),
        "training_images": len(combined_train),
        "validation_images": len(val_images),
        "test_split_used": False,
        "metrics": {str(key): float(value) for key, value in metrics.items() if isinstance(value, (float, int))},
        "completed_at": datetime.now().isoformat(timespec="seconds"),
    }
    (iteration_dir / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_status(state="complete", progress="Training complete; the Human-loop model is ready for the next review batch", **report)


if __name__ == "__main__":
    main()
