from __future__ import annotations

import base64
import json
import math
import os
import re
import socket
import subprocess
import sys
import threading
import time
import traceback
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from urllib.parse import unquote, urlparse

os.environ.setdefault("YOLO_VERBOSE", "False")

from PIL import Image, ImageDraw, UnidentifiedImageError

ROOT = Path(__file__).resolve().parent
MODEL_PATHS = {
    "baseline_v2": ROOT / "runs" / "palm_stalk_baseline_v2" / "weights" / "best.pt",
    "baseline_v3": ROOT / "runs" / "palm_stalk_v3" / "weights" / "best.pt",
    "yolov8m": ROOT / "runs" / "palm_stalk_yolov8m" / "weights" / "best.pt",
}
MODEL_LABELS = {
    "baseline_v2": "Baseline V2",
    "baseline_v3": "Baseline V3",
    "yolov8m": "YOLOv8m",
}
WEB_PATH = ROOT / "web" / "index.html"
REPORTS = ROOT / "reports"
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_IMAGE_PIXELS = 60_000_000
DEFAULT_CONFIDENCE = 0.25
LOOP_DIR = ROOT / "human_loop"
LOOP_IMAGES = LOOP_DIR / "images"
LOOP_LABELS = LOOP_DIR / "labels"
LOOP_MANIFEST = LOOP_DIR / "reviewed.jsonl"
LOOP_TRAINING_STATUS = LOOP_DIR / "training_status.json"
TRAINING_PYTHON = ROOT / ".venv-training" / "Scripts" / "python.exe"
MAX_JSON_BYTES = 36 * 1024 * 1024
MODELS = {}
MODEL_LOAD_LOCK = threading.Lock()
INFERENCE_LOCK = threading.Lock()
TRAINING_LOCK = threading.Lock()
TRAINING_PROCESS = None
SAVE_LOCK = threading.Lock()
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS


def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def available_models() -> list[dict]:
    models = [
        {
            "id": model_id,
            "name": MODEL_LABELS[model_id],
            "checkpoint": str(path.relative_to(ROOT)),
            "available": path.is_file(),
        }
        for model_id, path in MODEL_PATHS.items()
    ]
    loop_checkpoint = current_loop_checkpoint()
    models.append({
        "id": "yolov8m_loop",
        "name": "YOLOv8m · Human-loop",
        "checkpoint": str(loop_checkpoint.relative_to(ROOT)) if loop_checkpoint and loop_checkpoint.is_relative_to(ROOT) else str(loop_checkpoint or ""),
        "available": bool(loop_checkpoint and loop_checkpoint.is_file()),
    })
    return models


def current_loop_checkpoint() -> Path | None:
    try:
        value = (LOOP_DIR / "current_model.txt").read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if not value:
        return None
    path = (ROOT / value).resolve()
    try:
        path.relative_to(ROOT)
    except ValueError:
        return None
    return path


def _model_path(model_id: str) -> Path:
    if model_id == "yolov8m_loop":
        checkpoint = current_loop_checkpoint()
        if checkpoint is None or not checkpoint.is_file():
            raise FileNotFoundError("No reviewed YOLOv8m model is trained yet. Train a reviewed batch first.")
        return checkpoint
    if model_id not in MODEL_PATHS:
        raise ValueError("Choose a model from the available model list.")
    return MODEL_PATHS[model_id]


def load_model(model_id: str):
    checkpoint = _model_path(model_id)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"{MODEL_LABELS[model_id]} checkpoint not found: {checkpoint}")
    with MODEL_LOAD_LOCK:
        model = MODELS.get(model_id)
        if model is None:
            from ultralytics import YOLO

            label = "YOLOv8m · Human-loop" if model_id == "yolov8m_loop" else MODEL_LABELS[model_id]
            print(f"Loading {label} model on CPU…", flush=True)
            model = YOLO(str(checkpoint), task="detect").to("cpu")
            MODELS[model_id] = model
    return model


def project_information() -> dict:
    validation = read_json(REPORTS / "dataset_validation.json") or {}
    v2_test = read_json(REPORTS / "baseline_v2_updated_test.json") or {}
    previous_val = read_json(REPORTS / "val_evaluation.json") or {}
    previous_test = read_json(REPORTS / "test_evaluation.json") or {}
    yolov8m_val = read_json(REPORTS / "yolov8m_val_evaluation.json") or {}
    yolov8m_test = read_json(REPORTS / "yolov8m_test_evaluation.json") or {}
    splits = validation.get("splits", {})
    preview_splits = {}
    preview_root = REPORTS / "annotation_previews"
    for split in ("train", "val", "test"):
        preview_splits[split] = sorted(
            path.name for path in (preview_root / split).glob("*.jpg")
        ) if (preview_root / split).is_dir() else []

    return {
        "model": {
            "name": "Baseline V2 · YOLO26n (default)",
            "checkpoint": str(MODEL_PATHS["baseline_v2"].relative_to(ROOT)),
            "available": MODEL_PATHS["baseline_v2"].is_file(),
            "device": "CPU",
            "confidence": DEFAULT_CONFIDENCE,
            "class": "stalk",
        },
        "models": available_models(),
        "dataset": {
            "splits": splits,
            "errors": validation.get("errors", []),
            "previews": preview_splits,
            "data_yaml": "dataset/data.yaml",
            "notes": [
                "Training and validation images are used for development and model selection.",
                "The test split is held out for final evaluation; do not tune from test metrics.",
                "New images for long stalks or stumps should be labeled and added to training, then evaluated on separate images.",
            ],
        },
        "evaluation": {
            "baseline_v2_updated_test": v2_test,
            "latest_validation": previous_val,
            "previous_test": previous_test,
            "yolov8m_val": yolov8m_val,
            "yolov8m_test": yolov8m_test,
        },
        "developer": {
            "training_device": "GPU on the development computer",
            "training_environment": ".venv-training",
            "training_script": "train.py",
            "evaluation_script": "evaluate.py",
            "training_command": ".venv-training\\Scripts\\python.exe train.py",
            "validation_command": ".venv-training\\Scripts\\python.exe evaluate.py --split val",
            "test_command": ".venv-training\\Scripts\\python.exe evaluate.py --split test",
            "runtime": "Python standard-library HTTP server; no Streamlit or hosted service",
            "reports_directory": "reports/",
            "training_runs_directory": "runs/",
        },
        "human_loop": loop_status(),
    }


def loop_status() -> dict:
    reviewed = []
    try:
        reviewed = [line for line in LOOP_MANIFEST.read_text(encoding="utf-8").splitlines() if line.strip()]
    except OSError:
        pass
    status = read_json(LOOP_TRAINING_STATUS) or {"state": "idle"}
    log_tail = ""
    try:
        log_tail = (LOOP_DIR / "training.log").read_text(encoding="utf-8", errors="replace")[-5000:]
    except OSError:
        pass
    status["log_tail"] = log_tail
    status["reviewed_count"] = len(reviewed)
    status["training_environment_available"] = TRAINING_PYTHON.is_file()
    checkpoint = current_loop_checkpoint()
    status["updated_model_available"] = bool(checkpoint and checkpoint.is_file())
    return status


def _decode_uploaded_image(encoded: str) -> Image.Image:
    if not isinstance(encoded, str) or len(encoded) > (MAX_UPLOAD_BYTES * 4 // 3 + 16):
        raise ValueError("Choose an image smaller than 25 MB.")
    if encoded.startswith("data:"):
        encoded = encoded.split(",", 1)[-1]
    raw = base64.b64decode(encoded, validate=True)
    if not raw or len(raw) > MAX_UPLOAD_BYTES:
        raise ValueError("Choose an image smaller than 25 MB.")
    with Image.open(BytesIO(raw)) as source:
        source.verify()
    with Image.open(BytesIO(raw)) as source:
        image = source.convert("RGB")
    return image


def _predict_boxes(image: Image.Image, model_id: str, confidence: float) -> tuple[list[dict], float]:
    model = load_model(model_id)
    started = time.perf_counter()
    with INFERENCE_LOCK:
        prediction = model.predict(source=image, device="cpu", conf=confidence, verbose=False)[0]
    elapsed_ms = (time.perf_counter() - started) * 1000
    boxes = []
    if prediction.boxes is not None:
        for box in prediction.boxes:
            x1, y1, x2, y2 = [float(value) for value in box.xyxy[0].tolist()]
            boxes.append({"x1": x1, "y1": y1, "x2": x2, "y2": y2, "confidence": float(box.conf[0])})
    return boxes, elapsed_ms


def _reviewed_count() -> int:
    try:
        return sum(1 for line in LOOP_MANIFEST.read_text(encoding="utf-8").splitlines() if line.strip())
    except OSError:
        return 0


def _watch_training(process: subprocess.Popen) -> None:
    global TRAINING_PROCESS
    exit_code = process.wait()
    status = read_json(LOOP_TRAINING_STATUS) or {}
    status.update({"state": "complete" if exit_code == 0 else "failed", "exit_code": exit_code, "finished_at": datetime.now().isoformat(timespec="seconds")})
    LOOP_DIR.mkdir(parents=True, exist_ok=True)
    LOOP_TRAINING_STATUS.write_text(json.dumps(status, indent=2), encoding="utf-8")
    if exit_code == 0:
        with MODEL_LOAD_LOCK:
            MODELS.pop("yolov8m_loop", None)
    with TRAINING_LOCK:
        TRAINING_PROCESS = None


def start_loop_training() -> tuple[int, dict]:
    global TRAINING_PROCESS
    with TRAINING_LOCK:
        if TRAINING_PROCESS is not None and TRAINING_PROCESS.poll() is None:
            return 409, {"error": "A human-loop training run is already in progress."}
        if _reviewed_count() == 0:
            return 400, {"error": "Review and save at least one image before starting a training cycle."}
        if not TRAINING_PYTHON.is_file():
            return 400, {"error": "GPU training environment is not installed in this project. Run setup_training.bat, then return here."}
        LOOP_DIR.mkdir(parents=True, exist_ok=True)
        status = {"state": "running", "started_at": datetime.now().isoformat(timespec="seconds"), "reviewed_count": _reviewed_count()}
        LOOP_TRAINING_STATUS.write_text(json.dumps(status, indent=2), encoding="utf-8")
        log = (LOOP_DIR / "training.log").open("w", encoding="utf-8")
        try:
            TRAINING_PROCESS = subprocess.Popen(
                [str(TRAINING_PYTHON), str(ROOT / "train_human_loop.py")],
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                env={**os.environ, "PYTHONUNBUFFERED": "1"},
            )
        except OSError as error:
            log.close()
            status.update({"state": "failed", "error": str(error)})
            LOOP_TRAINING_STATUS.write_text(json.dumps(status, indent=2), encoding="utf-8")
            return 500, {"error": f"Could not start GPU training: {error}"}
        log.close()
        threading.Thread(target=_watch_training, args=(TRAINING_PROCESS,), daemon=True).start()
        return 202, status


class LocalDetectorServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


class RequestHandler(BaseHTTPRequestHandler):
    server_version = "PalmStalkLocal/2.0"

    def send_bytes(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, status: int, value: dict) -> None:
        body = json.dumps(value, ensure_ascii=False).encode("utf-8")
        self.send_bytes(status, body, "application/json; charset=utf-8")

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            try:
                body = WEB_PATH.read_bytes()
            except OSError:
                self.send_json(500, {"error": "The local web page is missing."})
                return
            self.send_bytes(200, body, "text/html; charset=utf-8")
            return

        if path == "/api/status":
            self.send_json(
                200,
                {
                    "ready": "baseline_v2" in MODELS,
                    "model": "Baseline V2 · YOLO26n (default)",
                    "models": available_models(),
                    "device": "CPU",
                    "confidence": DEFAULT_CONFIDENCE,
                    "offline": True,
                },
            )
            return

        if path == "/api/info":
            self.send_json(200, project_information())
            return

        if path == "/api/loop/status":
            self.send_json(200, loop_status())
            return

        preview_match = re.fullmatch(r"/api/preview/(train|val|test)/([A-Za-z0-9_.-]+\.jpg)", path)
        if preview_match:
            split, filename = preview_match.groups()
            preview_path = REPORTS / "annotation_previews" / split / filename
            if preview_path.is_file():
                try:
                    self.send_bytes(200, preview_path.read_bytes(), "image/jpeg")
                except OSError:
                    self.send_error(404)
                return
        self.send_error(404)

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        if path == "/api/loop/train":
            status, response = start_loop_training()
            self.send_json(status, response)
            return
        if path not in {"/api/detect", "/api/loop/detect", "/api/loop/save"}:
            self.send_error(404)
            return

        if path != "/api/detect":
            try:
                content_length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self.send_json(400, {"error": "Invalid request size."})
                return
            if content_length <= 0 or content_length > MAX_JSON_BYTES:
                self.send_json(413, {"error": "This request is too large. Save images one at a time."})
                return
            try:
                payload = json.loads(self.rfile.read(content_length).decode("utf-8"))
                if path == "/api/loop/detect":
                    image = _decode_uploaded_image(payload.get("image", ""))
                    model_id = str(payload.get("model", "yolov8m")).strip().lower()
                    try:
                        confidence = float(payload.get("confidence", DEFAULT_CONFIDENCE))
                    except (TypeError, ValueError):
                        raise ValueError("Confidence must be between 5% and 90%.")
                    if not 0.05 <= confidence <= 0.90:
                        raise ValueError("Confidence must be between 5% and 90%.")
                    if model_id not in {*MODEL_PATHS, "yolov8m_loop"}:
                        raise ValueError("Choose a model from the available model list.")
                    boxes, elapsed_ms = _predict_boxes(image, model_id, confidence)
                    label = "YOLOv8m · Human-loop" if model_id == "yolov8m_loop" else MODEL_LABELS[model_id]
                    self.send_json(200, {"width": image.width, "height": image.height, "boxes": boxes, "count": len(boxes), "model": label, "inference_ms": round(elapsed_ms, 1)})
                    return

                image = _decode_uploaded_image(payload.get("image", ""))
                boxes = payload.get("boxes", [])
                if not isinstance(boxes, list) or len(boxes) > 1000:
                    raise ValueError("The correction has an invalid number of boxes.")
                rows = []
                for box in boxes:
                    coordinates = [float(box[key]) for key in ("x1", "y1", "x2", "y2")]
                    if not all(math.isfinite(value) for value in coordinates):
                        raise ValueError("A box has invalid coordinates.")
                    x1, y1, x2, y2 = coordinates
                    x1, x2 = sorted((max(0.0, min(image.width, x1)), max(0.0, min(image.width, x2))))
                    y1, y2 = sorted((max(0.0, min(image.height, y1)), max(0.0, min(image.height, y2))))
                    if x2 - x1 < 2 or y2 - y1 < 2:
                        continue
                    rows.append(f"0 {(x1+x2)/(2*image.width):.6f} {(y1+y2)/(2*image.height):.6f} {(x2-x1)/image.width:.6f} {(y2-y1)/image.height:.6f}")
                LOOP_IMAGES.mkdir(parents=True, exist_ok=True)
                LOOP_LABELS.mkdir(parents=True, exist_ok=True)
                with SAVE_LOCK:
                    existing = [int(match.group(1)) for item in LOOP_IMAGES.glob("review_*.jpg") if (match := re.fullmatch(r"review_(\d+)", item.stem))]
                    number = max(existing, default=0) + 1
                    stem = f"review_{number:06d}"
                    image_path = LOOP_IMAGES / f"{stem}.jpg"
                    image.save(image_path, format="JPEG", quality=95, optimize=True)
                    (LOOP_LABELS / f"{stem}.txt").write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")
                    entry = {"image": image_path.relative_to(ROOT).as_posix(), "label": (LOOP_LABELS / f"{stem}.txt").relative_to(ROOT).as_posix(), "original_name": Path(str(payload.get("filename", "uploaded_image"))).name[:180], "boxes": len(rows), "model": str(payload.get("model", ""))[:80], "saved_at": datetime.now().isoformat(timespec="seconds")}
                    with LOOP_MANIFEST.open("a", encoding="utf-8") as manifest:
                        manifest.write(json.dumps(entry, ensure_ascii=False) + "\n")
                self.send_json(200, {"saved": True, "image": entry["image"], "label": entry["label"], "boxes": len(rows), "reviewed_count": _reviewed_count()})
            except (ValueError, KeyError, TypeError, json.JSONDecodeError, UnicodeDecodeError, base64.binascii.Error, UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
                self.send_json(400, {"error": str(error) or "The submitted image or boxes could not be saved."})
            except Exception as error:
                traceback.print_exc()
                self.send_json(500, {"error": f"Human-loop operation failed: {error}"})
            return

        try:
            content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self.send_json(400, {"error": "Invalid upload size."})
            return
        if content_length <= 0 or content_length > MAX_UPLOAD_BYTES:
            self.send_json(413, {"error": "Choose an image smaller than 25 MB."})
            return
        content_type = self.headers.get("Content-Type", "").split(";", 1)[0].lower()
        if content_type not in {"image/jpeg", "image/png", "image/webp"}:
            self.send_json(415, {"error": "Use a JPG, PNG, or WEBP image."})
            return

        model_id = self.headers.get("X-Model", "baseline_v2").strip().lower()
        if model_id not in {*MODEL_PATHS, "yolov8m_loop"}:
            self.send_json(400, {"error": "Choose a model from the available model list."})
            return
        try:
            confidence = float(self.headers.get("X-Confidence", str(DEFAULT_CONFIDENCE)))
        except ValueError:
            self.send_json(400, {"error": "Confidence must be between 5% and 90%."})
            return
        if not 0.05 <= confidence <= 0.90:
            self.send_json(400, {"error": "Confidence must be between 5% and 90%."})
            return

        try:
            image_bytes = self.rfile.read(content_length)
            if len(image_bytes) != content_length:
                self.send_json(400, {"error": "The image upload was incomplete. Please try again."})
                return
            with Image.open(BytesIO(image_bytes)) as source:
                source.verify()
            with Image.open(BytesIO(image_bytes)) as source:
                image = source.convert("RGB")

            boxes, elapsed_ms = _predict_boxes(image, model_id, confidence)
            annotated = image.copy()
            painter = ImageDraw.Draw(annotated)
            for box in boxes:
                painter.rectangle((box["x1"], box["y1"], box["x2"], box["y2"]), outline=(42, 188, 106), width=max(2, image.width // 600))
            output = BytesIO()
            annotated.save(output, format="JPEG", quality=92, optimize=True)
            count = len(boxes)
            self.send_json(
                200,
                {
                    "count": count,
                    "model": "YOLOv8m · Human-loop" if model_id == "yolov8m_loop" else MODEL_LABELS[model_id],
                    "confidence": confidence,
                    "boxes": boxes,
                    "width": image.width,
                    "height": image.height,
                    "image": "data:image/jpeg;base64," + base64.b64encode(output.getvalue()).decode("ascii"),
                    "inference_ms": round(elapsed_ms, 1),
                },
            )
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
            self.send_json(400, {"error": "The image could not be read. Try a JPG, PNG, or WEBP file."})
        except Exception as error:
            traceback.print_exc()
            self.send_json(500, {"error": f"Detection failed: {error}"})

    def log_message(self, format_string: str, *args) -> None:
        print(f"[{datetime.now():%H:%M:%S}] {self.address_string()} {format_string % args}")


def available_server() -> LocalDetectorServer:
    return LocalDetectorServer(("127.0.0.1", 0), RequestHandler)


def main() -> None:
    if not MODEL_PATHS["baseline_v2"].is_file():
        raise FileNotFoundError(f"Baseline V2 model not found: {MODEL_PATHS['baseline_v2']}")
    if not WEB_PATH.is_file():
        raise FileNotFoundError(f"Local interface page not found: {WEB_PATH}")

    import torch
    if torch.version.cuda is not None:
        print("Using the installed PyTorch runtime for local CPU inference.")
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    load_model("baseline_v2")

    server = available_server()
    address = f"http://127.0.0.1:{server.server_address[1]}/"
    print("Palm Stalk Detector is ready on this computer.")
    print(f"Default model: {MODEL_PATHS['baseline_v2']}")
    print(f"Open: {address}")
    print("This app serves its interface and runs image detection locally.")
    threading.Timer(0.8, webbrowser.open, args=(address,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down the local detector.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
