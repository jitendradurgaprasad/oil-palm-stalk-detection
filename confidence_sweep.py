"""Sweep inference confidence on validation data and report one-to-one IoU metrics."""
from pathlib import Path
import argparse, csv, json
import numpy as np
from PIL import Image
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
SPLIT = "val"
IMAGE_SIZE = 640
PREDICTION_FLOOR = 0.001
MATCH_IOU = 0.50
THRESHOLDS = [round(x, 2) for x in np.arange(0.05, 0.901, 0.05)]
MODELS = {
    "Baseline V2": ROOT / "runs/palm_stalk_baseline_v2/weights/best.pt",
    "Baseline V3": ROOT / "runs/palm_stalk_v3/weights/best.pt",
    "YOLOv8m": ROOT / "runs/palm_stalk_yolov8m/weights/best.pt",
}

def load_ground_truth(image_path):
    label_path = ROOT / "dataset" / SPLIT / "labels" / f"{image_path.stem}.txt"
    w, h = Image.open(image_path).size
    boxes = []
    for line in label_path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        cls, cx, cy, bw, bh = line.split()
        if int(cls) != 0:
            continue
        cx, cy, bw, bh = map(float, (cx, cy, bw, bh))
        boxes.append([(cx-bw/2)*w, (cy-bh/2)*h, (cx+bw/2)*w, (cy+bh/2)*h])
    return np.asarray(boxes, dtype=np.float32).reshape(-1, 4)

def iou_matrix(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.maximum(br - tl, 0).prod(axis=2)
    area_a = np.maximum(a[:, 2:] - a[:, :2], 0).prod(axis=1)
    area_b = np.maximum(b[:, 2:] - b[:, :2], 0).prod(axis=1)
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)

def score_at_threshold(predictions, ground_truths, threshold):
    tp = fp = gt_total = 0
    for preds, gt in zip(predictions, ground_truths):
        gt_total += len(gt)
        p = preds[preds[:, 4] >= threshold]
        order = np.argsort(-p[:, 4]) if len(p) else []
        overlaps = iou_matrix(p[:, :4], gt)
        matched_gt = set()
        image_tp = 0
        for pi in order:
            for gi in np.argsort(-overlaps[pi]):
                if overlaps[pi, gi] < MATCH_IOU:
                    break
                if int(gi) not in matched_gt:
                    matched_gt.add(int(gi))
                    image_tp += 1
                    break
        tp += image_tp
        fp += len(p) - image_tp
    fn = gt_total - tp
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / gt_total if gt_total else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"confidence": round(float(threshold), 2), "true_positives": tp,
            "false_positives": fp, "false_negatives": fn, "precision": precision,
            "recall": recall, "f1": f1, "detections": tp + fp}

def main():
    global SPLIT, THRESHOLDS
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--min-confidence", type=float, default=0.05)
    parser.add_argument("--max-confidence", type=float, default=0.90)
    parser.add_argument("--step", type=float, default=0.05)
    args = parser.parse_args()
    SPLIT = args.split
    THRESHOLDS = [round(float(x), 2) for x in np.arange(args.min_confidence, args.max_confidence + args.step / 2, args.step)]
    image_paths = sorted(p for p in (ROOT / "dataset" / SPLIT / "images").glob("*")
                         if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
    ground_truths = [load_ground_truth(p) for p in image_paths]
    results = {}
    for name, weights in MODELS.items():
        if not weights.is_file():
            print(f"Skipping {name}: checkpoint missing: {weights}")
            continue
        print(f"Running {name} over {len(image_paths)} {SPLIT} images...", flush=True)
        model = YOLO(str(weights), task="detect")
        predictions = []
        for i, path in enumerate(image_paths, 1):
            result = model.predict(source=str(path), device="cpu", imgsz=IMAGE_SIZE,
                                   conf=PREDICTION_FLOOR, verbose=False, max_det=300)[0]
            if result.boxes is None or len(result.boxes) == 0:
                predictions.append(np.zeros((0, 5), dtype=np.float32))
            else:
                predictions.append(np.column_stack((result.boxes.xyxy.cpu().numpy(),
                                                    result.boxes.conf.cpu().numpy())).astype(np.float32))
            print(f"  {i}/{len(image_paths)}", end="\r", flush=True)
        print()
        rows = [score_at_threshold(predictions, ground_truths, t) for t in THRESHOLDS]
        best = max(rows, key=lambda r: (r["f1"], r["recall"], -r["false_positives"]))
        current = min(rows, key=lambda r: abs(r["confidence"] - 0.25))
        results[name] = {
            "weights": str(weights), "images": len(image_paths),
            "ground_truth_stalks": int(sum(map(len, ground_truths))),
            "image_size": IMAGE_SIZE, "matching_iou": MATCH_IOU,
            "prediction_floor_confidence": PREDICTION_FLOOR,
            "thresholds": rows, "best_f1": best,
            "at_current_interface_confidence_0_25": current,
        }
        print(f"{name}: best F1={best['f1']:.3f} at conf={best['confidence']:.2f}; "
              f"P={best['precision']:.3f}, R={best['recall']:.3f}, "
              f"FP={best['false_positives']}, FN={best['false_negatives']}", flush=True)
    out = ROOT / "reports"
    out.mkdir(exist_ok=True)
    payload = {
        "split": SPLIT, "thresholds": THRESHOLDS,
        "method": "confidence-ordered greedy one-to-one matching at IoU 0.50; predictions generated at conf=0.001; CPU; imgsz=640",
        "note": "Threshold selected on validation data; reserve the test split for final evaluation.",
        "models": results,
    }
    report_tag = ("confidence_sweep_validation_current" if SPLIT == "val"
                  else "confidence_sweep_test_005_010" if args.min_confidence == 0.05 and args.max_confidence == 0.10
                  else "confidence_sweep_test_current")
    json_path = out / f"{report_tag}.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    csv_path = out / f"{report_tag}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["model", "confidence", "detections", "true_positives", "false_positives", "false_negatives", "precision", "recall", "f1"])
        writer.writeheader()
        for model_name, data in results.items():
            for row in data["thresholds"]:
                writer.writerow({"model": model_name, **row})
    print(f"Saved {json_path}")
    print(f"Saved {csv_path}")

if __name__ == "__main__":
    main()

