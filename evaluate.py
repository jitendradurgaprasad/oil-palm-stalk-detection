"""Validation or held-out test evaluation for a trained YOLO checkpoint."""
from pathlib import Path
import argparse,json,os,time
from ultralytics import YOLO
ROOT=Path(__file__).resolve().parent
os.chdir(ROOT)
p=argparse.ArgumentParser(); p.add_argument("--split",choices=("val","test"),required=True); p.add_argument("--weights",default="runs/palm_stalk_baseline_v2/weights/best.pt"); p.add_argument("--report-prefix",default="")
args=p.parse_args(); weights=(ROOT/args.weights).resolve()
if not weights.is_file(): raise SystemExit(f"Checkpoint missing: {weights}")
model=YOLO(str(weights),task="detect")
name=f"{args.split}_{time.strftime('%Y%m%d_%H%M%S')}"
metrics=model.val(data=str(ROOT/"dataset/data.yaml"),split=args.split,device="cpu",plots=True,project=str(ROOT/"reports/evaluation"),name=name,exist_ok=False)
box=metrics.box
image_count=25 if args.split=="val" else 13
speed=getattr(metrics,"speed",{}) or {}
matrix=getattr(getattr(metrics,"confusion_matrix",None),"matrix",None)
false_negative=false_positive=None
if matrix is not None and len(matrix)>1:
    false_positive=int(matrix[:-1,-1].sum())
    false_negative=int(matrix[-1,:-1].sum())
result={"split":args.split,"images":image_count,
 "weights":str(weights),"model_size_bytes":weights.stat().st_size,"precision":float(box.mp),"recall":float(box.mr),
 "map50":float(box.map50),"map50_95":float(box.map),"per_class":{},"plots_dir":str(ROOT/"reports/evaluation"/name),
 "false_positives":false_positive,"false_negatives":false_negative,"inference_time_ms_per_image":float(speed.get("inference",0))}
for i,n in enumerate(model.names.values()):
 result["per_class"][str(n)]={"precision":float(box.p[i]),"recall":float(box.r[i]),"f1":float(box.f1[i]),"map50":float(box.ap50[i]),"map50_95":float(box.ap[i])}
result["f1"]=2*result["precision"]*result["recall"]/(result["precision"]+result["recall"]) if result["precision"]+result["recall"] else 0.0
prefix=f"{args.report_prefix.strip()}_" if args.report_prefix.strip() else ""
out=ROOT/"reports"/f"{prefix}{args.split}_evaluation.json"; out.write_text(json.dumps(result,indent=2),encoding="utf-8")
print(json.dumps(result,indent=2))
