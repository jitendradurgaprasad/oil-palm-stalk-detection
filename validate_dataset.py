"""Validate split manifests, images, and YOLO detection labels; create GT previews."""
from pathlib import Path
from PIL import Image, ImageDraw
import hashlib, json
ROOT=Path(__file__).resolve().parent
DATA=ROOT/"dataset"
OUT=ROOT/"reports"
SPLITS=("train","val","test")
def validate(write_previews=True):
    errors=[]; dupes={}; summary={}
    if write_previews: (OUT/"annotation_previews").mkdir(parents=True,exist_ok=True)
    for split in SPLITS:
        folder=DATA/split; imgs=sorted(p for p in (folder/"images").iterdir() if p.is_file())
        labels={p.stem:p for p in (folder/"labels").glob("*.txt")}
        manifest=folder/"train.txt"
        listed=manifest.read_text(encoding="utf-8-sig").splitlines() if manifest.exists() else []
        valid_paths=missing_paths=absolute_paths=relative_paths=0
        for value in listed:
            p=Path(value)
            if p.is_absolute(): absolute_paths+=1; resolved=p.resolve()
            else:
                relative_paths+=1
                if value.startswith("./"): resolved=(manifest.parent/value[2:]).resolve()
                else: resolved=(DATA/p).resolve()
            if resolved.is_file(): valid_paths+=1
            else: missing_paths+=1; errors.append(f"{split}: missing manifest path {value}")
        if {Path(x).stem for x in listed}!={p.stem for p in imgs}:
            errors.append(f"{split}: manifest filenames do not match split images")
        missing=orphan=empty=annotated=objects=invalid_files=0
        preview_dir=OUT/"annotation_previews"/split
        if write_previews: preview_dir.mkdir(parents=True,exist_ok=True)
        for im in imgs:
            lp=labels.get(im.stem)
            if lp is None: missing+=1; errors.append(f"{split}/{im.name}: matching label is missing"); continue
            try:
                with Image.open(im) as src:
                    src.verify()
                image=Image.open(im).convert("RGB"); w,h=image.size
            except Exception as exc:
                invalid_files+=1; errors.append(f"{split}/{im.name}: unreadable image: {exc}"); continue
            try: text=lp.read_text(encoding="utf-8-sig")
            except Exception as exc:
                invalid_files+=1; errors.append(f"{split}/{lp.name}: unreadable label: {exc}"); continue
            rows=[line for line in text.splitlines() if line.strip()]
            if not rows: empty+=1
            else: annotated+=1
            draw=ImageDraw.Draw(image)
            for n,line in enumerate(rows,1):
                try:
                    f=line.split()
                    if len(f)!=5: raise ValueError("expected 5 fields")
                    c=int(f[0]); x,y,bw,bh=map(float,f[1:])
                    if c!=0: raise ValueError(f"class {c} is undefined; expected class 0")
                    if not all(0<=v<=1 for v in (x,y,bw,bh)): raise ValueError("normalized coordinate outside [0,1]")
                    if bw<=0 or bh<=0: raise ValueError("width and height must be positive")
                    # A 1e-6 edge tolerance accepts six-decimal rounding only.
                    tol=1e-6
                    if x-bw/2 < -tol or y-bh/2 < -tol or x+bw/2 > 1+tol or y+bh/2 > 1+tol: raise ValueError("bounding box extends beyond image")
                    objects+=1
                    draw.rectangle((max(0,(x-bw/2)*w),max(0,(y-bh/2)*h),min(w,(x+bw/2)*w),min(h,(y+bh/2)*h)),outline="lime",width=max(2,w//500))
                except Exception as exc:
                    invalid_files+=1; errors.append(f"{split}/{lp.name}:{n}: {exc}: {line}")
            digest=hashlib.sha256(im.read_bytes()).hexdigest()
            if digest in dupes: errors.append(f"duplicate image content: {dupes[digest]} and {split}/{im.name}")
            dupes[digest]=f"{split}/{im.name}"
            if write_previews: image.save(preview_dir/(im.stem+".jpg"),quality=90)
        orphan=len(set(labels)-{p.stem for p in imgs})
        if orphan: errors.append(f"{split}: {orphan} orphan label files")
        summary[split]={"images":len(imgs),"manifest_entries":len(listed),"absolute_paths":absolute_paths,"relative_paths":relative_paths,"valid_paths":valid_paths,"missing_paths":missing_paths,"label_files":len(labels),"annotated_label_files":annotated,"empty_label_files":empty,"missing_labels":missing,"orphan_labels":orphan,"invalid_annotation_lines_or_files":invalid_files,"objects":objects}
    result={"dataset_yaml":str(DATA/"data.yaml"),"class_names":{"0":"stalk"},"splits":summary,"errors":errors}
    OUT.mkdir(exist_ok=True); (OUT/"dataset_validation.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    return result
if __name__=="__main__":
    print(json.dumps(validate(),indent=2))
