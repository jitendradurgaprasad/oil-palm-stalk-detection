from pathlib import Path
from random import Random
from PIL import Image, ImageEnhance, ImageOps

ROOT = Path(__file__).resolve().parent
TRAIN = ROOT / "dataset" / "train"
IMAGES = TRAIN / "images"
LABELS = TRAIN / "labels"
MANIFEST = TRAIN / "train.txt"
PREFIX = "augv3_"


def read_labels(path):
    raw = path.read_text(encoding="utf-8-sig") if path.exists() else ""
    rows = []
    for line in raw.splitlines():
        if line.strip():
            fields = line.split()
            if len(fields) != 5:
                raise ValueError(f"Bad YOLO row in {path}: {line}")
            cls = fields[0]
            x, y, w, h = map(float, fields[1:])
            rows.append((cls, x, y, w, h))
    return rows


def main():
    originals = sorted(p for p in IMAGES.glob("*.jpg") if not p.stem.startswith(PREFIX))
    if len(originals) != 89:
        raise SystemExit(f"Expected 89 original train JPGs; found {len(originals)}. No augmentation written.")
    manifest_rows = MANIFEST.read_text(encoding="utf-8-sig").splitlines()
    if any(PREFIX in row for row in manifest_rows):
        raise SystemExit("v3 augmentation entries already exist in train.txt; refusing to duplicate them.")

    selected_long = set()
    parsed = {}
    for image in originals:
        label = LABELS / f"{image.stem}.txt"
        if not label.exists():
            raise SystemExit(f"Missing label file: {label}")
        rows = read_labels(label)
        parsed[image.stem] = rows
        if any(max(w / h, h / w) >= 2.0 for _, _, _, w, h in rows):
            selected_long.add(image.stem)

    destinations = []
    for image in originals:
        stem = image.stem
        label = LABELS / f"{stem}.txt"
        light_image = IMAGES / f"{PREFIX}light_{stem}.jpg"
        light_label = LABELS / f"{PREFIX}light_{stem}.txt"
        flip_image = IMAGES / f"{PREFIX}longflip_{stem}.jpg"
        flip_label = LABELS / f"{PREFIX}longflip_{stem}.txt"
        targets = [(light_image, light_label)]
        if stem in selected_long:
            targets.append((flip_image, flip_label))
        for image_out, label_out in targets:
            if image_out.exists() or label_out.exists():
                raise SystemExit(f"Augmented output already exists ({image_out} or {label_out}); no files overwritten.")

        rng = Random(int(stem))
        with Image.open(image) as source:
            img = source.convert("RGB")
        light = ImageEnhance.Brightness(img).enhance(rng.uniform(0.80, 1.20))
        light = ImageEnhance.Contrast(light).enhance(rng.uniform(0.88, 1.12))
        light = ImageEnhance.Color(light).enhance(rng.uniform(0.88, 1.12))
        light.save(light_image, quality=95, subsampling=0)
        light_label.write_text(label.read_text(encoding="utf-8-sig"), encoding="utf-8")
        destinations.append(f"./images/{light_image.name}")

        if stem in selected_long:
            ImageOps.mirror(img).save(flip_image, quality=95, subsampling=0)
            flipped_rows = []
            for cls, x, y, w, h in parsed[stem]:
                flipped_rows.append(f"{cls} {1.0-x:.6f} {y:.6f} {w:.6f} {h:.6f}")
            flip_label.write_text("\n".join(flipped_rows) + ("\n" if flipped_rows else ""), encoding="utf-8")
            destinations.append(f"./images/{flip_image.name}")

    MANIFEST.write_text("\n".join(manifest_rows + destinations) + "\n", encoding="utf-8")
    print(f"Original train images: {len(originals)}")
    print(f"Photometric variants: {len(originals)}")
    print(f"Horizontal long-stalk variants: {len(selected_long)}")
    print(f"Added manifest entries: {len(destinations)}")
    print(f"Training total: {len(originals) + len(destinations)} images")

if __name__ == "__main__":
    main()
