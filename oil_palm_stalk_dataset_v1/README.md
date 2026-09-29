# Oil Palm Stalk Detection Dataset v1

## Purpose
First-stage object-detection dataset for the internship project "Oil Palm Fruit Bunch Stalk Detection and Excess Stalk Localization Using Computer Vision".

The first model should detect visible palm-fruit-bunch stalks. The >3-inch decision is NOT encoded as a class yet.

## Dataset sources
- Train: official photographs extracted from `Oilpalm project file 1.pdf`.
- Test: official photographs extracted from the same PDF.
- Validation: the 4 images previously collected by the project from Google Images.

## Split
- Train: 126 official images
- Validation: 4 Google Images
- Test: 32 official images
- Total: 162 images

## Directory structure
```
train/images/
train/labels/
validation/images/
validation/labels/
test/images/
test/labels/
classes.txt
data.yaml
split_manifest.csv
```

## Naming
- `train_001.jpg`, `train_002.jpg`, ... = official training images
- `validation_001.jpg`, ... = Google validation images
- `test_001.jpg`, ... = official test images

The `split_manifest.csv` maps each official image back to its PDF page.

## Important annotation note
Many official PDF photographs contain yellow circles drawn over regions of interest. These circles appear to be intended as human markings, but their exact meaning must be confirmed with the supervisor before treating them as annotation guidance.

Do not assume the circles are ground truth. Also, do not train a model directly on marked images without considering label leakage: the model could learn the yellow circle instead of the stalk appearance. Ideally, obtain the original unmarked photographs. If that is impossible, use the circles only as a manual annotation aid and inspect/clean the images before training.

## Excluded official pages
Pages 21, 34, 45, 52, 118, 119, 148 and 158 were excluded because they contain multi-photo collages. Page 65 is a phone screenshot. Page 159 is an ID-card screenshot. Pages 169-174 are documents/financial records and were excluded from the object-detection dataset.

## Annotation class
Only one class for the first experiment:
- `0 = stalk`

Annotate every visible target stalk in an image. If no visible stalk is present, keep the image as a negative image and leave its label file empty/absent. Do not label fruit bunches, leaves, shadows, random brown material, or unrelated objects.

## Current status
Images are arranged and renamed, but labels are intentionally not created yet. The next step is annotation in CVAT/another YOLO-compatible tool, followed by a review of the annotations before training.
