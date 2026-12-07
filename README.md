# Palm Fruit Stalk Detection

Training is GPU-only on the development laptop. The local web app and model evaluation use CPU. YOLO class 0 is named `stalk`.

## Dataset validation

The copied splits contain 227 training, 25 validation, and 13 test images, with 1,717, 190, and 154 stalk annotations. All images and labels pass validation. The test manifest in this copy is normalized to match the copied test images. Ground-truth previews are in `reports/annotation_previews/`. Run `py -3.11 validate_dataset.py` to regenerate previews and `reports/dataset_validation.json`. Label files are unchanged.

## GPU training environment

Use Python 3.11 and a current NVIDIA driver. Create an isolated environment and install CUDA dependencies:

```bat
py -3.11 -m venv .venv-training
.venv-training\Scripts\python.exe -m pip install --upgrade pip
.venv-training\Scripts\python.exe -m pip install -r requirements-training.txt
.venv-training\Scripts\python.exe train.py
```

The preferred model is YOLO26n with Ultralytics 8.4.34, which was confirmed to instantiate `yolo26n.yaml`. The script checks CUDA and `nvidia-smi`, selects device 0, uses 512px images, batch 4 for 4GB VRAM, mixed precision, 150 maximum epochs, patience 30, and restrained augmentations. It refuses to train if dataset validation fails and excludes the test split. Each run is created under `runs/palm_stalk_detection/` without overwriting an existing run. Ultralytics retains logs and configuration there.

## CPU runtime and app

Run `setup_project.bat` once, then `run_project.bat`. Setup creates a separate `.venv` and installs CPU-only PyTorch and the model runtime; it does not train. Package installation may need internet on first setup. After dependencies and the checkpoint are installed, `run_project.bat` starts a standard-library Python HTTP server bound to `127.0.0.1` and opens the interface. Image upload, inference, and result rendering run on this computer without Streamlit, a hosted service, or internet access. The launcher checks for `runs/palm_stalk_baseline_v2/weights/best.pt`. The main screen is for uploading an image, viewing the marked result, and seeing the detected stalk count. Open the menu at the top left for project details, model evaluation, dataset inspection, and developer information. Image testing uses CPU at a fixed 25% confidence threshold. Uploaded images never enter the training dataset.

Evaluate validation first, then the held-out test set once configuration is final:

```bat
.venv-training\Scripts\python.exe evaluate.py --split val
.venv-training\Scripts\python.exe evaluate.py --split test
```

## Human-in-the-loop review

Open the project menu and choose **Human-in-the-loop**. Add up to 30 new JPG, PNG, or WEBP images at a time. YOLOv8m predicts stalk boxes; drag a box to move it, drag its lower-right handle to resize it, drag on empty image area to add a missed stalk, and select then delete a false detection. Save each reviewed image to write a JPEG and YOLO label under `human_loop/images/` and `human_loop/labels/`.

Nothing is added to training until **Save corrected & next** is clicked. To fine-tune, install the project's isolated GPU dependencies once with `setup_training.bat`, then choose **Fine-tune with reviewed set**. Each cycle starts from the prior human-loop YOLOv8m checkpoint (or the existing YOLOv8m checkpoint on the first cycle) and trains on the original training split plus all saved corrections. It evaluates on the existing validation split. The held-out test split is not used or modified. New checkpoints, training logs, iteration data lists, and summaries are saved under `runs/human_loop/` and `human_loop/iterations/`; the active reviewed checkpoint is recorded in `human_loop/current_model.txt`.

The original detector checkpoints remain unchanged. The new **YOLOv8m · Human-loop** option becomes available after a cycle completes, so it can be used to predict and review the next batch.

## YOLOv8m experiment (`palm_fruits_4`)

This folder is an isolated copy of the project and dataset. The original `palm_fruit_3` folder is not modified. The copied test split's manifest is normalized to match its actual image files.

To train the additional YOLOv8m model, run `setup_training.bat` once and then `train_yolov8m.bat`. Training starts from the official pretrained `yolov8m.pt` checkpoint and uses the training split only (227 images), with the validation split (25 images) for model selection. The run is configured for an RTX 2050 4 GB GPU with 512-pixel images, batch size 4, up to 100 epochs, and early stopping.

The 13-image test split is held out until validation and model selection are complete. Evaluate YOLOv8m after training with:

```bat
.venv-training\Scripts\python.exe evaluate.py --split val --weights runs/palm_stalk_yolov8m/weights/best.pt --report-prefix yolov8m
.venv-training\Scripts\python.exe evaluate.py --split test --weights runs/palm_stalk_yolov8m/weights/best.pt --report-prefix yolov8m
```

When the checkpoint exists, the local image-testing interface includes YOLOv8m in its model menu. `setup_project.bat` installs the CPU runtime for local image testing; `setup_training.bat` installs the GPU training dependencies.

Both evaluation runs explicitly use CPU and save actual precision, recall, F1, mAP50, mAP50-95, per-class metrics, model size, and plots under `reports/`. The test set has only 13 images, so estimates may be unstable. Do not tune from test metrics.

## Transfer

Copy the source files, `requirements-runtime.txt`, batch files, and `runs/palm_stalk_baseline_v2/weights/best.pt` (the app expects this location). Copy dataset files only when evaluation or inspection is needed. The destination requires Python 3.11, runs CPU setup, and needs no CUDA, NVIDIA driver, or retraining.

## Latest verified run

On 2026-10-10, YOLO26n (Ultralytics 8.4.34) trained on the RTX 2050 for 78 epochs and stopped early; the selected best checkpoint was from epoch 48. We verified it with CPU-only PyTorch 2.11.0+cpu. Validation results: precision 0.342, recall 0.365, F1 0.353, mAP50 0.292, mAP50-95 0.135. Held-out test results: precision 0.433, recall 0.489, F1 0.459, mAP50 0.413, mAP50-95 0.176. The test set has only 13 images, so those estimates may be unstable. Full metrics, error counts, and plots are under `reports/`.
