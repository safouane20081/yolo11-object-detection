# YOLOv11 Object Detection Project

This is a complete Python project for object detection with two independent YOLOv11 pipelines:

- Pipeline 1: pre-trained YOLOv11 inference on a single image.
- Pipeline 2: custom YOLOv11 training from a YOLO-format dataset and prediction with `best.pt`.

![Detection result on the sample room image](docs/room_annotated.jpg)

The code is organized as an installable package under `src/object_detection_project`, with typed functions, logging, validation, reusable drawing utilities, and command-line entry points.

## Project Structure

```text
.
├── configs/
│   └── dataset.yaml
├── images/
│   └── room.jpg
├── outputs/
├── src/
│   └── object_detection_project/
│       ├── drawing.py
│       ├── logging_config.py
│       ├── paths.py
│       ├── pipeline1_inference.py
│       ├── pipeline2_train.py
│       ├── predict_custom.py
│       ├── summary.py
│       └── yolo.py
├── tests/
│   └── test_summary.py
├── main.py
├── pipeline1_inference.py
├── train_custom.py
├── predict_custom.py
├── pyproject.toml
└── requirements.txt
```

## Installation

Use Python 3.10 or newer. A virtual environment is strongly recommended.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .[dev]
```

If your shell does not accept the optional dependency syntax, install the runtime and test tools separately:

```powershell
python -m pip install -e .
python -m pip install pytest ruff
```

For GPU training, install the PyTorch build that matches your CUDA version before installing Ultralytics. See the official PyTorch installation selector for the correct command for your machine.

## Pipeline 1: Pre-Trained Inference

Pipeline 1 loads a pre-trained YOLOv11 model, detects all supported COCO classes in one image, draws colored bounding boxes with class labels and confidence scores, saves the annotated image, and prints a terminal summary.

Run with the included sample image:

```powershell
python main.py --image images/room.jpg --model yolo11n --output-dir outputs --conf 0.25
```

Equivalent module and console-script commands:

```powershell
python -m object_detection_project.pipeline1_inference --image images/room.jpg
yolo11-infer --image images/room.jpg
```

Useful options:

```powershell
python main.py `
  --image images/room.jpg `
  --model yolo11s `
  --conf 0.35 `
  --imgsz 640 `
  --device cpu `
  --output-dir outputs
```

Model names can be `yolo11n`, `yolo11s`, `yolo11m`, `yolo11l`, or `yolo11x`. The scripts also accept explicit `.pt` paths.

Output images are saved as:

```text
outputs/<input_stem>_annotated.<extension>
```

## Pipeline 2: Custom Training

Pipeline 2 trains a custom YOLOv11 detector from a user-provided dataset in YOLO format. Training artifacts are written by Ultralytics into `runs/train/<run_name>/`, including logs, checkpoints, metrics plots, validation results, and `weights/best.pt`.

### Dataset Format

Your dataset should follow this layout:

```text
datasets/my_dataset/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── labels/
    ├── train/
    ├── val/
    └── test/
```

Each image should have a matching `.txt` label file with normalized YOLO boxes:

```text
class_id x_center y_center width height
```

Example:

```text
0 0.512 0.433 0.220 0.310
```

### Configure `dataset.yaml`

Edit `configs/dataset.yaml`:

```yaml
path: ../datasets/my_dataset
train: images/train
val: images/val
test: images/test

names:
  0: helmet
  1: vest
  2: person
```

`train`, `val`, and `test` can be relative to `path` or absolute paths. `test` is optional for training, but useful for evaluation workflows.

### Train

```powershell
python train_custom.py --data configs/dataset.yaml --model yolo11n --epochs 50 --imgsz 640 --batch 16
```

Equivalent module and console-script commands:

```powershell
python -m object_detection_project.pipeline2_train --data configs/dataset.yaml
yolo11-train --data configs/dataset.yaml
```

Common training options:

```powershell
python train_custom.py `
  --data configs/dataset.yaml `
  --model yolo11s `
  --project runs/train `
  --name custom_yolo11 `
  --epochs 100 `
  --imgsz 640 `
  --batch 16 `
  --device 0 `
  --workers 4 `
  --patience 20
```

After training, the best checkpoint is expected at:

```text
runs/train/custom_yolo11/weights/best.pt
```

## Predict With the Custom Model

Once training is complete, run inference with `best.pt`:

```powershell
python predict_custom.py --weights runs/train/custom_yolo11/weights/best.pt --image images/room.jpg --output-dir outputs
```

Equivalent module and console-script commands:

```powershell
python -m object_detection_project.predict_custom --weights runs/train/custom_yolo11/weights/best.pt --image images/room.jpg
yolo11-predict --weights runs/train/custom_yolo11/weights/best.pt --image images/room.jpg
```

This prediction script uses the same annotation and terminal-summary utilities as pipeline 1.

## Testing and Linting

```powershell
pytest
ruff check .
```

## Troubleshooting

### `ModuleNotFoundError: object_detection_project`

Install the project in editable mode:

```powershell
python -m pip install -e .
```

Or run scripts from the project root with `PYTHONPATH=src`.

### YOLO weights fail to download

The first run with `yolo11n`, `yolo11s`, and other pre-trained names may download weights. Make sure your internet connection is available. You can also download the `.pt` file manually and pass its path with `--model`.

### CUDA is not used

Check that PyTorch detects your GPU:

```powershell
python -c "import torch; print(torch.cuda.is_available())"
```

If it prints `False`, install a CUDA-compatible PyTorch build for your GPU driver.

### Dataset YAML errors

Make sure `dataset.yaml` contains `train`, `val`, and `names`. Confirm that image folders and label folders use matching filenames, for example:

```text
images/train/frame_001.jpg
labels/train/frame_001.txt
```

### Out-of-memory during training

Reduce `--batch`, reduce `--imgsz`, use a smaller base model such as `yolo11n`, or train on CPU with `--device cpu` if GPU memory is too limited.

## Notes

- Pipeline 1 and Pipeline 2 are independent. You can use pre-trained inference without training a custom model.
- Ultralytics manages most training artifacts automatically inside the configured `--project` and `--name` run directory.
- The project defaults to `yolo11n` because it is fast and lightweight; use larger variants when accuracy matters more than speed.
