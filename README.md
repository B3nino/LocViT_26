# Local Vision Trainer (LocViT)

A standalone, local-only Windows desktop application for labeling images, isolating objects with an offline background eraser, training YOLO11 / YOLOv8 object detection models, exporting validated ONNX weights, and running live camera/video/image inference.

Everything runs on your machine. There are no cloud uploads, no telemetry, no silent package installs, and no hidden model-weight downloads.

---

## What It Offers

- **Non-destructive project library**: Imports photos into a self-contained project folder, deduplicates identical files by SHA-256, applies EXIF orientation to normalized working copies, and keeps untouched originals under `originals/`. Supports Details, Thumbnails, and Large Preview views.
- **Four annotation modes in one workspace**:
  - **Box (`B`)**: Standard axis-aligned bounding boxes.
  - **Select (`V`)**: Move, resize, reclassify, duplicate, or edit normalized coordinates.
  - **Auto Erase (`W`)**: Click an object to automatically extract its shape, fit a tight YOLO bounding box, and erase the surrounding background on the training image copy. Includes a live sensitivity slider and `+ Keep` / `- Erase` brush refinement.
  - **Freehand Keep (`L`)**: Draw directly around the object you want to keep and leave out the rest.
- **Reversible background erasing**: Supports multiple kept objects per image (masks are unioned) with selectable background fills (YOLO neutral gray `(114, 114, 114)`, white, black, or soft blur). Original photos are never altered and can be restored with one click or `Ctrl+Z`.
- **Reproducible dataset preparation**: Import existing YOLO detection `.txt` labels, YOLO dataset `.yaml`, or COCO `.json` boxes; balance train/val/test splits by random photos or by capture session; prevent duplicate/session leakage; and freeze immutable dataset snapshots with SHA-256 manifests.
- **Process-isolated local training**: Fine-tune YOLO11 or YOLOv8 (`n`, `s`, `m`, `l`, `x`) or any custom `.pt` detection checkpoint on NVIDIA CUDA or CPU, with full persistent logs and crash recovery.
- **Validated `.pt` to `.onnx` export**: Export trained weights (during training or standalone without a dataset) to static-batch float32 ONNX (opset 12), complete with host ONNX Runtime vs. PyTorch numerical parity verification, `model.json` contract, `labels.json`, SHA-256 checksums, and an `integration-bundle.zip`.
- **Explicit weight file tracking**: Live output path previews before starting a job, plus a dedicated **Your Weight Files (`.pt` & `.onnx`)** panel in Jobs & Outputs with one-click Reveal in Explorer, Copy Path, and Open in Live Test buttons.
- **Local live testing**: Test `.pt` or `.onnx` models on a webcam, still image, or video file using PyTorch, ONNX Runtime, or OpenCV DNN, with live confidence, NMS IoU, and class filtering.

---

## System Requirements

### Minimum Requirements (CPU Training & Labeling)
- **Operating System**: Windows 10 or Windows 11 (64-bit)
- **Python**: 64-bit Python 3.12 (Python 3.10–3.13 supported) with Tkinter enabled
- **CPU**: 4-core x86-64 processor
- **RAM**: 8 GB
- **Storage**: 6 GB free disk space (for isolated Python training environment, PyTorch CPU wheels, datasets, and checkpoints)
- **Display**: 1280 x 720 minimum window resolution (`1140 x 720` enforced minimum)

### Recommended Requirements (GPU Training)
- **Operating System**: Windows 11 (64-bit)
- **Python**: 64-bit Python 3.12 from python.org
- **GPU**: NVIDIA GPU with 6 GB+ VRAM (8 GB+ recommended for `s`/`m` models) and up-to-date CUDA-capable driver (CUDA 12.8 wheels supported out of the box)
- **RAM**: 16 GB or more
- **Storage**: 15 GB+ free SSD space (CUDA PyTorch wheels require several GB, plus room for snapshots and run outputs)

---

## Installation and First Launch

### Option 1: Windows One-Click Launcher (Recommended)
1. Clone or download this repository:
   ```powershell
   git clone https://github.com/B3nino/LocViT_26.git
   cd LocViT_26
   ```
2. Double-click **`Launch.cmd`** (or run `.\Launch.ps1` from PowerShell).
3. The bootstrap script verifies 64-bit Python, Tkinter, and Pillow before opening the UI. If Python is missing, it offers a `winget` install, selecting an existing interpreter, or opening the official download page.
4. On first launch, the **Setup** screen checks your training Python environment and probes CPU/CUDA.
   - If you already have a Python 3.12 environment with PyTorch + Ultralytics + ONNX, click **Browse...** to select its `python.exe` and click **Check environment**.
   - Otherwise, select **CPU** or **NVIDIA CUDA 12.8** and click **Create / repair app environment** to install all training dependencies into an isolated `workspace/training-env` folder after confirmation.
5. Once all checks pass, the app automatically unlocks and opens **Start**.

### Option 2: Manual Setup
Install UI dependencies:
```powershell
pip install -r requirements-ui.txt
```
Install training dependencies in a 64-bit Python 3.12 environment (install PyTorch for your GPU/CPU from pytorch.org first, then):
```powershell
pip install -r requirements-training.txt
```
Launch the application:
```powershell
python run.py
```

---

## Step-by-Step Usage Guide

### 1. Start and Project Creation
- From **Start**, click **File > New project...** (or **Open Library** -> **New project**).
- Enter a **Project name** and your **Classes, in order (comma separated)** — for example: `bottle, cap, label`.
- Class indices (`0, 1, 2, ...`) follow this exact order. You can append new classes later in **Library > Edit class list...**, while existing annotated class indices remain protected.
- To test the interface immediately without your own photos, click **Open sample project** on **Start**.

### 2. Import Photos (1. Library)
- Click **Import images...** for individual files or **Import folder...** to scan a folder and its subfolders (`.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`, `.tif`, `.tiff`).
- Switch the **View** dropdown between **Details**, **Thumbnails**, and **Large preview**.
- If you plan to split by recording session rather than random photos, select related photos with `Ctrl` or `Shift` and click **Set capture group...** (for example `desk-session-1`).
- Double-click any photo (or click **Annotate selected image**) to open it in **Annotate**.

### 3. Annotate and Erase Backgrounds (2. Annotate)
Select a tool from the top toolbar or press its shortcut key:

- **Box (`B`)**: Left-click and drag to draw a rectangular bounding box for the active class.
- **Select (`V`)**: Click an existing box to move it, or drag any of its four corners to resize it. Use **Duplicate**, **Delete**, or **Coords...** in the right inspector for exact edits.
- **Auto Erase (`W`)**:
  1. Click directly on the object you want to keep.
  2. The app extracts the object's shape locally and dims the excluded background in the preview, showing a green outline and dashed YOLO box.
  3. Adjust the **Sensitivity** slider if the selection is too tight or too wide.
  4. Optionally switch to **+ Keep Brush** or **- Erase Brush** to touch up any edges by painting on the canvas.
  5. Leave **Erase background** checked (default) and choose a fill mode (**Neutral gray (YOLO)** is recommended because it matches YOLO's native letterbox padding).
  6. Press **`Enter`** (or click **Confirm Object**) to add the object's tight YOLO box and apply the background erase to the training image copy.
  7. Repeat on additional objects in the same photo if needed; kept masks are unioned so all chosen objects remain visible.
- **Freehand Keep (`L`)**:
  1. Click and drag a continuous outline around the object you want to keep.
  2. Release the mouse to close the shape and preview the cutout.
  3. Refine with **+ Keep Brush** / **- Erase Brush** if needed, then press **`Enter`** (or click **Confirm Object**).

**Restoring originals**: Every original image stays untouched inside `<project>/originals/`. Click **Restore Original** in the cutout bar (or press `Ctrl+Z`) at any time to revert the image back to its original background.

**Finishing an image**:
- Slide **Done labeling** right when all objects on the photo are reviewed, or click **Save & Next** to approve and move directly to the next photo.
- For photos with no target objects, remove any boxes and click **Mark reviewed negative**.

**Annotation Keyboard Shortcuts**:

| Key | Action |
| --- | --- |
| `B` | Box tool |
| `V` | Select / move / resize tool |
| `W` | Auto Erase (pick object) tool |
| `L` | Freehand Keep (lasso) tool |
| `1` – `9` | Select or reclassify active object to class 1–9 |
| `Enter` | Confirm active cutout preview |
| `Esc` | Cancel active cutout preview |
| `A` / `Left` | Previous image |
| `D` / `Right` | Next image |
| `Delete` | Delete selected object box |
| `Ctrl+Z` / `Ctrl+Y` | Undo / Redo (including background erasures) |
| `Ctrl+S` | Save project |
| Mouse wheel | Zoom in/out at cursor |
| Middle-click drag | Pan canvas |

### 4. Prepare Dataset and Freeze Snapshot (3. Dataset)
- Only **approved** images and **reviewed negatives** are included in training snapshots. Pending or flagged images are excluded automatically.
- Choose a **Split method**:
  - **Random photos**: Shuffles finished images into your Training / Validation / Test percentage targets and generates group names automatically. Exact duplicate images always stay in the same split.
  - **Keep capture groups**: Keeps entire capture sessions together in one split to prevent scene leakage.
- Click **Preview balanced split** to inspect the proposed counts, then click **Apply preview** (undoable with `Ctrl+Z` or **Undo split change**).
- If you already have labeled data, you can import it here via **Import YOLO labels...**, **Import COCO boxes...**, or **Inspect / import YOLO dataset YAML...** (imported labels require review before freezing).
- Once validation shows zero errors, click **Freeze YOLO dataset**. This creates an immutable snapshot folder under `<project>/snapshots/<timestamp>/` containing `images/`, `labels/`, `data.yaml`, and `manifest.json`.

### 5. Train Locally (4. Train)
The Train screen is organized into three numbered sections:

1. **Input Starting Weights (`.pt`)**:
   - Choose **YOLO11** or **YOLOv8** and size (`n`, `s`, `m`, `l`, `x`), then click **Use selected model** (or **Download selected weights** to fetch that exact official Ultralytics checkpoint after confirmation).
   - Or browse to any custom local detection `.pt` file to continue fine-tuning.
2. **Training Settings**:
   - Select your frozen snapshot's `data.yaml` (auto-filled with your latest snapshot).
   - Set **Epochs**, **Batch size**, **Device** (`0` for CUDA GPU or `cpu`), **Image size** (`320`, `512`, or `640`), and **Output format** (`Both`, `YOLO checkpoint`, or `ONNX`).
3. **Where Your Actual Weight Files Will Be Saved (`.pt` & `.onnx`)**:
   - Choose an empty output folder. The live preview box shows the exact paths where your `.pt` and `.onnx` files will be written before you click **Start Local Training**.

### 6. Convert Existing `.pt` to `.onnx` Without Training (5. Export Weights)
- Open **Export Weights**, browse to any trained YOLO11/YOLOv8 detection `.pt` file, select the image size and output folder, and click **Export ONNX Weights**.
- No dataset or training run is required. The worker exports static-batch float32 ONNX (opset 12), checks graph integrity, verifies PyTorch vs. ONNX Runtime numerical parity, embeds metadata, and writes `model.onnx`, `model.json`, `labels.json`, `validation.json`, `provenance.json`, and `integration-bundle.zip`.

### 7. Where to Find Your Actual Weight Files (`.pt` & `.onnx`)
After any training or export job completes:
- Open **Jobs & Outputs** and select the completed job row.
- The **Your Weight Files (`.pt` & `.onnx`)** panel appears directly above the log, listing each generated artifact with one-click buttons:
  - **Reveal in Explorer**: Opens File Explorer with that exact file highlighted.
  - **Copy Path**: Copies the full local file path to your clipboard.
  - **Open in Live Test**: Loads that `.pt` or `.onnx` file directly into the **Live Test** screen.

Exact output locations inside your chosen `<output>` folder:
- **Training run (`Train`)**:
  - YOLO PyTorch weights: `<output>/model.pt` (full Ultralytics checkpoints also kept in `<output>/training/weights/best.pt` and `last.pt`)
  - ONNX model (when format is `Both` or `ONNX`): `<output>/export/model.onnx`
  - ONNX metadata & bundle: `<output>/export/model.json`, `<output>/export/labels.json`, `<output>/export/integration-bundle.zip`
- **Standalone conversion (`Export Weights`)**:
  - ONNX model: `<output>/model.onnx`
  - Metadata & bundle: `<output>/model.json`, `<output>/labels.json`, `<output>/integration-bundle.zip`
  - YOLO copy (when format is `Both`): `<output>/model.pt`

### 8. Live Model Testing (6. Live Test)
- Select a `.pt` or `.onnx` file (or click **Open in Live Test** from **Jobs & Outputs**). Companion `model.json` contracts are detected automatically.
- Choose **ONNX Runtime** or **OpenCV** (for `.onnx`) or **CUDA / CPU** (for `.pt`), adjust **Confidence**, **NMS IoU**, and optional **Classes** filter.
- Click **Start camera**, **Test image...**, or **Test video...** to run local inference with live detection boxes, scores, FPS, and inference latency.

---

## Example Formats

### Project Directory Layout
```text
workspace/
  projects/
    my-detector/
      project.json            # Classes, image metadata, boxes, polygons, splits
      originals/              # Untouched original photos (never modified)
      images/                 # Normalized RGB training copies (with optional bg erase)
      masks/                  # Full-resolution L-mode cutout masks for bg-erased images
      snapshots/
        20261207-143000-a1b2c3/
          data.yaml
          manifest.json
          images/{train,val,test}/
          labels/{train,val,test}/
      runs/
        run-20261207-144500/
          model.pt            # Trained YOLO weights
          metrics.json
          provenance.json
          training/weights/{best.pt,last.pt}
          export/
            model.onnx        # Exported ONNX weights
            model.json        # Input/output tensor contract & SHA-256
            labels.json       # Class index-to-name mapping
            validation.json   # Host parity check results
            integration-bundle.zip
```

### YOLO Detection Label Format (`.txt`)
Five space-separated columns per line (`class_id x_center y_center width height`), all coordinates normalized to `[0, 1]`:
```text
0 0.46875000 0.50000000 0.43750000 0.50000000
1 0.78125000 0.31250000 0.15625000 0.22500000
```
Only 5-column axis-aligned detection labels are accepted for import. Segmentation polygons and pose keypoints are rejected rather than silently truncated.

### Frozen Snapshot `data.yaml`
```yaml
path: "C:/path/to/project/snapshots/20261207-143000-a1b2c3"
train: images/train
val: images/val
test: images/test
names:
  0: "bottle"
  1: "cap"
  2: "label"
```

### COCO Detection Import/Export Format (`.json`)
```json
{
  "images": [
    { "id": 1, "file_name": "images/sample.png", "width": 640, "height": 480 }
  ],
  "annotations": [
    { "id": 1, "image_id": 1, "category_id": 0, "bbox": [160.0, 120.0, 280.0, 240.0], "area": 67200.0, "iscrowd": 0 }
  ],
  "categories": [
    { "id": 0, "name": "bottle" }
  ]
}
```

### Exported ONNX Contract (`model.json`)
```json
{
  "schemaVersion": 1,
  "model": "model.onnx",
  "task": "object_detection",
  "architecture": "YOLO standard detection",
  "classes": { "0": "bottle", "1": "cap" },
  "input": {
    "name": "images",
    "shape": [1, 3, 512, 512],
    "dtype": "float32",
    "color": "RGB",
    "resize": "centered letterbox padding 114",
    "normalization": "divide by 255"
  },
  "output": {
    "name": "output0",
    "shape": [1, 6, 5376],
    "layout": "cx,cy,w,h then class scores; no objectness"
  },
  "opset": 12,
  "precision": "float32",
  "dynamic": false,
  "embedded_nms": false,
  "postprocess": { "nms": "external, class-aware", "iou": 0.45, "confidence": 0.35 },
  "sha256": "..."
}
```

---

## Source Layout and Tests

- `run.py` — Application entry point and workspace lock guard
- `lvt/ui.py` — Desktop GUI, annotation canvas, cutout controls, and weight output panels
- `lvt/cutout.py` — Offline edge-aware Auto Background Eraser, Freehand Keep-Draw, brush refinement, and background compositing
- `lvt/core.py` — Portable project storage, validation, undo/redo, COCO/YOLO I/O, snapshots, and diagnostics
- `lvt/worker.py` — Process-isolated training, label suggestion, and ONNX export/parity validation worker
- `lvt/live.py` — Local camera, video, and image inference engine (PyTorch, ONNX Runtime, OpenCV)
- `lvt/splits.py` — Balanced random and capture-group dataset splitting with duplicate protection
- `lvt/jobs.py` — Durable worker job lifecycle and unclean-exit recovery
- `lvt/catalog.py` & `lvt/downloads.py` — Official YOLO11/YOLOv8 weight catalog and user-confirmed downloads
- `lvt/setup_runtime.py` — Environment health probing and isolated `training-env` installer
- `tests/` — Unit tests covering storage, splits, cutout/background erasing, dataset import, preview locking, decoder, and worker checks

Run the test suite:
```powershell
python -m unittest discover -s tests -v
```

---

## Scope and Licensing Notes

- **Supported task**: Axis-aligned object detection (`YOLO11` / `YOLOv8` standard detection heads `[1, 4+classes, predictions]`).
- **Not included**: Segmentation-mask (`-seg`) training, pose/OBB training, video object tracking, cloud sync, or multi-user collaboration.
- **Dependencies and weights**: PyTorch, Ultralytics, ONNX Runtime, OpenCV, and pretrained YOLO weights retain their respective upstream licenses.
