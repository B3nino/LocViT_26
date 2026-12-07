"""Explicit supported detection families; selecting a family never rewrites trained weights."""
from pathlib import Path
from .core import UserError

FAMILIES = ("YOLO11", "YOLOv8", "Custom checkpoint")
SIZES = {"n": "Nano — smallest", "s": "Small", "m": "Medium", "l": "Large", "x": "Extra large"}

def filename(family, size):
    if family not in FAMILIES[:2] or size not in SIZES:
        raise UserError("Choose YOLO11/YOLOv8 detection and a supported n/s/m/l/x size.")
    return ("yolo11" if family == "YOLO11" else "yolov8") + size + ".pt"

def resolve(models, family, size):
    path = Path(models) / filename(family, size)
    return path if path.is_file() else None

def model_url(family, size):
    return "https://github.com/ultralytics/assets/releases/download/v8.3.0/" + filename(family, size)

