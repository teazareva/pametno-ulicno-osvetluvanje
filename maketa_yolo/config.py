"""Shared settings for the maketa YOLOv8n project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# Our two classes. The order = the YOLO class id (0, 1).
CLASSES = ["toy_car", "figure"]

# Keywords used to map class names from public datasets onto our classes.
# Anything that matches nothing is dropped.
CLASS_KEYWORDS = {
    "toy_car": ["car", "truck", "bus", "van", "vehicle", "toy", "auto", "spielzeug"],
    "figure": ["person", "people", "human", "figure", "figurine", "minifig", "pedestrian", "man", "woman"],
}

RAW_DIR = ROOT / "data" / "raw"            # your own photos (+ .txt labels next to them)
EXTERNAL_DIR = ROOT / "data" / "external"  # downloaded public datasets
DATASET_DIR = ROOT / "data" / "dataset"    # final merged train/val/test
DATA_YAML = ROOT / "data" / "maketa.yaml"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
