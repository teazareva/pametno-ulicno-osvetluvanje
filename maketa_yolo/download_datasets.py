"""
Step 3 (optional but recommended) - Download public toy-car / toy-figure datasets
from Roboflow Universe to add more angles and variety.

Needs a free Roboflow account -> Settings -> API key:
    export ROBOFLOW_API_KEY=xxxxxxxx        (Windows: set ROBOFLOW_API_KEY=xxxxxxxx)
    python download_datasets.py

Add or remove entries in DATASETS below. To find more: search
https://universe.roboflow.com for "toy car", "die cast", "miniature people",
"minifig", open a dataset, click "Download Dataset" and copy the
workspace / project / version from the URL:
    universe.roboflow.com/<workspace>/<project>/dataset/<version>

Check each dataset's license (most are CC BY 4.0 = fine with attribution).
"""
import os

from roboflow import Roboflow

from config import EXTERNAL_DIR

DATASETS = [
    # (workspace,              project,                  version)
    ("cv-cwf",                 "toy-cars-qbiif",          5),   # toy cars
    ("projects-r5tdh",         "toy-cars-detection-lqa2y", 10), # toy cars, augmented
    ("sean-tan-oolsh",         "toycar-detection-and-tracking", 1),  # toy car/truck/bus
    ("aarush-6624a",           "identify-toy-humans",     1),   # toy human figures
]


def main():
    key = os.environ.get("ROBOFLOW_API_KEY")
    if not key:
        raise SystemExit("Set ROBOFLOW_API_KEY first (free key from roboflow.com).")
    rf = Roboflow(api_key=key)
    EXTERNAL_DIR.mkdir(parents=True, exist_ok=True)

    for ws, proj, ver in DATASETS:
        out = EXTERNAL_DIR / f"{ws}__{proj}__v{ver}"
        if out.exists():
            print(f"skip (exists): {out.name}")
            continue
        try:
            print(f"downloading {ws}/{proj} v{ver} ...")
            rf.workspace(ws).project(proj).version(ver).download("yolov8", location=str(out))
        except Exception as e:  # dataset renamed / version missing
            print(f"  !! failed: {e}  -> check the version number on the website")


if __name__ == "__main__":
    main()
