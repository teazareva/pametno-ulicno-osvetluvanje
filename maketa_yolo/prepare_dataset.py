"""
Step 4 - Merge your own photos + downloaded datasets into one YOLO dataset
with our 2 classes, split into train/val/test, and write data/maketa.yaml.

Your own photos are ALWAYS used for val/test too, so the scores you see reflect
the real maketa, not internet pictures.

Usage:
    python prepare_dataset.py
    python prepare_dataset.py --val 0.15 --test 0.10 --no-external
"""
import argparse
import random
import shutil
from pathlib import Path

import yaml

from config import (CLASSES, CLASS_KEYWORDS, RAW_DIR, EXTERNAL_DIR,
                    DATASET_DIR, DATA_YAML, IMAGE_EXTS)


def map_name(name: str):
    """Map a foreign class name to our class id (or None to drop it)."""
    n = name.lower()
    for our_id, our_name in enumerate(CLASSES):
        if any(k in n for k in CLASS_KEYWORDS[our_name]):
            return our_id
    return None


def read_names(ds_dir: Path):
    y = next(ds_dir.glob("data.yaml"), None)
    if not y:
        return None
    names = yaml.safe_load(y.read_text()).get("names", [])
    return list(names.values()) if isinstance(names, dict) else list(names)


def collect_own(keep_empty=False):
    """Own photos with labels. Photos whose .txt is EMPTY are skipped by default:
    they are usually photos nobody labeled yet, and training on them would teach
    the model that the cars/figures in them are background."""
    pairs, n_missing, n_empty = [], 0, 0
    boxes = [0] * len(CLASSES)
    imgs_with = [0] * len(CLASSES)
    for img in sorted(RAW_DIR.glob("*")):
        if img.suffix.lower() not in IMAGE_EXTS:
            continue
        lbl = img.with_suffix(".txt")
        if not lbl.exists():
            n_missing += 1
            continue
        ids = [int(l.split()[0]) for l in lbl.read_text().splitlines() if len(l.split()) == 5]
        if not ids and not keep_empty:
            n_empty += 1
            continue
        for c in set(ids):
            if c < len(CLASSES):
                imgs_with[c] += 1
        for c in ids:
            if c < len(CLASSES):
                boxes[c] += 1
        pairs.append((img, lbl, None))  # None = already our class ids
    print(f"  used: {len(pairs)}   skipped (no .txt): {n_missing}   "
          f"skipped (empty .txt): {n_empty}")
    for i, name in enumerate(CLASSES):
        print(f"  {name:8s}: {boxes[i]} boxes in {imgs_with[i]} photos")
        if imgs_with[i] < 30:
            print(f"  !! only {imgs_with[i]} photos with '{name}' - label more for good results")
    return pairs


def collect_external():
    pairs = []
    if not EXTERNAL_DIR.exists():
        return pairs
    for ds in sorted(p for p in EXTERNAL_DIR.iterdir() if p.is_dir()):
        names = read_names(ds)
        if not names:
            continue
        remap = {i: map_name(n) for i, n in enumerate(names)}
        print(f"  {ds.name}: " + ", ".join(f"{n}->{CLASSES[remap[i]] if remap[i] is not None else 'DROP'}"
                                           for i, n in enumerate(names)))
        for img in ds.rglob("*"):
            if img.suffix.lower() in IMAGE_EXTS and img.parent.name == "images":
                lbl = img.parent.parent / "labels" / (img.stem + ".txt")
                if lbl.exists():
                    pairs.append((img, lbl, remap))
    return pairs


def write_pair(img, lbl, remap, split, idx, prefix):
    out_img = DATASET_DIR / split / "images" / f"{prefix}_{idx:06d}{img.suffix.lower()}"
    out_lbl = DATASET_DIR / split / "labels" / f"{prefix}_{idx:06d}.txt"
    shutil.copy2(img, out_img)
    lines = []
    for line in lbl.read_text().splitlines():
        parts = line.split()
        if len(parts) != 5:          # skip polygons / broken lines
            continue
        cid = int(parts[0])
        new = cid if remap is None else remap.get(cid)
        if new is not None:
            lines.append(" ".join([str(new)] + parts[1:]))
    out_lbl.write_text("\n".join(lines) + ("\n" if lines else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--test", type=float, default=0.10)
    ap.add_argument("--no-external", action="store_true")
    ap.add_argument("--keep-empty", action="store_true",
                    help="also use photos with an empty .txt (only if they REALLY show an empty street)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    random.seed(args.seed)

    if DATASET_DIR.exists():
        shutil.rmtree(DATASET_DIR)
    for s in ("train", "val", "test"):
        (DATASET_DIR / s / "images").mkdir(parents=True)
        (DATASET_DIR / s / "labels").mkdir(parents=True)

    print("Own photos:")
    own = collect_own(args.keep_empty)
    random.shuffle(own)
    n_val, n_test = int(len(own) * args.val), int(len(own) * args.test)
    splits = {"val": own[:n_val], "test": own[n_val:n_val + n_test], "train": own[n_val + n_test:]}

    ext = [] if args.no_external else collect_external()
    print(f"External images: {len(ext)}")
    splits["train"] += ext  # internet images only go to training

    for split, items in splits.items():
        for i, (img, lbl, remap) in enumerate(items):
            write_pair(img, lbl, remap, split, i, "own" if remap is None else "ext")
        print(f"{split:5s}: {len(items)} images")

    if not splits["val"]:
        print("WARNING: no own labeled photos for validation - using train as val.")
    DATA_YAML.write_text(yaml.safe_dump({
        "path": str(DATASET_DIR),
        "train": "train/images",
        "val": "val/images" if splits["val"] else "train/images",
        "test": "test/images",
        "names": {i: n for i, n in enumerate(CLASSES)},
    }, sort_keys=False))
    print(f"Wrote {DATA_YAML}")


if __name__ == "__main__":
    main()
