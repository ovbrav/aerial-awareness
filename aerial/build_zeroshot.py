"""Outside test sets the models never train on: real search-and-rescue footage.

    python -m aerial.build_zeroshot          # writes coco/zeroshot/test_airesq (and test_wisard when present)

AIResQ Benchmark (Zenodo 17405074, CC BY 4.0, Buettner et al.): 1,988 thermal frames, 1280x1024 or 640x512, from
real SAR operations, one class (person), YOLO-format labels. Images are linked, not copied, and named
airesq__<file> so aerial/bootstrap.py can group them by flight (date and hour in the DJI file name).
WiSARD thermal (MIT-style notice, (c) 2022 Broyles, Hayner, Leung; IROS 2022): forest, snow, dusk and
night flights in Washington, 20-120 m. Only frames that come with a label file are used (an empty file
means no person); frames are mostly video stills, so every 5th labelled frame per flight is kept.
Named wisard__<flight>__<frame> so the bootstrap resamples whole flights.

Uses the same class list as the trained models, so `aerial.evaluate --data coco/zeroshot` works as is.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from PIL import Image

ROOT = Path(os.environ.get("AA_DATA", Path.home() / "datasets/aerial-awareness"))
CLASSES = ["person", "bicycle", "motorcycle", "car", "van", "truck", "bus", "other_vehicle", "animal"]


def build_airesq(out: Path):
    src = ROOT / "raw/airesq/Benchmark"
    out.mkdir(parents=True, exist_ok=True)
    images, anns = [], []
    for k, img in enumerate(sorted((src / "images").iterdir())):
        if img.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        with Image.open(img) as im:
            w, h = im.size
        name = f"airesq__{img.name}"
        link = out / name
        if not link.exists():
            link.symlink_to(img)
        images.append({"id": k, "file_name": name, "width": w, "height": h, "source": "airesq"})
        lab = src / "labels" / (img.stem + ".txt")
        for line in lab.read_text().split("\n") if lab.exists() else []:
            p = line.split()
            if len(p) != 5:
                continue
            c, x, y, bw, bh = int(p[0]), *map(float, p[1:])
            assert c == 0, f"unexpected class {c} in {lab}"
            box = [(x - bw / 2) * w, (y - bh / 2) * h, bw * w, bh * h]
            anns.append({"id": len(anns) + 1, "image_id": k, "category_id": 0, "bbox": [round(v, 2) for v in box],
                         "area": round(box[2] * box[3], 1), "iscrowd": 0})
    (out / "_annotations.coco.json").write_text(json.dumps({
        "images": images, "annotations": anns,
        "categories": [{"id": i, "name": n, "supercategory": "none"} for i, n in enumerate(CLASSES)],
        "info": {"source": "AIResQ Benchmark, Zenodo 17405074, CC BY 4.0"}}))
    return len(images), len(anns)


def build_wisard(out: Path, stride: int = 5):
    src = ROOT / "raw/wisard/thermal"
    out.mkdir(parents=True, exist_ok=True)
    images, anns = [], []
    for flight in sorted(p for p in src.iterdir() if p.is_dir()):
        pairs = sorted(i for i in flight.iterdir() if i.suffix.lower() in (".jpg", ".jpeg") and i.with_suffix(".txt").exists())
        for img in pairs[::stride]:
            with Image.open(img) as im:
                w, h = im.size
            k = len(images)
            name = f"wisard__{flight.name}__{img.stem.replace(' ', '_')}{img.suffix.lower()}"
            link = out / name
            if not link.exists():
                link.symlink_to(img)
            images.append({"id": k, "file_name": name, "width": w, "height": h, "source": "wisard"})
            for line in img.with_suffix(".txt").read_text().split("\n"):
                p = line.split()
                if len(p) != 5:
                    continue
                c, x, y, bw, bh = int(p[0]), *map(float, p[1:])
                box = [(x - bw / 2) * w, (y - bh / 2) * h, bw * w, bh * h]
                anns.append({"id": len(anns) + 1, "image_id": k, "category_id": 0, "bbox": [round(v, 2) for v in box],
                             "area": round(box[2] * box[3], 1), "iscrowd": 0})
    (out / "_annotations.coco.json").write_text(json.dumps({
        "images": images, "annotations": anns,
        "categories": [{"id": i, "name": n, "supercategory": "none"} for i, n in enumerate(CLASSES)],
        "info": {"source": "WiSARD thermal, every 5th labelled frame; MIT-style notice (c) 2022 Broyles, Hayner, Leung"}}))
    return len(images), len(anns)


def main():
    base = ROOT / "coco/zeroshot"
    base.mkdir(parents=True, exist_ok=True)
    (base / "stats.json").write_text(json.dumps({"classes": CLASSES}))
    n, b = build_airesq(base / "test_airesq")
    print(f"test_airesq: {n} images, {b} people")
    if (ROOT / "raw/wisard/thermal").exists():
        n, b = build_wisard(base / "test_wisard")
        print(f"test_wisard: {n} images, {b} people")


if __name__ == "__main__":
    main()
