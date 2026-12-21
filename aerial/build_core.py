"""Merge the detection datasets into one COCO dataset for the shared core detector.

    python -m aerial.build_core            # writes ~/datasets/aerial-awareness/coco/core_v1 and core_v1_tierA

One class list for every source (thermal and colour alike):
    person, bicycle, motorcycle, car, van, truck, bus, other_vehicle, animal

Sources and how they are split:
    HIT-UAV   (thermal, CC BY 4.0)      official train / val / test
    BIRDSAI   (thermal, CDLA-P 1.0)     TrainReal split BY VIDEO into train / valid; TestReal = test.
                                        Frames are subsampled because neighbouring video frames are near-identical.
    VisDrone  (colour, research-only)   official train / val / test-dev   (left out of core_v1_tierA)

"Don't care" / "ignored" regions (VisDrone category 0 and score 0, HIT-UAV DontCare) are painted
mid-grey in a copy of the image, so the model is never punished for firing on them.

Test sets are kept per domain (test_thermal, test_traffic) and every test image is checked against
every training image with a 64-bit difference hash; near-copies are dropped from the test set and
counted in stats.json.
"""

from __future__ import annotations

import csv
import json
import os
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(os.environ.get("AA_DATA", Path.home() / "datasets/aerial-awareness"))
RAW = ROOT / "raw"
CLASSES = ["person", "bicycle", "motorcycle", "car", "van", "truck", "bus", "other_vehicle", "animal"]
CID = {n: i for i, n in enumerate(CLASSES)}

BIRDSAI_TRAIN_STRIDE = 3   # keep every 3rd frame for training
BIRDSAI_EVAL_STRIDE = 5    # every 5th for valid / test
BIRDSAI_VALID_VIDEOS = 4   # whole videos held out for validation
SEED = 0


class Item:
    __slots__ = ("src", "name", "path", "w", "h", "boxes", "ignore", "split")

    def __init__(self, src, name, path, w, h, boxes, ignore, split):
        self.src, self.name, self.path, self.w, self.h = src, name, Path(path), w, h
        self.boxes, self.ignore, self.split = boxes, ignore, split  # boxes: [(cls, x, y, w, h)]


def clip_box(x, y, w, h, W, H):
    x0, y0 = max(0.0, x), max(0.0, y)
    x1, y1 = min(float(W), x + w), min(float(H), y + h)
    if x1 - x0 < 1 or y1 - y0 < 1:
        return None
    return x0, y0, x1 - x0, y1 - y0


# ---------------------------------------------------------------- sources
def load_hit_uav():
    base = RAW / "hit-uav/repo/normal_json"
    names = {0: "person", 1: "car", 2: "bicycle", 3: "other_vehicle"}
    out = []
    for split, tag in (("train", "train"), ("val", "valid"), ("test", "test_thermal")):
        j = json.loads((base / "annotations" / f"{split}.json").read_text())
        by_img = defaultdict(list)
        for a in j["annotation"]:
            by_img[a["image_id"]].append(a)
        for im in j["images"]:
            boxes, ignore = [], []
            for a in by_img[im["id"]]:
                b = clip_box(*a["bbox"], im["width"], im["height"])
                if b is None:
                    continue
                if a["category_id"] == 4:
                    ignore.append(b)
                elif a["category_id"] in names:
                    boxes.append((CID[names[a["category_id"]]], *b))
            out.append(Item("hituav", im["filename"], base / split / im["filename"],
                            im["width"], im["height"], boxes, ignore, tag))
    return out


def load_birdsai():
    base = RAW / "birdsai/data"
    rng = random.Random(SEED)
    out = []
    for part in ("TrainReal", "TestReal"):
        videos = sorted(p.name for p in (base / part / "images").iterdir() if p.is_dir())
        valid_videos = set()
        if part == "TrainReal":
            valid_videos = set(rng.sample(videos, BIRDSAI_VALID_VIDEOS))
        for vid in videos:
            ann = base / part / "annotations" / f"{vid}.csv"
            frames = defaultdict(list)
            if ann.exists():
                with ann.open() as f:
                    for row in csv.reader(f):
                        if len(row) < 7:
                            continue
                        fr, x, y, w, h, cls = int(row[0]), *map(float, row[2:6]), int(row[6])
                        if cls in (0, 1):
                            frames[fr].append((CID["animal"] if cls == 0 else CID["person"], x, y, w, h))
            imgs = sorted((base / part / "images" / vid).glob("*.jpg"))
            if not imgs:
                continue
            with Image.open(imgs[0]) as im0:
                W, H = im0.size
            if part == "TestReal":
                split, stride = "test_thermal", BIRDSAI_EVAL_STRIDE
            elif vid in valid_videos:
                split, stride = "valid", BIRDSAI_EVAL_STRIDE
            else:
                split, stride = "train", BIRDSAI_TRAIN_STRIDE
            for p in imgs:
                fr = int(p.stem.rsplit("_", 1)[1])
                if fr % stride:
                    continue
                boxes = [(c, *b) for c, *bb in frames.get(fr, []) if (b := clip_box(*bb, W, H))]
                out.append(Item("birdsai", f"{vid}_{fr:06d}.jpg", p, W, H, boxes, [], split))
    return out


def load_visdrone():
    base = RAW / "visdrone/data"
    names = {1: "person", 2: "person", 3: "bicycle", 4: "car", 5: "van", 6: "truck",
             7: "other_vehicle", 8: "other_vehicle", 9: "bus", 10: "motorcycle"}
    out = []
    for d, tag in (("VisDrone2019-DET-train", "train"), ("VisDrone2019-DET-val", "valid"),
                   ("VisDrone2019-DET-test-dev", "test_traffic")):
        for p in sorted((base / d / "images").glob("*.jpg")):
            with Image.open(p) as im:
                W, H = im.size
            boxes, ignore = [], []
            for line in (base / d / "annotations" / f"{p.stem}.txt").read_text().splitlines():
                v = [int(t) for t in line.strip().strip(",").split(",")[:8] if t != ""]
                if len(v) < 6:
                    continue
                x, y, w, h, score, cat = v[:6]
                b = clip_box(x, y, w, h, W, H)
                if b is None:
                    continue
                if cat == 0 or score == 0:
                    ignore.append(b)
                elif cat in names:
                    boxes.append((CID[names[cat]], *b))
            out.append(Item("visdrone", p.name, p, W, H, boxes, ignore, tag))
    return out


# ---------------------------------------------------------------- dedup
def dhash(path, size=8) -> int:
    with Image.open(path) as img:
        small = img.convert("L").resize((size + 1, size), Image.Resampling.BILINEAR)
    px = np.asarray(small, dtype=np.int16)
    return int(np.packbits((px[:, 1:] > px[:, :-1]).flatten()).view(">u8")[0])


def near_dupes(test_h, train_h, max_bits=4, chunk=256):
    test_h, train_h = np.asarray(test_h, np.uint64), np.asarray(train_h, np.uint64)
    out = np.zeros(len(test_h), bool)
    for s in range(0, len(test_h), chunk):
        out[s:s + chunk] = (np.bitwise_count(test_h[s:s + chunk, None] ^ train_h[None, :]) <= max_bits).any(1)
    return out


# ---------------------------------------------------------------- writer
def materialise(it: Item, cache: Path) -> Path:
    """Image path to link to: the original, or a grey-masked copy if it has ignore regions."""
    if not it.ignore:
        return it.path.resolve()
    dst = cache / it.src / it.name
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(it.path) as im:
            arr = np.array(im.convert("RGB"))
        for x, y, w, h in it.ignore:
            arr[int(y):int(np.ceil(y + h)), int(x):int(np.ceil(x + w))] = 114
        Image.fromarray(arr).save(dst, quality=95)
    return dst


def write_split(items, out: Path, cache: Path):
    out.mkdir(parents=True, exist_ok=True)
    coco = {"images": [], "annotations": [],
            "categories": [{"id": i, "name": n, "supercategory": "none"} for i, n in enumerate(CLASSES)]}
    aid = 0
    for iid, it in enumerate(items):
        fname = f"{it.src}__{it.name}"
        link = out / fname
        if not link.exists():
            os.symlink(materialise(it, cache), link)
        coco["images"].append({"id": iid, "file_name": fname, "width": it.w, "height": it.h, "source": it.src})
        for c, x, y, w, h in it.boxes:
            coco["annotations"].append({"id": aid, "image_id": iid, "category_id": c, "bbox": [x, y, w, h],
                                        "area": w * h, "iscrowd": 0})
            aid += 1
    (out / "_annotations.coco.json").write_text(json.dumps(coco))
    counts = defaultdict(int)
    for a in coco["annotations"]:
        counts[CLASSES[a["category_id"]]] += 1
    return {"images": len(items), "boxes": aid, "empty_images": sum(not i.boxes for i in items),
            "by_source": {s: sum(i.src == s for i in items) for s in sorted({i.src for i in items})},
            "by_class": dict(counts)}


def main():
    items = load_hit_uav() + load_birdsai() + load_visdrone()
    print(f"loaded {len(items)} images")
    hashes = {id(it): dhash(it.path) for it in items}
    train_h = [hashes[id(i)] for i in items if i.split == "train"]
    stats = {"leak_check": {}}
    keep = []
    for it in items:
        keep.append(it)
    for split in ("valid", "test_thermal", "test_traffic"):
        sel = [i for i in items if i.split == split]
        dup = near_dupes([hashes[id(i)] for i in sel], train_h)
        stats["leak_check"][split] = {"checked": len(sel), "near_copies_of_train_dropped": int(dup.sum())}
        drop = {id(i) for i, d in zip(sel, dup) if d}
        keep = [i for i in keep if id(i) not in drop]
    cache = ROOT / "coco/_masked"
    for name, sources in (("core_v1", {"hituav", "birdsai", "visdrone"}), ("core_v1_tierA", {"hituav", "birdsai"})):
        base = ROOT / "coco" / name
        s = dict(stats)
        for split in ("train", "valid", "test_thermal", "test_traffic"):
            sel = [i for i in keep if i.split == split and i.src in sources]
            if sel:
                s[split] = write_split(sel, base / split, cache)
        s["classes"] = CLASSES
        (base / "stats.json").write_text(json.dumps(s, indent=2) + "\n")
        print(name, json.dumps({k: v for k, v in s.items() if k != "classes"}, indent=1))


if __name__ == "__main__":
    main()
