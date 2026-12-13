"""thermal_v2: the training mix frozen in DECISIONS.md (2026-12-13) to close the gap on real SAR footage.

    python -m aerial.build_gap

Training = thermal_v1's HIT-UAV + BIRDSAI real frames
         + RGBTDronePerson thermal train+val (CC BY 4.0; 6,125 frames, 640x512, median person 14 px).
           rider -> person; "crowd" and "uncertain" regions are painted grey (like other ignore regions)
           so people inside them are not taught as background
         + about 5,000 BIRDSAI simulated frames that contain people, from videos spread across the set
           (CDLA-Permissive; at most a quarter of the training images)
         + 320 px tiles with 25 % overlap cut from the real training frames, about 10 % of them empty,
           sampled down to as many tiles as full frames so an epoch stays affordable on the Mac
Validation and tests are thermal_v1's (the de-duplicated core_v1_tierA ones). AIResQ and WiSARD are
never read here.

Known compromise: RGBTDronePerson labels people only, so its cars count as background for the vehicle
classes. The headline is person; vehicle scores are reported for both models so any cost shows.
"""
import csv
import json
import math
import os
import random
from collections import defaultdict
from pathlib import Path

from PIL import Image

import aerial.build_core as bc
import aerial.build_thermal as bt

RGBT = bc.RAW / "rgbtdroneperson"
SIM = bc.RAW / "birdsai/data/TrainSimulation"
SIM_FRAMES = 5000
TILE, OVERLAP, EMPTY_SHARE = 320, 0.25, 0.10
SEED = 13


def load_rgbt():
    out = []
    for split in ("train", "val"):
        d = json.loads((RGBT / "RGBTDronePerson" / f"{split}_thermal.json").read_text())
        anns = defaultdict(list)
        for a in d["annotations"]:
            anns[a["image_id"]].append(a)
        for im in d["images"]:
            p = RGBT / split / "thermal" / im["file_name"]
            if not p.exists():
                continue
            W, H = im["width"], im["height"]
            boxes, ignore = [], []
            for a in anns[im["id"]]:
                b = bc.clip_box(*a["bbox"], W, H)
                if not b:
                    continue
                if a["category_id"] in (0, 1):  # person, rider
                    boxes.append((bc.CID["person"], *b))
                else:  # crowd, uncertain
                    ignore.append(b)
            out.append(bc.Item("rgbtdp", f"{split}_{im['file_name']}", p, W, H, boxes, ignore, "train"))
    return out


def load_sim(n=SIM_FRAMES, seed=SEED):
    """Frames with at least one person, spread evenly across simulated videos."""
    rng = random.Random(seed)
    per_video = {}
    for ann in sorted((SIM / "annotations").glob("*.csv")):
        frames = defaultdict(list)
        with ann.open() as f:
            for row in csv.reader(f):
                if len(row) < 7:
                    continue
                fr, x, y, w, h, cls = int(row[0]), *map(float, row[2:6]), int(row[6])
                if cls in (0, 1):
                    frames[fr].append((bc.CID["animal"] if cls == 0 else bc.CID["person"], x, y, w, h))
        withp = [fr for fr, bs in frames.items() if any(c == bc.CID["person"] for c, *_ in bs)]
        if withp:
            per_video[ann.stem] = (frames, withp)
    quota = max(1, math.ceil(n / max(1, len(per_video))))
    out = []
    for vid, (frames, withp) in per_video.items():
        imgs = {int(p.stem.rsplit("_", 1)[1]): p for p in (SIM / "images" / vid).glob("*.jpg")}
        pick = [fr for fr in withp if fr in imgs]
        pick = sorted(rng.sample(pick, min(quota, len(pick))))
        if not pick:
            continue
        with Image.open(imgs[pick[0]]) as im0:
            W, H = im0.size
        for fr in pick:
            boxes = [(c, *b) for c, *bb in frames[fr] if (b := bc.clip_box(*bb, W, H))]
            out.append(bc.Item("birdsai_sim", f"{vid}_{fr:06d}.jpg", imgs[fr], W, H, boxes, [], "train"))
    rng.shuffle(out)
    return out[:n], len(per_video)


def tiles(items, cache: Path, n_max: int, seed=SEED):
    """Overlapping crops of each frame; boxes kept if at least half their area falls inside.
    At most n_max tiles (a random sample), so one epoch stays about twice thermal_v1's length."""
    rng = random.Random(seed)
    step = int(TILE * (1 - OVERLAP))
    full, empty = [], []
    for it in items:
        xs = list(range(0, max(1, it.w - TILE) + 1, step)) or [0]
        ys = list(range(0, max(1, it.h - TILE) + 1, step)) or [0]
        if xs[-1] + TILE < it.w:
            xs.append(it.w - TILE)
        if ys[-1] + TILE < it.h:
            ys.append(it.h - TILE)
        for x0 in xs:
            for y0 in ys:
                bx, ig = [], []
                for c, x, y, w, h in it.boxes:
                    ix0, iy0, ix1, iy1 = max(x, x0), max(y, y0), min(x + w, x0 + TILE), min(y + h, y0 + TILE)
                    if ix1 <= ix0 or iy1 <= iy0:
                        continue
                    inside = (ix1 - ix0) * (iy1 - iy0)
                    if inside >= 0.5 * w * h:
                        bx.append((c, ix0 - x0, iy0 - y0, ix1 - ix0, iy1 - iy0))
                    else:  # mostly cut off: neither a positive nor background
                        ig.append((ix0 - x0, iy0 - y0, ix1 - ix0, iy1 - iy0))
                for x, y, w, h in it.ignore:
                    ix0, iy0, ix1, iy1 = max(x, x0), max(y, y0), min(x + w, x0 + TILE), min(y + h, y0 + TILE)
                    if ix1 > ix0 and iy1 > iy0:
                        ig.append((ix0 - x0, iy0 - y0, ix1 - ix0, iy1 - iy0))
                t = (it, x0, y0, bx, ig)
                (full if bx else empty).append(t)
    n_full = min(len(full), int(n_max * (1 - EMPTY_SHARE)))
    full = rng.sample(full, n_full)
    keep_empty = rng.sample(empty, min(len(empty), int(EMPTY_SHARE / (1 - EMPTY_SHARE) * n_full)))
    out = []
    for it, x0, y0, bx, ig in full + keep_empty:
        name = f"{Path(it.name).stem}_t{x0}_{y0}.jpg"
        dst = cache / "tiles" / it.src / name
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(bc.materialise(it, cache)) as im:
                im.convert("RGB").crop((x0, y0, x0 + TILE, y0 + TILE)).save(dst, quality=95)
        out.append(bc.Item(it.src + "_tile", name, dst, TILE, TILE, bx, ig, "train"))
    return out


def main():
    classes = json.loads((bc.ROOT / "coco/core_v1/stats.json").read_text())["classes"]
    cache = bc.ROOT / "coco/_masked"
    hit = [i for i in bc.load_hit_uav() if i.split == "train"]
    bc.BIRDSAI_TRAIN_STRIDE = bt.STRIDE
    bird = [i for i in bc.load_birdsai() if i.split == "train"]
    rgbt = load_rgbt()
    sim, sim_videos = load_sim()
    real = hit + bird + rgbt
    sizes = {"hituav": len(hit), "birdsai": len(bird), "rgbtdp": len(rgbt)}
    big = max(sizes.values())
    repeat = {k: max(1, round(math.sqrt(big / n))) for k, n in sizes.items()}
    full = hit * repeat["hituav"] + bird * repeat["birdsai"] + rgbt * repeat["rgbtdp"]
    tl = tiles(real, cache, n_max=len(full))  # as many tiles as full frames
    cap = len(full) + len(tl)
    sim = sim[: min(len(sim), cap // 3)]  # simulated frames at most a quarter of the total
    train = full + tl + sim
    random.Random(SEED).shuffle(train)
    base = bc.ROOT / "coco/thermal_v2"
    stats = {"train": bc.write_split(train, base / "train", cache), "repeat": repeat, "unique": sizes,
             "tiles": len(tl), "tile": TILE, "overlap": OVERLAP, "sim_frames": len(sim), "sim_videos": sim_videos,
             "birdsai_stride": bt.STRIDE, "classes": classes}
    if not (base / "valid").exists():
        os.symlink(bc.ROOT / "coco/core_v1_tierA/valid", base / "valid")
    bt.link_tests(base)
    (base / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps({k: v for k, v in stats.items() if k != "classes"}, indent=1))


if __name__ == "__main__":
    main()
