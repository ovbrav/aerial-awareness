"""Thermal-only training sets (no VisDrone RGB, no satellite data).

    python -m aerial.build_thermal

coco/thermal_v1     HIT-UAV train + every 10th BIRDSAI train frame. BIRDSAI is video, so neighbouring
                    frames are near-duplicates; every 10th keeps the variety and drops the copies.
                    The smaller set is repeated by a square-root rule (between natural and equal
                    sampling). Validation and tests are the de-duplicated core_v1_tierA ones, unrepeated.
coco/hituav_dates/fold{A,B,C}
                    HIT-UAV held out by capture date. The official split puts test frames next to
                    training frames from the same flights, so every model scores 0.88-0.89 on it; with
                    whole days held out the same detector drops to about 0.5 (Devguru thermal-uav-detection,
                    Dec 2026). These folds are the number to trust.
Same 9-class list as core_v1, so every model is scored by the same aerial.evaluate.
"""
import json
import math
import os
import random
from collections import Counter

import aerial.build_core as bc

STRIDE = 10
FOLDS = {"A": {"20201217", "20210114"},
         "B": {"20210115", "20210116", "20210118", "20210123"},
         "C": {"20210119", "20210120", "20210121"}}


def hit_dates():
    base = bc.RAW / "hit-uav/repo/normal_json/annotations"
    return {im["filename"]: im["date_captured"] for s in ("train", "val", "test")
            for im in json.loads((base / f"{s}.json").read_text())["images"]}


def link_tests(base, names=("test_thermal", "test_hituav_official")):
    for t in names:
        link = base / t
        if not link.exists():
            os.symlink(bc.ROOT / "coco/core_v1_tierA" / t, link)


def main():
    classes = json.loads((bc.ROOT / "coco/core_v1/stats.json").read_text())["classes"]
    cache = bc.ROOT / "coco/_masked"
    hit = bc.load_hit_uav()
    bc.BIRDSAI_TRAIN_STRIDE = STRIDE
    bird = [i for i in bc.load_birdsai() if i.split == "train"]
    hit_train = [i for i in hit if i.split == "train"]

    # thermal_v1
    sizes = {"hituav": len(hit_train), "birdsai": len(bird)}
    big = max(sizes.values())
    repeat = {k: max(1, round(math.sqrt(big / n))) for k, n in sizes.items()}
    train = hit_train * repeat["hituav"] + bird * repeat["birdsai"]
    base = bc.ROOT / "coco/thermal_v1"
    stats = {"train": bc.write_split(train, base / "train", cache), "repeat": repeat, "unique": sizes,
             "birdsai_stride": STRIDE, "classes": classes}
    if not (base / "valid").exists():
        os.symlink(bc.ROOT / "coco/core_v1_tierA/valid", base / "valid")
    link_tests(base)
    (base / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print("thermal_v1", stats["train"]["images"], repeat, sizes)

    # date folds (HIT-UAV only; all official splits pooled, then split by day)
    dates = hit_dates()
    rng = random.Random(0)
    for fold, test_days in FOLDS.items():
        rest = [i for i in hit if dates[i.name] not in test_days]
        test = [i for i in hit if dates[i.name] in test_days]
        rng.shuffle(rest)
        nv = len(rest) // 10
        out = bc.ROOT / "coco/hituav_dates" / f"fold{fold}"
        st = {"train": bc.write_split(rest[nv:], out / "train", cache),
              "valid": bc.write_split(rest[:nv], out / "valid", cache),
              f"fold{fold}_test": bc.write_split(test, out / f"fold{fold}_test", cache),
              "test_days": sorted(test_days), "classes": classes}
        (out / "stats.json").write_text(json.dumps(st, indent=2) + "\n")
        print("fold", fold, "test days", sorted(test_days), {k: v["images"] for k, v in st.items() if isinstance(v, dict)},
              "test persons", st[f"fold{fold}_test"]["by_class"].get("person"))


if __name__ == "__main__":
    main()
