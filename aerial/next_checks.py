"""Checks 1, 2 and 4 before the rescue model runs (DECISIONS.md, 2026-12-24 section). Saved detections and
training images only: no model is run, no GPU, nothing from POP. Check 3 (near copies) is done by
aerial/build_next.py. Results go to results/next/check<N>.json; results/next/checks.md sums them up.

    python -m aerial.next_checks 1 [--dets-root DIR]   # thermal_v2 vs thermal_v1 per WiSARD session / AIResQ date
    python -m aerial.next_checks 2                     # how much of a person box the warm spot fills
    python -m aerial.next_checks 4 [--dets-root DIR]   # merging by size vs plain 320 px tiles

All definitions are fixed here, in this file, before any of them is computed.

Check 1. Saved detections <dets-root>/results/{thermal_v1,thermal_v2}/test_{wisard,airesq}-tile320.dets.json.gz.
  Groups:
    WiSARD   one recording session = same site, date and camera, read from the folder name
             YYMMDD_Site_Camera_...: key "YYMMDD_Site_Camera" (FLIR or Enterprise). This merges the one-minute
             chunks of a recording (Carnation FLIR_IR_1..7, Karen 1..6) and every folder of one site, day and
             camera. The test set is every 5th labelled frame per folder (build_zeroshot.py).
    AIResQ   one recording date: the date in the DJI file name (DJI_YYYYMMDDhhmmss_...), or for the frames
             without one, the date of the image's own capture time (EXIF DateTime, else the DJI XMP time), the
             same source the airesq-regroup branch uses for those 12 frames.
  A group counts only if it holds at least 30 labelled people (person boxes in the test set).
  Score: COCO person AP50 (aerial.bootstrap.score, as everywhere in the project) on that group's frames.
  Fail (stop) if thermal_v2 is lower than thermal_v1 in more than half of the counted groups. A tie is
  not lower.

Check 2. Images: HIT-UAV official train (coco/hituav_only/train, person boxes), WiSARD (every labelled
  frame of every labelled folder, raw/wisard/thermal), RGBTDronePerson thermal train (person boxes only).
  Boxes: rounded to whole pixels and clipped to the image; boxes under 4 px wide or high are skipped.
  From each dataset up to 3,000 boxes are drawn without replacement with numpy default_rng(0) over the
  list of eligible boxes in file order. Images are read as 8-bit grey (PIL "L").
  For one box: ring = the pixels within m = max(2, round(0.5 * max(w, h))) px outside the box (box grown
  by m on every side, clipped, minus the box). Threshold = halfway between the median of the ring and
  the 95th percentile of the box. Warm spot = the largest 8-connected blob of box pixels above the
  threshold (scipy.ndimage.label, 3x3 structure). Width fill = blob column span / box width, height
  fill = blob row span / box height. A box with no pixel above the threshold has fills 0.
  Per dataset: median width fill and median height fill, in percent.
  Rule (DECISIONS.md): if WiSARD differs from HIT-UAV by more than 20 percentage points in width or in
  height, and RGBTDronePerson differs from HIT-UAV by 20 points or less in both, WiSARD and
  RGBTDronePerson swap roles (next_new uses RGBTDronePerson, next_ablA uses WiSARD).

Check 4. Model hituav_only, saved detections standin_monet (whole image) and standin_monet-tile320
  (320 px tiles plus the whole image, merged by NMS in evaluate.py). Size of a box = sqrt(w * h) in pixels,
  the size measure evaluate.py and sar_extra.py use. Merged set = whole-image boxes of size >= 16 plus
  tile320 boxes of size < 16 (disjoint by size, no further NMS). Score: COCO person AP50.
  Adopt merging for every model only if merged AP50 - tile320 AP50 >= 0.02 on MONET. The same merge is
  reported for test_airesq and test_wisard; those do not decide.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from aerial.bootstrap import ROOT, score

REPO = Path(__file__).resolve().parents[1]
ICLOUD = Path.home() / "Library/Mobile Documents/com~apple~CloudDocs/drone test /aerial-awareness"
OUT = REPO / "results/next"
MIN_PEOPLE = 30
N_BOXES, MIN_SIDE = 3000, 4


def _load(path: Path):
    with gzip.open(path, "rt") as f:
        d = json.load(f)
    gt = json.loads(Path(d["gt"]).read_text())
    keep = set(d["image_ids"])
    pid = d["classes"].index("person")
    images = [im for im in gt["images"] if im["id"] in keep]
    anns = [a for a in gt["annotations"] if a["image_id"] in keep and a["category_id"] == pid]
    dets = [x for x in d["dets"] if x["category_id"] == pid]
    return images, anns, dets, pid


def _ap50(images, anns, dets, pid) -> float:
    ids = {im["id"] for im in images}
    return float(score(images, [a for a in anns if a["image_id"] in ids], [x for x in dets if x["image_id"] in ids], [pid])[0])


def wisard_session(file_name: str) -> str:
    folder = file_name.split("__")[1]
    date, site, camera = folder.split("_")[:3]
    return f"{date}_{site}_{camera}"


def airesq_date(file_name: str) -> str:
    rest = file_name.partition("__")[2]
    m = re.match(r"DJI_(\d{8})\d{6}_", rest)
    if m:
        return m.group(1)
    from PIL import Image

    from aerial.sar_ops import dji_meta

    path = ROOT / "raw/airesq/Benchmark/images" / rest  # no stamp in the name: the image's own capture time
    t = Image.open(path).getexif().get(306) or dji_meta(path)["time"]
    return t[:10].replace(":", "").replace("-", "")


def check1(root: Path) -> dict:
    rows, lower, counted = [], 0, 0
    for test, key in (("test_wisard", wisard_session), ("test_airesq", airesq_date)):
        v1 = _load(root / f"results/thermal_v1/{test}-tile320.dets.json.gz")
        v2 = _load(root / f"results/thermal_v2/{test}-tile320.dets.json.gz")
        groups = defaultdict(list)
        for im in v1[0]:
            groups[key(im["file_name"])].append(im)
        by_id = {im["id"]: key(im["file_name"]) for im in v1[0]}
        people = defaultdict(int)
        for a in v1[1]:
            people[by_id[a["image_id"]]] += 1
        ids2 = {im["id"] for im in v2[0]}
        if ids2 != set(by_id):
            raise SystemExit(f"{test}: thermal_v1 and thermal_v2 were scored on different images")
        for g in sorted(groups):
            row = {"test": test, "group": g, "frames": len(groups[g]), "people": people[g]}
            if people[g] >= MIN_PEOPLE:
                a1, a2 = _ap50(groups[g], v1[1], v1[2], v1[3]), _ap50(groups[g], v2[1], v2[2], v2[3])
                row |= {"ap50_thermal_v1": round(a1, 4), "ap50_thermal_v2": round(a2, 4), "v2_lower": a2 < a1}
                counted += 1
                lower += a2 < a1
            else:
                row["note"] = f"under {MIN_PEOPLE} labelled people, not counted"
            rows.append(row)
    passed = not (lower > counted / 2)
    return {"check": 1, "groups_counted": counted, "v2_lower_in": lower, "pass": passed,
            "rule": "fail if thermal_v2 person AP50 is lower than thermal_v1 in more than half of the groups "
                    f"with >= {MIN_PEOPLE} labelled people (WiSARD sessions, AIResQ dates), tile320 saved detections",
            "groups": rows}


def _boxes_hituav():
    d = ROOT / "coco/hituav_only/train"
    j = json.loads((d / "_annotations.coco.json").read_text())
    ims = {im["id"]: im for im in j["images"]}
    pid = [c["id"] for c in j["categories"] if c["name"] == "person"][0]
    return [(d / ims[a["image_id"]]["file_name"], a["bbox"]) for a in sorted(j["annotations"], key=lambda a: (ims[a["image_id"]]["file_name"], a["id"])) if a["category_id"] == pid]


def _boxes_wisard():
    from PIL import Image
    out = []
    for folder in sorted(p for p in (ROOT / "raw/wisard/thermal").iterdir() if p.is_dir()):
        for img in sorted(i for i in folder.iterdir() if i.suffix.lower() in (".jpg", ".jpeg", ".png") and i.with_suffix(".txt").exists()):
            lines = [l.split() for l in img.with_suffix(".txt").read_text().splitlines() if len(l.split()) == 5]
            if not lines:
                continue
            with Image.open(img) as im:
                W, H = im.size
            for p in lines:
                x, y, bw, bh = map(float, p[1:])
                out.append((img, [(x - bw / 2) * W, (y - bh / 2) * H, bw * W, bh * H]))
    return out


def _boxes_rgbt():
    base = ROOT / "raw/rgbtdroneperson"
    j = json.loads((base / "RGBTDronePerson/train_thermal.json").read_text())
    ims = {im["id"]: im for im in j["images"]}
    pid = [c["id"] for c in j["categories"] if c["name"] == "person"][0]
    return [(base / "train/thermal" / ims[a["image_id"]]["file_name"], a["bbox"])
            for a in sorted(j["annotations"], key=lambda a: (ims[a["image_id"]]["file_name"], a["id"])) if a["category_id"] == pid]


def warm_fill(arr: np.ndarray, box) -> tuple[float, float] | None:
    from scipy import ndimage
    H, W = arr.shape
    x0, y0 = max(0, int(round(box[0]))), max(0, int(round(box[1])))
    x1, y1 = min(W, int(round(box[0] + box[2]))), min(H, int(round(box[1] + box[3])))
    w, h = x1 - x0, y1 - y0
    if w < MIN_SIDE or h < MIN_SIDE:
        return None
    m = max(2, round(0.5 * max(w, h)))
    X0, Y0, X1, Y1 = max(0, x0 - m), max(0, y0 - m), min(W, x1 + m), min(H, y1 + m)
    outer = arr[Y0:Y1, X0:X1].astype(float)
    inside = np.zeros(outer.shape, bool)
    inside[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0] = True
    ring, patch = outer[~inside], arr[y0:y1, x0:x1].astype(float)
    if ring.size == 0:
        return None
    thr = (np.median(ring) + np.percentile(patch, 95)) / 2
    lab, n = ndimage.label(patch > thr, structure=np.ones((3, 3)))
    if n == 0:
        return 0.0, 0.0
    sizes = ndimage.sum(np.ones_like(lab), lab, range(1, n + 1))
    rows, cols = np.nonzero(lab == int(np.argmax(sizes)) + 1)
    return (cols.max() - cols.min() + 1) / w, (rows.max() - rows.min() + 1) / h


def check2() -> dict:
    from PIL import Image
    res = {}
    for name, loader in (("hituav", _boxes_hituav), ("wisard", _boxes_wisard), ("rgbtdroneperson", _boxes_rgbt)):
        boxes = loader()
        elig = [b for b in boxes if b[1][2] >= MIN_SIDE - 0.5 and b[1][3] >= MIN_SIDE - 0.5]
        rng = np.random.default_rng(0)
        pick = sorted(rng.choice(len(elig), min(N_BOXES, len(elig)), replace=False))
        fills, cache = [], {}
        for i in pick:
            path, box = elig[i]
            if path not in cache:
                cache.clear()
                with Image.open(path) as im:
                    cache[path] = np.asarray(im.convert("L"))
            f = warm_fill(cache[path], box)
            if f is not None:
                fills.append(f)
        f = np.array(fills)
        res[name] = {"boxes_available": len(boxes), "boxes_measured": len(f),
                     "median_width_fill_pct": round(float(np.median(f[:, 0])) * 100, 1),
                     "median_height_fill_pct": round(float(np.median(f[:, 1])) * 100, 1)}
    h, w, r = res["hituav"], res["wisard"], res["rgbtdroneperson"]
    dw = max(abs(w["median_width_fill_pct"] - h["median_width_fill_pct"]), abs(w["median_height_fill_pct"] - h["median_height_fill_pct"]))
    dr = max(abs(r["median_width_fill_pct"] - h["median_width_fill_pct"]), abs(r["median_height_fill_pct"] - h["median_height_fill_pct"]))
    swap = dw > 20 and dr <= 20
    return {"check": 2, "datasets": res, "wisard_max_diff_pts": round(dw, 1), "rgbt_max_diff_pts": round(dr, 1),
            "swap_roles": swap, "pass": True,
            "rule": "swap WiSARD and RGBTDronePerson if WiSARD differs from HIT-UAV by > 20 points in median width "
                    "or height fill and RGBTDronePerson by <= 20 in both"}


def _merge(whole, tiles):
    def size(x):
        return math.sqrt(max(0.0, x["bbox"][2]) * max(0.0, x["bbox"][3]))
    return [x for x in whole if size(x) >= 16] + [x for x in tiles if size(x) < 16]


def check4(root: Path) -> dict:
    out = {}
    for test in ("standin_monet", "test_airesq", "test_wisard"):
        wi, wa, wd, pid = _load(root / f"results/hituav_only/{test}.dets.json.gz")
        ti, ta, td, pid2 = _load(root / f"results/hituav_only/{test}-tile320.dets.json.gz")
        if {im["id"] for im in wi} != {im["id"] for im in ti}:
            raise SystemExit(f"{test}: whole and tile320 cover different images")
        tile, merged = _ap50(ti, ta, td, pid2), _ap50(ti, ta, _merge(wd, td), pid2)
        out[test] = {"ap50_tile320": round(tile, 4), "ap50_merged": round(merged, 4), "gain": round(merged - tile, 4)}
    adopt = out["standin_monet"]["gain"] >= 0.02
    return {"check": 4, "model": "hituav_only", "sets": out, "adopt_merging": adopt, "pass": adopt,
            "rule": "adopt (whole-image boxes >= 16 px + tile320 boxes < 16 px, size = sqrt(w*h)) only if it beats "
                    "tile320 by >= 0.02 person AP50 on MONET; AIResQ and WiSARD reported only"}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("check", type=int, choices=(1, 2, 4))
    ap.add_argument("--dets-root", type=Path, default=ICLOUD, help="checkout whose results/ holds the .dets files")
    a = ap.parse_args(argv)
    res = {1: lambda: check1(a.dets_root), 2: check2, 4: lambda: check4(a.dets_root)}[a.check]()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"check{a.check}.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k not in ("groups",)}, indent=1))


if __name__ == "__main__":
    sys.exit(main())
