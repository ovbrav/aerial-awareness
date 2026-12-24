"""AIResQ person box HEIGHTS from the label file only (no model). Heights in published-file pixels and at sensor
scale (halved on the frames stored at 1280x1024, which are 2x upscales of the 640x512 sensor; see
results/image_sizes_upscale_check.json). Count, median, quartiles and share under 16 px: overall, per image size,
per recording date (from the regrouped resampling groups, bootstrap.group_of) and per group. Also: are the
1280x1024 files exactly the 2024-06-12 frames?  -> results/airesq_person_heights.json
"""
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from aerial.bootstrap import group_of

D = Path.home() / "datasets/aerial-awareness/coco/zeroshot/test_airesq"
REPO = Path(__file__).resolve().parents[1]
coco = json.loads((D / "_annotations.coco.json").read_text())
person = {c["id"] for c in coco["categories"] if c["name"] == "person"}
ims = {im["id"]: im for im in coco["images"]}


def date_of(group: str) -> str:
    last = group.split("/")[-1]
    if re.fullmatch(r"\d{10}", last):
        return f"{last[:4]}-{last[4:6]}-{last[6:8]}"
    m = re.match(r"(\d{4})[:-](\d{2})[:-](\d{2})", last)
    return "-".join(m.groups()) if m else "unknown"


def stats(h):
    h = np.asarray(h, dtype=float)
    if not len(h):
        return {"n": 0}
    q1, med, q3 = np.percentile(h, [25, 50, 75])
    return {"n": int(len(h)), "median": round(float(med), 2), "q1": round(float(q1), 2), "q3": round(float(q3), 2),
            "share_under_16": round(float((h < 16).mean()), 4)}


rows = []
for a in coco["annotations"]:
    if a["category_id"] not in person:
        continue
    im = ims[a["image_id"]]
    g = group_of(im["file_name"], {})
    big = (im["width"], im["height"]) == (1280, 1024)
    rows.append({"h": a["bbox"][3], "hs": a["bbox"][3] / (2 if big else 1), "size": f"{im['width']}x{im['height']}",
                 "date": date_of(g), "group": g})


def table(key):
    by = defaultdict(list)
    for r in rows:
        by[r[key]].append(r)
    return {k: {"published": stats([r["h"] for r in v]), "sensor": stats([r["hs"] for r in v])} for k, v in sorted(by.items())}


big_files = {im["file_name"] for im in coco["images"] if (im["width"], im["height"]) == (1280, 1024)}
date_files = defaultdict(set)
for im in coco["images"]:
    date_files[date_of(group_of(im["file_name"], {}))].add(im["file_name"])
out = {"overall": {"published": stats([r["h"] for r in rows]), "sensor": stats([r["hs"] for r in rows])},
       "by_image_size": table("size"), "by_date": table("date"), "by_group": table("group"),
       "images_per_date": {k: len(v) for k, v in sorted(date_files.items())},
       "large_files_vs_2024_06_12": {"large_files": len(big_files), "frames_2024_06_12": len(date_files["2024-06-12"]),
                                    "same_set": big_files == date_files["2024-06-12"],
                                    "large_not_2024_06_12": sorted(big_files - date_files["2024-06-12"])[:20],
                                    "2024_06_12_not_large": sorted(date_files["2024-06-12"] - big_files)[:20]}}
(REPO / "results/airesq_person_heights.json").write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps({k: out[k] for k in ("overall", "by_image_size", "by_date", "images_per_date", "large_files_vs_2024_06_12")}, indent=1))
