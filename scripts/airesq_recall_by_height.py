"""AIResQ recall by person height at sensor scale (after-the-fact description; changes no headline, model or setting).

    PYTHONPATH=. python scripts/airesq_recall_by_height.py   -> results/airesq_recall_by_height.json

Detector, data and matching exactly as aerial/sar_extra.py `misses` for AIResQ: the frozen hituav_only model,
320 px tiles, saved detections results/hituav_only/test_airesq-tile320.dets.json.gz (no inference), frozen
threshold 0.5732 (0.1 false boxes/frame on MONET), greedy matching by score at IoU >= 0.5.
Height = label box height. "Sensor" heights halve the boxes of the frames stored at 1280x1024 (1,067), on the
assumption that those files are 2x enlargements of the 640x512 sensor (results/image_sizes_upscale_check.json);
640x512 frames are left as they are. Matching itself is unchanged (it runs in file pixels).
Bins (px): 0-6, 6-8, 8-10, 10-12, 12-16, 16-24, 24+, by sensor height and, for comparison, by file height,
and by sensor height within each image size. Intervals: 95% percentile bootstrap, 2,000 draws, seed 0, over
the 10 AIResQ resampling groups of aerial.bootstrap.group_of (regrouped, 10945d9); these are groups of related
frames, not flights. Bins with under 30 people are marked thin. Nothing here picks a threshold or a model.
"""

from __future__ import annotations

import gzip
import json
import os
from collections import defaultdict
from pathlib import Path

from aerial.bootstrap import group_of, hit_dates
from aerial.sar_extra import THR, ci_recall, match

REPO = Path(__file__).resolve().parents[1]
STEM = "hituav_only/test_airesq-tile320"
OUT = Path(os.environ.get("OUT_JSON", REPO / "results/airesq_recall_by_height.json"))
EDGES = [0, 6, 8, 10, 12, 16, 24, 1e9]


def bin_of(x):
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        if lo <= x < hi:
            return f"{lo:g}-{hi:g}" if hi < 1e9 else f"{lo:g}+"


def main():
    with gzip.open(REPO / "results" / f"{STEM}.dets.json.gz", "rt") as f:
        d = json.load(f)
    pid = d["classes"].index("person")
    gt = json.loads(Path(d["gt"]).read_text())
    keep = set(d["image_ids"])
    imgs = {im["id"]: im for im in gt["images"] if im["id"] in keep}
    labels, boxes = defaultdict(list), defaultdict(list)
    for an in gt["annotations"]:
        if an["image_id"] in imgs and an["category_id"] == pid:
            x, y, w, h = an["bbox"]
            labels[an["image_id"]].append([x, y, x + w, y + h])
    for x in d["dets"]:
        if x["image_id"] in imgs and x["category_id"] == pid:
            bx, by, bw, bh = x["bbox"]
            boxes[x["image_id"]].append((x["score"], [bx, by, bx + bw, by + bh]))
    dates = hit_dates()
    all_groups = {group_of(im["file_name"], dates) for im in imgs.values()}
    tables = defaultdict(lambda: defaultdict(list))
    n_big_frames = 0
    for iid, im in imgs.items():
        big = (im["width"], im["height"]) == (1280, 1024)
        n_big_frames += big
        size = f"{im['width']}x{im['height']}"
        cl = group_of(im["file_name"], dates)
        _, used = match({"labels": labels[iid], "boxes": boxes[iid]}, THR)
        for j, g in enumerate(labels[iid]):
            h = g[3] - g[1]
            hs = h / 2 if big else h
            row = (cl, j in used)
            tables["sensor height (px)"][bin_of(hs)].append(row)
            tables["file height (px)"][bin_of(h)].append(row)
            tables[f"sensor height (px), {size} frames"][bin_of(hs)].append(row)
            tables["all"]["all"].append(row)
    res = {"doc": __doc__.replace("\n", " "), "frames": len(imgs), "frames_1280x1024_halved": n_big_frames,
           "resampling_groups": len(all_groups),
           "resampling_groups_with_people": len({c for c, _ in tables["all"]["all"]}), "tables": {}}
    order = {b: i for i, b in enumerate(bin_of(x) for x in [0, 6, 8, 10, 12, 16, 24])}
    for t, bins in tables.items():
        res["tables"][t] = {}
        for b, people in sorted(bins.items(), key=lambda kv: order.get(kv[0], -1)):
            r, ci = ci_recall(people)
            res["tables"][t][b] = {"people": len(people), "groups": len({c for c, _ in people}), "recall": r,
                                   "ci95": ci, **({"thin": True} if len(people) < 30 else {})}
    # The overall rate must equal sar_extra's AIResQ recall in results/sar_misses.json.
    ref = json.loads((REPO / "results/sar_misses.json").read_text())["airesq"]["all"]["all"]
    mine = res["tables"]["all"]["all"]
    res["check_vs_sar_misses"] = {"recall": ref["recall"], "people": ref["people"],
                                  "ok": ref["recall"] == mine["recall"] and ref["people"] == mine["people"]}
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res["tables"]["sensor height (px)"]), res["check_vs_sar_misses"], flush=True)
    if not res["check_vs_sar_misses"]["ok"]:
        raise SystemExit("overall recall does not match results/sar_misses.json")


if __name__ == "__main__":
    main()
