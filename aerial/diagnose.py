"""Why does the detector drop on real search footage? A diagnosis that reads saved results only.

    python -m aerial.diagnose results/thermal_v1/test_airesq.dets.json.gz results/thermal_v1/test_wisard.dets.json.gz

Looking at a test set to understand errors is evaluation; tuning anything until the test number goes up
is not. Nothing here changes a model or a setting. It reports, per test set:

  * person height in pixels (quartiles) and recall by size bin (<8, 8-16, 16-32, >32 px) at ONE fixed
    confidence threshold chosen before looking: the 0.1-false-boxes-per-frame threshold of the same model
    on the HIT-UAV official split (from its saved evaluation)
  * AP at IoU 0.25 next to AP at IoU 0.5: a big jump means people are found but boxes sit a pixel or two
    off, which on a 10 px person fails IoU 0.5
  * recall per flight, so one bad mission is visible instead of hidden in the average
  * image statistics (mean, spread, share of saturated pixels) and person-vs-surroundings contrast in a
    ring around each box; negative contrast means black-hot or a person colder than the ground
Writes <input>.diagnosis.json. Training sets can be passed with --gt for the brightness comparison.
"""

from __future__ import annotations

import argparse
import contextlib
import gzip
import io
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from aerial.bootstrap import cluster_of, hit_dates
from aerial.sar_metrics import iou

BINS = ((0, 8, "under 8 px"), (8, 16, "8-16 px"), (16, 32, "16-32 px"), (32, 1e9, "over 32 px"))


def ap_at(gt_path, dets, cat, ids, thr):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO()
        d = json.loads(Path(gt_path).read_text())
        d["annotations"] = [{**a, "id": a["id"] + 1} for a in d["annotations"]]
        gt.dataset = d
        gt.createIndex()
        dt = gt.loadRes([x for x in dets if x["category_id"] == cat])
        e = COCOeval(gt, dt, "bbox")
        e.params.catIds, e.params.imgIds, e.params.maxDets = [cat], ids, [1, 100, 500]
        e.params.iouThrs = np.array([thr])
        e.evaluate(); e.accumulate()
        p = e.eval["precision"][0, :, 0, 0, -1]
    p = p[p > -1]
    return round(float(p.mean()), 4) if len(p) else 0.0


def image_stats(gt_path, image_ids, max_images=300, seed=0):
    d = json.loads(Path(gt_path).read_text())
    base = Path(gt_path).parent
    rng = np.random.default_rng(seed)
    ims = [im for im in d["images"] if im["id"] in image_ids]
    ims = [ims[i] for i in rng.choice(len(ims), min(max_images, len(ims)), replace=False)]
    boxes = defaultdict(list)
    for a in d["annotations"]:
        if a["category_id"] == 0:
            boxes[a["image_id"]].append(a["bbox"])
    means, stds, sat, contrast = [], [], [], []
    for im in ims:
        with Image.open(base / im["file_name"]) as f:
            g = np.asarray(f.convert("L"), np.float32)
        means.append(g.mean()); stds.append(g.std()); sat.append(float(((g <= 2) | (g >= 253)).mean()))
        H, W = g.shape
        for x, y, w, h in boxes[im["id"]]:
            x0, y0, x1, y1 = int(x), int(y), int(np.ceil(x + w)), int(np.ceil(y + h))
            if x1 - x0 < 2 or y1 - y0 < 2:
                continue
            inner = g[max(0, y0):min(H, y1), max(0, x0):min(W, x1)]
            m = max(3, int(max(w, h)))
            ring = g[max(0, y0 - m):min(H, y1 + m), max(0, x0 - m):min(W, x1 + m)].copy()
            ring[max(0, y0) - max(0, y0 - m):max(0, y0) - max(0, y0 - m) + inner.shape[0],
                 max(0, x0) - max(0, x0 - m):max(0, x0) - max(0, x0 - m) + inner.shape[1]] = np.nan
            if inner.size and np.isfinite(ring).any():
                contrast.append(float(np.percentile(inner, 90) - np.nanmedian(ring)))
    c = np.array(contrast) if contrast else np.array([np.nan])
    return {"images_sampled": len(ims), "mean": round(float(np.mean(means)), 1), "std": round(float(np.mean(stds)), 1),
            "saturated_share": round(float(np.mean(sat)), 4), "person_contrast_median": round(float(np.nanmedian(c)), 1),
            "person_contrast_q25_q75": [round(float(np.nanpercentile(c, 25)), 1), round(float(np.nanpercentile(c, 75)), 1)],
            "share_people_darker_than_surroundings": round(float(np.mean(c < 0)), 3) if contrast else None}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dets", nargs="*", type=Path)
    ap.add_argument("--gt", nargs="*", type=Path, default=[], help="extra COCO files for the brightness comparison only")
    a = ap.parse_args(argv)
    dates = hit_dates()
    for path in a.dets:
        with gzip.open(path, "rt") as f:
            d = json.load(f)
        pid = d["classes"].index("person")
        ref = path.parent / "test_hituav_official.json"
        ops = json.loads(ref.read_text())["person_field_metrics"]["operating_points"] if ref.exists() else []
        thr = next((o["threshold"] for o in ops if o["false_alarms_per_image"] == 0.1), 0.5)
        gt = json.loads(Path(d["gt"]).read_text())
        ids = set(d["image_ids"])
        imgs = {im["id"]: im for im in gt["images"] if im["id"] in ids}
        gts, dets = defaultdict(list), defaultdict(list)
        for an in gt["annotations"]:
            if an["image_id"] in ids and an["category_id"] == pid:
                x, y, w, h = an["bbox"]
                gts[an["image_id"]].append([x, y, x + w, y + h])
        for x in d["dets"]:
            if x["category_id"] == pid and x["score"] >= thr:
                bx, by, bw, bh = x["bbox"]
                dets[x["image_id"]].append((x["score"], [bx, by, bx + bw, by + bh]))
        heights, size_hits, flight_hits = [], defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])
        fp = 0
        for iid in ids:
            used = set()
            for s, b in sorted(dets[iid], key=lambda t: -t[0]):
                best, bj = 0.0, None
                for j, g in enumerate(gts[iid]):
                    if j not in used and (o := iou(b, g)) > best:
                        best, bj = o, j
                if best >= 0.5:
                    used.add(bj)
                else:
                    fp += 1
            fl = cluster_of(imgs[iid]["file_name"], dates)
            for j, g in enumerate(gts[iid]):
                h = g[3] - g[1]
                heights.append(h)
                lab = next(n for lo, hi, n in BINS if lo <= h < hi)
                size_hits[lab][0] += j in used; size_hits[lab][1] += 1
                flight_hits[fl][0] += j in used; flight_hits[fl][1] += 1
        hq = np.percentile(heights, [25, 50, 75]).round(1).tolist() if heights else None
        res = {"input": str(path), "threshold_from": str(ref), "threshold": round(thr, 4),
               "people": len(heights), "person_height_px_q25_median_q75": hq,
               "recall_by_size": {n: {"found": size_hits[n][0], "people": size_hits[n][1],
                                      "share_of_people": round(size_hits[n][1] / max(1, len(heights)), 3),
                                      "recall": round(size_hits[n][0] / size_hits[n][1], 3) if size_hits[n][1] else None}
                                  for _, _, n in BINS},
               "recall_all": round(sum(v[0] for v in size_hits.values()) / max(1, len(heights)), 3),
               "false_boxes_per_frame": round(fp / max(1, len(ids)), 3),
               "ap_iou50": ap_at(d["gt"], d["dets"], pid, sorted(ids), 0.5),
               "ap_iou25": ap_at(d["gt"], d["dets"], pid, sorted(ids), 0.25),
               "recall_by_flight": {k: {"people": v[1], "recall": round(v[0] / v[1], 3)} for k, v in
                                    sorted(flight_hits.items(), key=lambda kv: kv[1][0] / max(1, kv[1][1]))},
               "image_stats": image_stats(d["gt"], ids)}
        out = path.with_name(path.name.replace(".dets.json.gz", ".diagnosis.json"))
        out.write_text(json.dumps(res, indent=2) + "\n")
        print(path.name, json.dumps({k: res[k] for k in ("threshold", "people", "person_height_px_q25_median_q75", "recall_all",
                                                         "false_boxes_per_frame", "ap_iou50", "ap_iou25")}))
        print("  by size:", {n: (v["share_of_people"], v["recall"]) for n, v in res["recall_by_size"].items()})
        print("  image:", res["image_stats"])
    for g in a.gt:
        d = json.loads(g.read_text())
        print(g.parent.name, image_stats(g, {im["id"] for im in d["images"]}))


if __name__ == "__main__":
    main()
