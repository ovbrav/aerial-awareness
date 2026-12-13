"""Search-and-rescue numbers from a saved evaluation: false alarms per km² and detection per look.

    python -m aerial.sar_metrics results/thermal_v1/fold_A_test.dets.json.gz [more files] [--threshold 0.5]

A search manager plans with POD (probability of detection) and asks how many false places a team
must check per segment, not mAP. For each HIT-UAV frame the ground area it covers is computed from
the altitude and camera angle in its file name (day/night_altitude_angle_..., 90 = straight down)
and the camera's field of view (DJI Zenmuse XT2, 640x512, 25 mm lens: 25 x 20 degrees, from the
HIT-UAV paper and DJI's spec). Ground beyond 1 km slant range is not counted.

Reported at one confidence threshold (default: the threshold evaluate.py found for 0.1 false person
boxes per image, else 0.5):
  * false person alarms per km² of imaged ground. Frames are counted as separate looks; HIT-UAV
    frames are sparse samples from video, so their footprints overlap little. No published standard
    defines this metric, so the definition is ours.
  * detection per look (POD for one frame) overall, by altitude and by person height in pixels
    (pixels on target), with Wilson 95% intervals
This needs no GPU: it reads the detections that evaluate.py saves.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from aerial.search.geo import pixel_to_ground

HFOV, MAX_RANGE_M, IOU = 25.0, 1000.0, 0.5


def footprint_km2(alt_m: float, angle_deg: float, w=640, h=512) -> float:
    """Area of the ground seen by the frame, clipped to MAX_RANGE_M slant range."""
    pts = []
    edge = [(u, 0) for u in np.linspace(0, w, 9)] + [(w, v) for v in np.linspace(0, h, 9)] + \
           [(u, h) for u in np.linspace(w, 0, 9)] + [(0, v) for v in np.linspace(h, 0, 9)]
    for u, v in edge:
        g = pixel_to_ground(u, v, w, h, HFOV, -angle_deg, 0.0, alt_m)
        if g is None:
            continue
        e, n = g
        d = math.hypot(e, n)
        max_ground = math.sqrt(max(0.0, MAX_RANGE_M ** 2 - alt_m ** 2))
        if d > max_ground:
            e, n = e * max_ground / d, n * max_ground / d
        pts.append((e, n))
    if len(pts) < 3:
        return 0.0
    x, y = np.array(pts).T
    return float(abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))) / 2) / 1e6


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / max(1e-9, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def wilson(k, n, z=1.96):
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    r = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - r, 3), round(c + r, 3)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dets", nargs="+", type=Path)
    ap.add_argument("--threshold", type=float, default=None)
    a = ap.parse_args(argv)
    for path in a.dets:
        with gzip.open(path, "rt") as f:
            d = json.load(f)
        pid = d["classes"].index("person")
        thr = a.threshold
        if thr is None:
            ev = path.with_name(path.name.replace(".dets.json.gz", ".json"))
            ops = json.loads(ev.read_text())["person_field_metrics"].get("operating_points", []) if ev.exists() else []
            thr = next((o["threshold"] for o in ops if o["false_alarms_per_image"] == 0.1), 0.5)
        gt = json.loads(Path(d["gt"]).read_text())
        keep = set(d["image_ids"])
        imgs = {im["id"]: im for im in gt["images"] if im["id"] in keep and im["file_name"].startswith("hituav__")}
        gts, dets = defaultdict(list), defaultdict(list)
        for an in gt["annotations"]:
            if an["image_id"] in imgs and an["category_id"] == pid:
                x, y, w, h = an["bbox"]
                gts[an["image_id"]].append([x, y, x + w, y + h])
        for x in d["dets"]:
            if x["image_id"] in imgs and x["category_id"] == pid and x["score"] >= thr:
                bx, by, bw, bh = x["bbox"]
                dets[x["image_id"]].append((x["score"], [bx, by, bx + bw, by + bh]))
        area, fp, tp_by = 0.0, 0, defaultdict(lambda: [0, 0])
        for iid, im in imgs.items():
            dn, alt, angle = im["file_name"].split("__")[1].split("_")[:3]
            area += footprint_km2(float(alt), float(angle))
            used = set()
            for s, b in sorted(dets[iid], key=lambda t: -t[0]):
                best, bj = 0.0, None
                for j, g in enumerate(gts[iid]):
                    if j not in used and (o := iou(b, g)) > best:
                        best, bj = o, j
                if best >= IOU:
                    used.add(bj)
                else:
                    fp += 1
            for j, g in enumerate(gts[iid]):
                hpx = g[3] - g[1]
                size = "under 10 px" if hpx < 10 else "10-20 px" if hpx < 20 else "20+ px"
                for key in ("all", f"altitude {alt} m", f"person {size}", "night" if dn == "1" else "day"):
                    tp_by[key][0] += j in used
                    tp_by[key][1] += 1
        res = {"input": str(path), "threshold": round(thr, 4), "frames": len(imgs), "imaged_km2": round(area, 3),
               "false_alarms": fp, "false_alarms_per_km2": round(fp / area, 1) if area else None,
               "false_alarms_per_frame": round(fp / max(1, len(imgs)), 3),
               "detection_per_look": {k: {"found": v[0], "people": v[1], "rate": round(v[0] / v[1], 3), "ci95": wilson(*v)}
                                      for k, v in sorted(tp_by.items())},
               "notes": "Frames counted as separate looks; ground beyond 1 km slant range not counted; IoU 0.5 match."}
        out = path.with_name(path.name.replace(".dets.json.gz", ".sar.json"))
        out.write_text(json.dumps(res, indent=2) + "\n")
        print(json.dumps({k: res[k] for k in ("threshold", "frames", "imaged_km2", "false_alarms_per_km2")}),
              json.dumps(res["detection_per_look"]["all"]))


if __name__ == "__main__":
    main()
