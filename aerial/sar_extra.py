"""Two analyses of the frozen deployed detector, from saved detections only (no inference, no tuning).

    python -m aerial.sar_extra misses   -> results/sar_misses.json
    python -m aerial.sar_extra curves   -> results/sar_operating_curves.json

Sets: HIT-UAV date folds A/B/C (each fold's model on its held-out days, as in sar_ops.py), AIResQ and
WiSARD (hituav_only), tiles 320. Matching as aerial/sar_ops.py: greedy by score, IoU >= 0.5.
Intervals: 95% percentile bootstrap over flights or sequences (aerial.bootstrap clusters), 2,000 draws.

misses: recall at the frozen threshold 0.5732 (0.1 false boxes/frame on MONET) by person size in pixels
  (sqrt of label box area), altitude and camera angle where known (HIT-UAV file name; AIResQ DJI metadata),
  time of day where known (HIT-UAV day/night flag; AIResQ EXIF hour), and site (WiSARD folder). No set
  records temperature, so there is no temperature breakdown. Every bin says how many people, frames and
  flights it holds; bins with under 30 people are marked thin.
curves: recall, false alarms per frame and per km2 (where the footprint is known) at every threshold from
  0.05 to 0.95 in steps of 0.01, with bands, as data for a figure. The frozen 0.5732 stays the headline;
  nothing here picks a threshold.
"""

from __future__ import annotations

import gzip
import json
import math
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

from aerial.bootstrap import ROOT, cluster_of, hit_dates
from aerial.sar_ops import CAMERAS, HIT_UAV_HFOV, camera_of, dji_meta, footprint_km2, iou

REPO = Path(__file__).resolve().parents[1]
THR, IOU_MIN, NB = 0.5732, 0.5, 2000
SETS = {f"hituav fold {f}": f"hituav_fold{f}/fold{f}_test-tile320" for f in "ABC"} | {
    "airesq": "hituav_only/test_airesq-tile320", "wisard": "hituav_only/test_wisard-tile320"}


def load(stem, dates):
    with gzip.open(REPO / "results" / f"{stem}.dets.json.gz", "rt") as f:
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
    frames = []
    for iid, im in imgs.items():
        name = im["file_name"]
        src, _, rest = name.partition("__")
        meta = {"alt": None, "angle": None, "time_of_day": None, "site": None, "area": None}
        cl = cluster_of(name, dates)
        if src == "hituav":
            dn, alt, angle = rest.split("_")[:3]
            meta.update(alt=float(alt), angle=float(angle), time_of_day=f"HIT-UAV day/night flag {dn} (which value is night is not stated in the dataset README)",
                        area=footprint_km2(float(alt), float(angle), HIT_UAV_HFOV, im["width"], im["height"]))
        elif src == "airesq":
            path = ROOT / "raw/airesq/Benchmark/images" / rest
            m = dji_meta(path)
            cam = camera_of(m["model"])
            if not math.isnan(m["alt"]):
                meta["alt"] = m["alt"]
            if not math.isnan(m["pitch"]):
                meta["angle"] = -m["pitch"]
            if cam and meta["alt"] is not None and meta["angle"] is not None:
                meta["area"] = footprint_km2(meta["alt"], meta["angle"], CAMERAS[cam]["hfov_deg"], im["width"], im["height"])
            from PIL import Image
            t = Image.open(path).getexif().get(306)
            if t:
                h = datetime.strptime(t, "%Y:%m:%d %H:%M:%S").hour
                meta["time_of_day"] = "night (20-06 h)" if (h >= 20 or h < 6) else "day (06-20 h)"
            if cl.endswith("/undated") or len(cl.split("/")[-1]) < 10:  # no time stamp in the name (12 frames)
                cl = f"airesq/{cam}/{t[:13] if t else m['time']}"
        elif src == "wisard":
            meta["site"] = rest.split("__")[0].split("_")[1] if "_" in rest else rest
        frames.append({"cluster": cl, "labels": labels[iid], "boxes": boxes[iid], **meta})
    return frames


def match(fr, thr):
    """-> (false alarms, matched label indices)."""
    used, fa = set(), 0
    for _, b in sorted((t for t in fr["boxes"] if t[0] >= thr), key=lambda t: -t[0]):
        best, bj = 0.0, None
        for j, g in enumerate(fr["labels"]):
            if j not in used and (o := iou(b, g)) > best:
                best, bj = o, j
        if best >= IOU_MIN:
            used.add(bj)
        else:
            fa += 1
    return fa, used


def ci_recall(people):
    """people: list of (cluster, detected). -> rate, 95% CI by cluster bootstrap."""
    by = defaultdict(list)
    for c, d in people:
        by[c].append(d)
    keys = list(by)
    k = np.array([sum(by[c]) for c in keys], float)
    n = np.array([len(by[c]) for c in keys], float)
    rng = np.random.default_rng(0)
    pick = rng.integers(0, len(keys), (NB, len(keys)))
    bs = k[pick].sum(1) / n[pick].sum(1)
    return round(float(k.sum() / n.sum()), 4), [round(float(np.quantile(bs, q)), 4) for q in (0.025, 0.975)]


def bins_of(x, edges, unit=""):
    for lo, hi in zip(edges[:-1], edges[1:]):
        if lo <= x < hi:
            return f"{lo:g}-{hi:g}{unit}" if hi < 1e9 else f"{lo:g}+{unit}"
    return None


def misses():
    dates = hit_dates()
    out = {}
    for label, stem in SETS.items():
        frames = load(stem, dates)
        groups = defaultdict(lambda: defaultdict(list))
        for f in frames:
            _, used = match(f, THR)
            for j, g in enumerate(f["labels"]):
                side = math.sqrt(max(g[2] - g[0], 0) * max(g[3] - g[1], 0))
                det = j in used
                row = (f["cluster"], det)
                groups["person size (px, sqrt of box area)"][bins_of(side, [0, 8, 12, 16, 24, 32, 64, 1e9])].append(row)
                if f["alt"] is not None:
                    groups["altitude (m)"][bins_of(f["alt"], [0, 40, 60, 80, 100, 130, 1e9])].append(row)
                if f["angle"] is not None:
                    groups["camera angle below horizon (deg)"][bins_of(f["angle"], [0, 30, 45, 60, 75, 91])].append(row)
                if f["time_of_day"]:
                    groups["time of day"][f["time_of_day"]].append(row)
                if f["site"]:
                    groups["site"][f["site"]].append(row)
                groups["all"]["all"].append(row)
        res = {}
        for g, bins in groups.items():
            res[g] = {}
            for b, people in sorted(bins.items(), key=lambda kv: str(kv[0])):
                r, ci = ci_recall(people)
                res[g][str(b)] = {"people": len(people), "flights": len({c for c, _ in people}), "recall": r, "ci95": ci,
                                  **({"thin": True} if len(people) < 30 else {})}
        res["not available"] = [k for k in ("altitude (m)", "camera angle below horizon (deg)", "time of day", "site") if k not in groups] + ["temperature (no set records it)"]
        out[label] = res
        print(label, res["all"]["all"], flush=True)
    return out


def curves():
    dates = hit_dates()
    ths = np.round(np.arange(0.05, 0.951, 0.01), 2)
    out = {"thresholds": ths.tolist(), "frozen_threshold": THR, "sets": {}}
    pooled = []
    for label, stem in list(SETS.items()) + [("hituav folds pooled", None)]:
        frames = pooled if stem is None else load(stem, dates)
        if stem and stem.startswith("hituav_fold"):
            pooled += frames
        use_area = sum(f["area"] is not None for f in frames) > 0.5 * len(frames)
        if use_area:
            frames = [f for f in frames if f["area"] is not None]
        per = np.zeros((len(ths) + 1, len(frames), 3))   # fa, finds, labels; last row = frozen threshold
        for i, f in enumerate(frames):
            for t_i, t in enumerate(list(ths) + [THR]):
                fa, used = match(f, t)
                per[t_i, i] = (fa, len(used), len(f["labels"]))
        area = np.array([f["area"] or 0.0 for f in frames])
        cl = defaultdict(list)
        for i, f in enumerate(frames):
            cl[f["cluster"]].append(i)
        keys = list(cl)
        S = np.stack([per[:, cl[k]].sum(1) for k in keys], 1)          # (T, clusters, 3)
        A = np.array([area[cl[k]].sum() for k in keys])
        Fn = np.array([len(cl[k]) for k in keys], float)
        pick = np.random.default_rng(0).integers(0, len(keys), (NB, len(keys)))
        tot = S.sum(1)
        bs = S[:, pick].sum(2)                                           # (T, NB, 3)
        q = lambda x: np.quantile(x, [0.025, 0.975], axis=1).round(4).T.tolist()  # noqa: E731
        rec = {"recall": (tot[:, 1] / tot[:, 2]).round(4).tolist(), "recall_ci95": q(bs[:, :, 1] / bs[:, :, 2]),
               "fa_per_frame": (tot[:, 0] / len(frames)).round(4).tolist(), "fa_per_frame_ci95": q(bs[:, :, 0] / Fn[pick].sum(1))}
        if use_area:
            rec["fa_per_km2"] = (tot[:, 0] / A.sum()).round(3).tolist()
            rec["fa_per_km2_ci95"] = q(bs[:, :, 0] / A[pick].sum(1))
        frozen = {k: v[-1] for k, v in rec.items()}
        out["sets"][label] = {"frames": len(frames), "flights": len(keys), "people": int(tot[0, 2]),
                              "at_frozen_threshold": frozen, **{k: v[:-1] for k, v in rec.items()}}
        print(label, frozen, flush=True)
    return out


if __name__ == "__main__":
    job = sys.argv[1]
    p = REPO / "results" / {"misses": "sar_misses.json", "curves": "sar_operating_curves.json"}[job]
    if p.exists() and "--force" not in sys.argv:
        print("exists, skipped:", p); sys.exit(0)
    res = {"doc": __doc__.replace("\n", " ")} | (misses() if job == "misses" else curves())
    p.write_text(json.dumps(res, indent=1) + "\n")
    print("wrote", p)
