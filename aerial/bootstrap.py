"""95% intervals for a test score, by resampling groups of related frames rather than single images.

    python -m aerial.bootstrap results/thermal_v1/test_hituav_official.dets.json.gz
    python -m aerial.bootstrap results/hituav_fold*/fold*_test.dets.json.gz --pool --out results/folds/pooled.bootstrap.json

Frames shot close together look alike, so resampling single images would make the interval too narrow.
Images are grouped into clusters first and whole clusters are drawn with replacement:

  HIT-UAV   capture date + day/night + altitude + camera angle (from the file name and the dataset's
            own date_captured field). Not a flight: several groups can come from one recording,
            so the interval is probably still too narrow
  BIRDSAI   one video
  AIResQ    date + hour of the DJI file name; the frames whose name has no time stamp are grouped by
            camera + capture hour from their own metadata (group_of, shared with sar_ops and sar_extra)
  other     one image

Each of --n resamples (default 1,000) is scored with the same COCO person mAP50 / mAP50-95 as
aerial/evaluate.py; the interval is the 2.5th to 97.5th percentile. Reads the detections that
evaluate.py saves, so it needs no GPU. Writes <file>.bootstrap.json next to the input.
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import gzip
import io
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("AA_DATA", Path.home() / "datasets/aerial-awareness"))


def hit_dates():
    base = ROOT / "raw/hit-uav/repo/normal_json/annotations"
    out = {}
    for s in ("train", "val", "test"):
        p = base / f"{s}.json"
        if p.exists():
            out.update({im["filename"]: im["date_captured"] for im in json.loads(p.read_text())["images"]})
    return out


def cluster_of(file_name: str, dates: dict) -> str:
    src, _, rest = file_name.partition("__")
    if src == "hituav":
        dn, alt, angle = rest.split("_")[:3]
        return f"hituav/{dates.get(rest, '?')}/{dn}/{alt}/{angle}"
    if src == "wisard":
        return f"wisard/{rest.split('__')[0]}"   # one folder = one flight
    if src == "airesq":
        stamp = rest.split("_")[1] if rest.count("_") >= 2 else "undated"
        return f"airesq/{stamp[:10]}"   # date + hour of the DJI file name: about one flight
    if src == "standin":  # MONET: two sequences, so blocks of 200 frames (about 20 s) stand for flights
        seq, _, img = rest.partition("__")
        n = int("".join(ch for ch in img if ch.isdigit()) or 0)
        return f"standin/{seq}/{n // 200}"
    if src == "birdsai":
        return f"birdsai/{rest.split('_')[0]}"
    return file_name


def undated_airesq(cluster: str) -> bool:
    """AIResQ frames whose file name has no time stamp (DJI_0783_T.JPG): cluster_of gives them a
    name like airesq/0783, one group per frame. The last part of a dated name is 10 characters."""
    return cluster.startswith("airesq/") and len(cluster.split("/")[-1]) < 10


@functools.lru_cache(maxsize=None)
def airesq_camera_hour(rest: str) -> tuple:
    """(camera, capture hour) of an AIResQ image from its own metadata: EXIF DateTime cut to the hour
    ("2023:05:12 14"), or the DJI XMP time when EXIF has none."""
    from PIL import Image

    from aerial.sar_ops import camera_of, dji_meta  # sar_ops imports this module

    path = ROOT / "raw/airesq/Benchmark/images" / rest
    m = dji_meta(path)
    t = Image.open(path).getexif().get(306)
    return camera_of(m["model"]), (t[:13] if t else m["time"])


def group_of(file_name: str, dates: dict) -> str:
    """The resampling group of a frame: cluster_of, except that undated AIResQ frames are grouped
    by camera + capture hour (about one flight) instead of one group per frame. Shared by
    bootstrap, sar_ops and sar_extra so the three use the same groups."""
    cluster = cluster_of(file_name, dates)
    if undated_airesq(cluster):
        cam, hour = airesq_camera_hour(file_name.partition("__")[2])
        cluster = f"airesq/{cam}/{hour}"
    return cluster


def load(paths):
    """Merge one or more saved evaluations into a single ground truth + detections set."""
    images, anns, dets, classes = [], [], [], None
    for k, p in enumerate(paths):
        with gzip.open(p, "rt") as f:
            d = json.load(f)
        classes = classes or d["classes"]
        gt = json.loads(Path(d["gt"]).read_text())
        keep = set(d["image_ids"])
        off = k * 10_000_000
        images += [{**im, "id": im["id"] + off} for im in gt["images"] if im["id"] in keep]
        anns += [{**a, "id": a["id"] + off + 1, "image_id": a["image_id"] + off} for a in gt["annotations"] if a["image_id"] in keep]
        dets += [{**x, "image_id": x["image_id"] + off} for x in d["dets"]]
    return images, anns, dets, classes


def score(images, anns, dets, cat_ids):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    gt = COCO()
    gt.dataset = {"images": images, "annotations": anns, "categories": [{"id": c} for c in cat_ids]}
    with contextlib.redirect_stdout(io.StringIO()):
        gt.createIndex()
        if not dets:
            return 0.0, 0.0
        dt = gt.loadRes(dets)
        e = COCOeval(gt, dt, "bbox")
        e.params.catIds = cat_ids
        e.params.maxDets = [1, 100, 500]   # same as aerial/evaluate.py
        e.params.imgIds = [im["id"] for im in images]
        e.evaluate(); e.accumulate(); e.summarize()
    return float(e.stats[1]), float(e.stats[0])


_STATE = {}


def _init(images, anns, dets, cat_ids, clusters):
    by_img_a, by_img_d = {}, {}
    for a in anns:
        if a["category_id"] in cat_ids:
            by_img_a.setdefault(a["image_id"], []).append(a)
    for x in dets:
        if x["category_id"] in cat_ids:
            by_img_d.setdefault(x["image_id"], []).append(x)
    _STATE.update(images={im["id"]: im for im in images}, a=by_img_a, d=by_img_d, cat_ids=cat_ids, clusters=clusters)


def _one(seed):
    rng = np.random.default_rng(seed)
    S, keys = _STATE, list(_STATE["clusters"])
    imgs, anns, dets, nid, naid = [], [], [], 0, 0
    for c in rng.integers(0, len(keys), len(keys)):
        for iid in S["clusters"][keys[c]]:
            nid += 1
            imgs.append({**S["images"][iid], "id": nid})
            for a in S["a"].get(iid, []):
                naid += 1
                anns.append({**a, "id": naid, "image_id": nid})
            dets += [{**x, "image_id": nid} for x in S["d"].get(iid, [])]
    return score(imgs, anns, dets, S["cat_ids"])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dets", nargs="+", type=Path)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--classes", default="person")
    ap.add_argument("--pool", action="store_true", help="pool all inputs into one score (e.g. the 3 date folds)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, default=None, help="output file (default: next to the input)")
    a = ap.parse_args(argv)
    groups = [a.dets] if a.pool else [[p] for p in a.dets]
    dates = hit_dates()
    for paths in groups:
        images, anns, dets, classes = load(paths)
        cat_ids = [classes.index(c) for c in a.classes.split(",")]
        clusters = {}
        for im in images:
            clusters.setdefault(group_of(im["file_name"], dates), []).append(im["id"])
        point = score(images, [x for x in anns if x["category_id"] in cat_ids],
                      [x for x in dets if x["category_id"] in cat_ids], cat_ids)
        with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(images, anns, dets, cat_ids, clusters)) as ex:
            runs = np.array(list(ex.map(_one, range(a.n), chunksize=20)))
        lo, hi = np.percentile(runs, [2.5, 97.5], axis=0)
        res = {"inputs": [str(p) for p in paths], "classes": a.classes, "images": len(images), "clusters": len(clusters),
               "resamples": a.n, "mAP50": round(point[0], 4), "mAP50_ci95": [round(lo[0], 4), round(hi[0], 4)],
               "mAP50_95": round(point[1], 4), "mAP50_95_ci95": [round(lo[1], 4), round(hi[1], 4)]}
        default = (paths[0].parent / "pooled.bootstrap.json" if a.pool
                   else paths[0].with_name(paths[0].name.replace(".dets.json.gz", ".bootstrap.json")))
        out = a.out or default
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=2) + "\n")
        print(json.dumps(res))


if __name__ == "__main__":
    main()
