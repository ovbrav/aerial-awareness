"""Score a trained core detector on one test split, the way a search-and-rescue user would read it.

    python -m aerial.evaluate --weights MODEL.pth --split test_hituav_official
    python -m aerial.evaluate --weights MODEL.pth --split test_thermal --tile 352     # 2x zoom tiles

Reports, into results/<name>/<split>[-tile<N>].json and .md:
  * COCO mAP50 and mAP50-95, overall, per class, and per source dataset
  * person-only mAP50 / mAP50-95 on the official HIT-UAV split, comparable with YOLOv8-s 0.9366 / 0.5169
    (arXiv 2611.11735, Table XIII, IoU baseline, 3 seeds); the HIT-UAV paper's own best is YOLOv4,
    person AP50 89.88 % and 4-class mAP50 84.75 % (arXiv 2204.03245, Table 4)
  * every detection is also saved (<split>.dets.json.gz) so bootstrap intervals and SAR metrics can be
    computed later without the GPU (aerial/bootstrap.py, aerial/sar_metrics.py)
  * person recall at fixed false-alarm rates (false person boxes per image), which is the
    operating point that matters in the field; mAP hides it
  * person recall by size (tiny < 16 px, small 16-32 px, medium+ > 32 px, by sqrt(area))

Tiling (--tile N): the image is cut into overlapping N x N tiles, each resized up to the model's
input size, plus the whole image; boxes are merged with class-wise NMS. On 640x512 thermal frames a
352 px tile is roughly a 2x zoom, which is what helps people that are 5-10 px tall.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(os.environ.get("AA_DATA", Path.home() / "datasets/aerial-awareness"))
FA_RATES = (0.5, 0.1, 0.05, 0.01)  # false person boxes per image


def load_model(weights: Path, size: str, resolution: int, num_classes: int, device: str | None):
    import rfdetr

    kw = dict(pretrain_weights=str(weights), resolution=resolution, num_classes=num_classes)
    if device:
        kw["device"] = device
    return getattr(rfdetr, f"RFDETR{size.capitalize()}")(**kw)


def tiles(w: int, h: int, t: int, overlap: float = 0.25):
    step = max(1, int(t * (1 - overlap)))
    xs = list(range(0, max(1, w - t) + 1, step)) or [0]
    ys = list(range(0, max(1, h - t) + 1, step)) or [0]
    if xs[-1] + t < w:
        xs.append(w - t)
    if ys[-1] + t < h:
        ys.append(h - t)
    return [(max(0, x), max(0, y), min(w, x + t), min(h, y + t)) for y in ys for x in xs]


def predict(model, img: Image.Image, floor: float, tile: int | None):
    """-> (N,4) xyxy, (N,) scores, (N,) classes, in original image pixels."""
    import torch
    from torchvision.ops import batched_nms

    crops, offsets = [img], [(0, 0)]
    if tile and (img.width > tile or img.height > tile):
        for x0, y0, x1, y1 in tiles(img.width, img.height, tile):
            crops.append(img.crop((x0, y0, x1, y1)))
            offsets.append((x0, y0))
    dets = model.predict(crops, threshold=floor)
    dets = dets if isinstance(dets, list) else [dets]
    B, S, C = [], [], []
    for d, (ox, oy) in zip(dets, offsets):
        if len(d) == 0:
            continue
        b = d.xyxy.copy()
        b[:, [0, 2]] += ox
        b[:, [1, 3]] += oy
        B.append(b), S.append(d.confidence), C.append(d.class_id)
    if not B:
        return np.zeros((0, 4)), np.zeros(0), np.zeros(0, int)
    B, S, C = np.concatenate(B), np.concatenate(S), np.concatenate(C)
    if len(crops) > 1:
        keep = batched_nms(torch.tensor(B, dtype=torch.float32), torch.tensor(S, dtype=torch.float32),
                           torch.tensor(C), 0.5).numpy()
        B, S, C = B[keep], S[keep], C[keep]
    return B, S, C


def iou(a, b):
    """a (N,4), b (M,4) xyxy -> (N,M)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x0 = np.maximum(a[:, None, 0], b[None, :, 0]); y0 = np.maximum(a[:, None, 1], b[None, :, 1])
    x1 = np.minimum(a[:, None, 2], b[None, :, 2]); y1 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    area = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def person_operating_points(gts, preds, person_id: int, n_images: int):
    """Greedy matching at IoU 0.5 over all images, sweep the threshold; recall at fixed FA/image."""
    rows, n_gt, sizes = [], 0, []
    for img_id, g in gts.items():
        gb = np.array([b for c, b in g if c == person_id]).reshape(-1, 4)
        n_gt += len(gb)
        sizes += [np.sqrt((b[2] - b[0]) * (b[3] - b[1])) for b in gb]
        B, S, C = preds.get(img_id, (np.zeros((0, 4)), np.zeros(0), np.zeros(0, int)))
        m = C == person_id
        pb, ps = B[m], S[m]
        order = np.argsort(-ps)
        pb, ps = pb[order], ps[order]
        used = np.zeros(len(gb), bool)
        ious = iou(pb, gb)
        for i in range(len(pb)):
            j = -1
            if len(gb):
                cand = np.where(~used & (ious[i] >= 0.5))[0]
                if len(cand):
                    j = cand[np.argmax(ious[i, cand])]
                    used[j] = True
            rows.append((ps[i], j >= 0, np.sqrt((gb[j, 2] - gb[j, 0]) * (gb[j, 3] - gb[j, 1])) if j >= 0 else 0))
    if not rows or n_gt == 0:
        return {}
    rows.sort(key=lambda r: -r[0])
    s = np.array([r[0] for r in rows]); tp = np.array([r[1] for r in rows]); sz = np.array([r[2] for r in rows])
    ctp, cfp = np.cumsum(tp), np.cumsum(~tp)
    sizes = np.array(sizes)
    bins = {"tiny_lt16px": (0, 16), "small_16_32px": (16, 32), "medium_plus_gt32px": (32, 1e9)}
    out = {"people_in_test": int(n_gt), "operating_points": []}
    for fa in FA_RATES:
        ok = np.where(cfp / n_images <= fa)[0]
        if not len(ok):
            continue
        k = ok[-1]
        pt = {"false_alarms_per_image": fa, "threshold": round(float(s[k]), 4),
              "recall": round(float(ctp[k] / n_gt), 4), "precision": round(float(ctp[k] / (k + 1)), 4)}
        for name, (lo, hi) in bins.items():
            n = int(((sizes >= lo) & (sizes < hi)).sum())
            if n:
                hit = int((tp[: k + 1] & (sz[: k + 1] >= lo) & (sz[: k + 1] < hi)).sum())
                pt[f"recall_{name}"] = round(hit / n, 4)
        out["operating_points"].append(pt)
    return out


def animal_called_person(gts, preds, classes, threshold: float):
    """Share of labelled animals that the model calls 'person' at or above the alarm threshold (IoU >= 0.3).
    The search-and-rescue failure that matters most on BIRDSAI-like footage."""
    if "animal" not in classes:
        return None
    aid, pid = classes.index("animal"), classes.index("person")
    n = hit = 0
    for img_id, g in gts.items():
        ab = np.array([b for c, b in g if c == aid]).reshape(-1, 4)
        if not len(ab):
            continue
        B, S, C = preds.get(img_id, (np.zeros((0, 4)), np.zeros(0), np.zeros(0, int)))
        pb = B[(C == pid) & (S >= threshold)]
        n += len(ab)
        if len(pb):
            hit += int((iou(ab, pb).max(1) >= 0.3).sum())
    return {"animals": n, "called_person": hit, "rate": round(hit / n, 4) if n else None, "threshold": threshold}


def coco_eval(gt_json: Path, dets: list, cat_ids=None, img_ids=None):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    import contextlib, io

    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO()
        d = json.loads(Path(gt_json).read_text())
        # pycocotools reads a match to annotation id 0 as "no match", and our sets number from 0
        d["annotations"] = [{**an, "id": an["id"] + 1} for an in d["annotations"]]
        gt.dataset = d
        gt.createIndex()
        if not dets:
            return {"mAP50_95": 0.0, "mAP50": 0.0}
        dt = gt.loadRes(dets)
        ev = COCOeval(gt, dt, "bbox")
        ev.params.maxDets = [1, 100, 500]
        if cat_ids is not None:
            ev.params.catIds = cat_ids
        if img_ids is not None:
            ev.params.imgIds = img_ids
        ev.evaluate(); ev.accumulate(); ev.summarize()
    return {"mAP50_95": round(float(ev.stats[0]), 4), "mAP50": round(float(ev.stats[1]), 4)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=ROOT / "coco/core_v1")
    ap.add_argument("--split", default="test_thermal")
    ap.add_argument("--size", default="large")
    ap.add_argument("--resolution", type=int, default=704)
    ap.add_argument("--tile", type=int, default=0)
    ap.add_argument("--floor", type=float, default=0.05)
    ap.add_argument("--limit", type=int, default=0, help="first N images only (smoke tests)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--name", default=None)
    a = ap.parse_args(argv)

    classes = json.loads((a.data / "stats.json").read_text())["classes"]
    gt_json = a.data / a.split / "_annotations.coco.json"
    gt = json.loads(gt_json.read_text())
    images = gt["images"][: a.limit] if a.limit else gt["images"]
    model = load_model(a.weights, a.size, a.resolution, len(classes), a.device)
    t0 = time.time()
    preds, dets = {}, []
    for k, im in enumerate(images):
        with Image.open(a.data / a.split / im["file_name"]) as f:
            B, S, C = predict(model, f.convert("RGB"), a.floor, a.tile or None)
        preds[im["id"]] = (B, S, C)
        for b, s, c in zip(B, S, C):
            dets.append({"image_id": im["id"], "category_id": int(c), "score": float(s),
                         "bbox": [float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])]})
        if k % 200 == 0:
            print(f"{k}/{len(images)} {time.time() - t0:.0f}s", flush=True)
    secs = time.time() - t0
    ids = [im["id"] for im in images]
    gts = {i: [] for i in ids}
    for an in gt["annotations"]:
        if an["image_id"] in gts:
            x, y, w, h = an["bbox"]
            gts[an["image_id"]].append((an["category_id"], [x, y, x + w, y + h]))
    present = sorted({c for g in gts.values() for c, _ in g})
    pid = classes.index("person")
    res = {"weights": str(a.weights), "split": a.split, "images": len(images), "tile": a.tile or None,
           "seconds_per_image": round(secs / max(1, len(images)), 4),
           "all_classes": coco_eval(gt_json, dets, present, ids),
           "per_class": {classes[c]: coco_eval(gt_json, dets, [c], ids) for c in present},
           "per_source": {}, "person": coco_eval(gt_json, dets, [pid], ids) if pid in present else None}
    for src in sorted({im.get("source", "?") for im in images}):
        sid = [im["id"] for im in images if im.get("source") == src]
        res["per_source"][src] = {"all": coco_eval(gt_json, dets, present, sid),
                                  "person": coco_eval(gt_json, dets, [pid], sid) if pid in present else None}
    res["person_field_metrics"] = person_operating_points(gts, preds, pid, len(images))
    op = {p["false_alarms_per_image"]: p for p in res["person_field_metrics"].get("operating_points", [])}
    res["animal_called_person"] = animal_called_person(gts, preds, classes, op[0.1]["threshold"] if 0.1 in op else 0.5)
    hit = [c for c in ("person", "car", "bicycle", "other_vehicle") if c in classes and classes.index(c) in present]
    if a.split.startswith("test_hituav") or a.split.startswith("fold"):
        # Published HIT-UAV numbers use two different set-ups; report both, labelled, so neither is compared with the wrong one.
        res["hituav_headline"] = {
            "person_only": res["person"],                       # YOLOv8-s 0.9366 mAP50 (arXiv 2611.11735, Table XIII)
            "all_four_classes": coco_eval(gt_json, dets, [classes.index(c) for c in hit], ids),  # YOLOv4 84.75 (HIT-UAV paper, Table 4)
            "classes": hit, "dontcare": "masked grey (114) in the image, not scored"}
    name = a.name or a.weights.stem
    out = Path(__file__).resolve().parents[1] / "results" / name / f"{a.split}{'-tile%d' % a.tile if a.tile else ''}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2) + "\n")
    try:
        import gzip
        with gzip.open(out.with_suffix(".dets.json.gz"), "wt") as f:
            json.dump({"gt": str(gt_json), "classes": classes, "image_ids": ids, "dets": dets}, f)
    except Exception as e:  # never lose the scores because of the extra file
        print("could not save detections:", e)
    print(json.dumps({k: res[k] for k in ("all_classes", "person", "per_source", "seconds_per_image")}, indent=1))
    print(json.dumps(res["person_field_metrics"], indent=1))
    print(json.dumps({k: res.get(k) for k in ("hituav_headline", "animal_called_person")}, indent=1))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
