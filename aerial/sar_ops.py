"""Search-operations numbers for the deployed detector: false alarms per km², per frame and per true find.

    python -m aerial.sar_ops --dets-root <checkout with results/*/*.dets.json.gz> --out results/sar_ops_metrics.json

Settings are frozen in DECISIONS.md (2026-12-21) before this ran: tiles 320, thresholds 0.5732 and 0.2216
(hituav_only on MONET), fold models on the HIT-UAV date folds (hituav_only saw every HIT-UAV day),
hituav_only on AIResQ and WiSARD. Reads saved detections only, so it needs no GPU.

Per frame: false alarms (person boxes at or above the threshold with IoU < 0.5 to every unmatched person
label, greedy by score), true finds (matched labels), labels, and the imaged ground area from altitude,
camera angle and the camera's thermal field of view (ground beyond 1 km slant range not counted).
HIT-UAV: altitude and angle from the file name, DJI Zenmuse XT2 (25 x 20 degrees). AIResQ: DJI
RelativeAltitude and GimbalPitchDegree from each image's metadata, field of view per camera model.
WiSARD has no altitude, so only per-frame rates.

Main number: false alarms per true find. Review seconds per true find = false alarms per find x review
seconds per alarm (assumption, 10 s; 5 s and 20 s also given). 95% intervals: 1,000 bootstrap draws of
whole flights or sequences (aerial.bootstrap clusters).
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from aerial.bootstrap import ROOT, cluster_of, hit_dates
from aerial.search.geo import pixel_to_ground

THRESHOLDS = {"0.1 false boxes/frame on MONET": 0.5732, "0.5 false boxes/frame on MONET": 0.2216}
REVIEW_SECONDS = {"assumed (10 s per alarm)": 10, "low (5 s)": 5, "high (20 s)": 20}
MAX_RANGE_M, IOU, N_BOOT = 1000.0, 0.5, 1000
HIT_UAV_HFOV = 25.0  # DJI Zenmuse XT2 25 mm, 640x512: 25 x 20 degrees (HIT-UAV paper, DJI spec)

# Thermal horizontal field of view per AIResQ camera, 640x512, 12 um pixels.
CAMERAS = {
    "ZH20T": {
        "hfov_deg": round(math.degrees(2 * math.atan(320 * 0.012 / 13.5)), 2),
        "source": "https://enterprise.dji.com/zenmuse-h20-series/specs (thermal: focal length 13.5 mm, "
        "DFOV 40.6 deg, 640x512, 12 um); HFOV = 2 atan(3.84 mm / 13.5 mm)",
    },
    "M3T": {
        "hfov_deg": round(math.degrees(2 * math.atan(320 / (math.hypot(320, 256) / math.tan(math.radians(30.5))))), 2),
        "source": "https://enterprise.dji.com/mavic-3-enterprise/specs (Mavic 3T thermal: DFOV 61 deg, 640x512); "
        "HFOV from the diagonal",
    },
    "MAVIC2-ENTERPRISE-ADVANCED": {
        "hfov_deg": round(math.degrees(2 * math.atan(320 * 0.012 / 9.0)), 2),
        "source": "DJI Mavic 2 Enterprise Advanced thermal: 9 mm lens, 640x512, 12 um (DJI spec; the spec page "
        "could not be read automatically, so this value is not checked against the page); HFOV = 2 atan(3.84 / 9)",
    },
}


def footprint_km2(alt_m: float, angle_deg: float, hfov: float, w: int = 640, h: int = 512) -> float:
    """Ground area seen by one frame, clipped to MAX_RANGE_M slant range (angle 90 = straight down)."""
    edge = (
        [(u, 0) for u in np.linspace(0, w, 9)]
        + [(w, v) for v in np.linspace(0, h, 9)]
        + [(u, h) for u in np.linspace(w, 0, 9)]
        + [(0, v) for v in np.linspace(h, 0, 9)]
    )
    max_ground = math.sqrt(max(0.0, MAX_RANGE_M**2 - alt_m**2))
    pts = []
    for u, v in edge:
        g = pixel_to_ground(u, v, w, h, hfov, -angle_deg, 0.0, alt_m)
        if g is None:  # ray above the horizon: clip at the range limit along that direction
            continue
        e, n = g
        d = math.hypot(e, n)
        if d > max_ground:
            e, n = e * max_ground / d, n * max_ground / d
        pts.append((e, n))
    if len(pts) < 3:
        return 0.0
    x, y = np.array(pts).T
    return float(abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))) / 2) / 1e6


def dji_meta(path: Path) -> dict:
    head = path.read_bytes()[:200_000].decode("latin-1")

    def get(key):
        m = re.search(rf'{key}="([^"]+)"', head)
        return m.group(1) if m else None

    return {
        "alt": float(get("drone-dji:RelativeAltitude") or "nan"),
        "pitch": float(get("drone-dji:GimbalPitchDegree") or "nan"),
        "model": get("tiff:Model") or "",
        "time": get("xmp:CreateDate") or get("exif:DateTimeOriginal") or "",
    }


def camera_of(model: str) -> str | None:
    return next((k for k in CAMERAS if k in model.upper()), None)


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / max(1e-9, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def frames_of(dets_path: Path, dates: dict) -> tuple[list[dict], dict]:
    """Per-frame records with the person boxes and labels; and notes on metadata coverage."""
    with gzip.open(dets_path, "rt") as f:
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
    out, cams, missing = [], defaultdict(int), 0
    for iid, im in imgs.items():
        name = im["file_name"]
        src, _, rest = name.partition("__")
        area, cluster = None, cluster_of(name, dates)
        if src == "hituav":
            _, alt, angle = rest.split("_")[:3]
            area = footprint_km2(float(alt), float(angle), HIT_UAV_HFOV, im["width"], im["height"])
        elif src == "airesq":
            meta = dji_meta(ROOT / "raw/airesq/Benchmark/images" / rest)
            cam = camera_of(meta["model"])
            cams[cam or meta["model"] or "unknown"] += 1
            if cam and not math.isnan(meta["alt"]) and not math.isnan(meta["pitch"]):
                area = footprint_km2(meta["alt"], -meta["pitch"], CAMERAS[cam]["hfov_deg"], im["width"], im["height"])
            if cluster.endswith("/undated"):
                cluster = f"airesq/{cam}/{meta['time'][:13]}"
        if area is None:
            missing += 1
        out.append({"cluster": cluster, "area": area, "labels": labels[iid], "boxes": boxes[iid]})
    return out, {"frames": len(out), "frames_without_footprint": missing, "cameras": dict(cams)}


def score_frame(fr: dict, thr: float) -> tuple[int, int, int]:
    """-> (false alarms, true finds, labels) at one threshold."""
    used, fa = set(), 0
    for _, b in sorted((t for t in fr["boxes"] if t[0] >= thr), key=lambda t: -t[0]):
        best, bj = 0.0, None
        for j, g in enumerate(fr["labels"]):
            if j not in used and (o := iou(b, g)) > best:
                best, bj = o, j
        if best >= IOU:
            used.add(bj)
        else:
            fa += 1
    return fa, len(used), len(fr["labels"])


def metrics(rows: np.ndarray, use_area: bool) -> dict:
    """rows: per-frame [fa, finds, labels, area]."""
    fa, finds, labels, area = rows.sum(0)
    out = {
        "false_alarms_per_frame": fa / len(rows),
        "false_alarms_per_find": fa / finds if finds else None,
        "recall": finds / labels if labels else None,
    }
    if use_area:
        out["false_alarms_per_km2"] = fa / area if area else None
    for k, s in REVIEW_SECONDS.items():
        out[f"review_seconds_per_find, {k}"] = fa / finds * s if finds else None
    return out


def summarize(frames: list[dict], thr: float, seed: int = 0) -> dict:
    use_area = all(f["area"] is not None for f in frames)
    per = np.array([[*score_frame(f, thr), f["area"] or 0.0] for f in frames], dtype=float)
    clusters = sorted({f["cluster"] for f in frames})
    idx = {c: [i for i, f in enumerate(frames) if f["cluster"] == c] for c in clusters}
    point = metrics(per, use_area)
    rng, draws = np.random.default_rng(seed), defaultdict(list)
    for _ in range(N_BOOT):
        pick = rng.integers(0, len(clusters), len(clusters))
        sample = per[np.concatenate([idx[clusters[k]] for k in pick])]
        for k, v in metrics(sample, use_area).items():
            if v is not None:
                draws[k].append(v)
    fa, finds, labels, area = per.sum(0)
    res = {
        "threshold": thr,
        "frames": len(frames),
        "flights_or_sequences": len(clusters),
        "false_alarms": int(fa),
        "true_finds": int(finds),
        "people": int(labels),
        "imaged_km2": round(area, 3) if use_area else None,
    }
    for k, v in point.items():
        ci = np.percentile(draws[k], [2.5, 97.5]).round(4).tolist() if draws[k] else None
        res[k] = {"value": None if v is None else round(v, 4), "ci95": ci}
    return res


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dets-root", type=Path, default=Path("."), help="checkout whose results/ holds the .dets files")
    ap.add_argument("--out", type=Path, default=Path("results/sar_ops_metrics.json"))
    a = ap.parse_args(argv)
    sets = {f"hituav_fold{f} (fold model, held-out days {f})": f"hituav_fold{f}/fold{f}_test-tile320" for f in "ABC"}
    sets["airesq (hituav_only)"] = "hituav_only/test_airesq-tile320"
    sets["wisard (hituav_only)"] = "hituav_only/test_wisard-tile320"
    dates = hit_dates()
    out = {
        "settings": "Frozen in DECISIONS.md 2026-12-21: tiles 320; thresholds 0.5732 and 0.2216 come from "
        "hituav_only on MONET and are not re-tuned per fold; IoU 0.5; ground beyond 1 km slant range not counted.",
        "review_seconds_note": "Review seconds per true find = false alarms per find x seconds per alarm; the "
        "seconds per alarm are an assumption (10 s, with 5 s and 20 s), not a measurement.",
        "cameras": {"hituav (DJI Zenmuse XT2)": {"hfov_deg": HIT_UAV_HFOV}, **CAMERAS},
        "sets": {},
        "missing": [],
    }
    pooled = []
    for label, stem in sets.items():
        p = a.dets_root / "results" / f"{stem}.dets.json.gz"
        if not p.exists():
            out["missing"].append(str(p))
            continue
        frames, notes = frames_of(p, dates)
        if label.startswith("hituav_fold"):
            pooled += frames
        if notes["frames_without_footprint"] > 0.5 * notes["frames"]:
            for f in frames:
                f["area"] = None  # more than half without altitude/field of view: per-frame rates only
        elif notes["frames_without_footprint"]:
            frames = [f for f in frames if f["area"] is not None]
            notes["note"] = "frames without a footprint left out"
        out["sets"][label] = {"input": str(p), **notes, "by_threshold": {k: summarize(frames, t) for k, t in THRESHOLDS.items()}}
    if len(pooled) and not any("fold" in m for m in out["missing"]):
        out["sets"]["hituav folds A+B+C pooled"] = {
            "frames": len(pooled),
            "by_threshold": {k: summarize(pooled, t) for k, t in THRESHOLDS.items()},
        }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1) + "\n")
    for label, s in out["sets"].items():
        r = s["by_threshold"]["0.1 false boxes/frame on MONET"]
        km = r.get("false_alarms_per_km2", {}).get("value") if isinstance(r.get("false_alarms_per_km2"), dict) else None
        print(f"{label}: FA/find {r['false_alarms_per_find']['value']} {r['false_alarms_per_find']['ci95']} "
              f"FA/km2 {km} FA/frame {r['false_alarms_per_frame']['value']} recall {r['recall']['value']}")
    if out["missing"]:
        print("missing:", out["missing"])


if __name__ == "__main__":
    main()
