"""Make a mission-replay bundle for the web demo from one BIRDSAI test video.

    python -m aerial.replay --weights MODEL.pth --video 0000000371_0000000000 --start 0 --frames 400

Writes web/missions/<name>/: frames as JPEGs, and mission.json with, per frame, every person and
animal detection (score, track id, confirmed or not) plus the hand-drawn ground truth. Alarms are
person tracks that reach "confirmed" (hits in N of the last M frames); the page lists each alarm with
the frame it was first confirmed on.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from aerial.evaluate import ROOT, load_model, predict
from aerial.persistence import Tracker, camera_shift, grey

CLASSES = ["person", "bicycle", "motorcycle", "car", "van", "truck", "bus", "other_vehicle", "animal"]
KEEP = {0: "person", 8: "animal"}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--video", default="0000000371_0000000000")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--frames", type=int, default=400)
    ap.add_argument("--threshold", type=float, default=0.4)
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--m", type=int, default=5)
    ap.add_argument("--tile", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--name", default=None)
    ap.add_argument("--fps", type=float, default=10.0, help="playback rate shown in the page")
    a = ap.parse_args(argv)

    base = ROOT / "raw/birdsai/data/TestReal"
    frames = sorted((base / "images" / a.video).glob("*.jpg"))[a.start : a.start + a.frames]
    gt = defaultdict(list)
    with (base / "annotations" / f"{a.video}.csv").open() as f:
        for row in csv.reader(f):
            if len(row) >= 7 and int(row[6]) in (0, 1):
                fr, x, y, w, h = int(row[0]), *map(float, row[2:6])
                gt[fr].append({"cls": "person" if int(row[6]) == 1 else "animal", "id": int(row[1]), "box": [round(x, 1), round(y, 1), round(w, 1), round(h, 1)]})

    name = a.name or f"birdsai-{a.video[:10].lstrip('0')}-{a.start}"
    out = Path(__file__).resolve().parents[1] / "web/missions" / name
    if out.exists():
        shutil.rmtree(out)
    (out / "frames").mkdir(parents=True)
    model = load_model(a.weights, "large", 704, len(CLASSES), a.device)
    trackers = {c: Tracker(a.n, a.m) for c in KEEP}
    alarms, records, prev = {}, [], None
    t0 = time.time()
    for i, p in enumerate(frames):
        fr = int(p.stem.rsplit("_", 1)[1])
        shutil.copy2(p, out / "frames" / f"{i:05d}.jpg")
        with Image.open(p) as im:
            W, H = im.size
            B, S, C = predict(model, im.convert("RGB"), a.threshold, a.tile or None)
            g_cur = grey(im)
        shift = camera_shift(prev, g_cur)
        prev = g_cur
        dets = []
        for c, label in KEEP.items():
            m = C == c
            boxes, scores = B[m], S[m]
            conf = trackers[c].step(boxes, shift)
            for b, s, ok, tid in zip(boxes, scores, conf, trackers[c].last_ids):
                key = f"{label[0]}{tid}"
                dets.append({"cls": label, "score": round(float(s), 3), "track": key, "confirmed": bool(ok),
                             "box": [round(float(b[0]), 1), round(float(b[1]), 1), round(float(b[2] - b[0]), 1), round(float(b[3] - b[1]), 1)]})
                if ok and label == "person" and key not in alarms:
                    alarms[key] = {"track": key, "frame": i, "score": round(float(s), 3), "box": dets[-1]["box"]}
        records.append({"i": i, "source_frame": fr, "dets": dets, "gt": gt.get(fr, [])})
        if i % 50 == 0:
            print(f"{i}/{len(frames)} {time.time() - t0:.0f}s", flush=True)
    # Clue areas: SAR teams want "look here", not one alert per box. Alarms that start within 3 s and
    # 120 px of an existing clue join it; the clue's box grows to cover them.
    clues = []
    for al in sorted(alarms.values(), key=lambda x: x["frame"]):
        x, y, w, h = al["box"]
        cx, cy = x + w / 2, y + h / 2
        for c in clues:
            bx = c["box"]
            if al["frame"] - c["last_frame"] <= 3 * a.fps and abs(cx - (bx[0] + bx[2] / 2)) <= 120 and abs(cy - (bx[1] + bx[3] / 2)) <= 120:
                x0, y0 = min(bx[0], x), min(bx[1], y)
                x1, y1 = max(bx[0] + bx[2], x + w), max(bx[1] + bx[3], y + h)
                c.update(box=[round(x0, 1), round(y0, 1), round(x1 - x0, 1), round(y1 - y0, 1)], last_frame=al["frame"],
                         tracks=c["tracks"] + [al["track"]], score=max(c["score"], al["score"]))
                break
        else:
            clues.append({"frame": al["frame"], "last_frame": al["frame"], "box": al["box"], "tracks": [al["track"]], "score": al["score"]})
    mission = {
        "name": name, "source": f"BIRDSAI TestReal video {a.video}, frames {a.start}-{a.start + len(frames) - 1}",
        "source_license": "CDLA-Permissive-1.0 (BIRDSAI, Bondi et al., WACV 2020)",
        "model": a.weights.name, "threshold": a.threshold, "confirm_rule": f"{a.n} of last {a.m} frames",
        "tile": a.tile or None, "width": W, "height": H, "fps": a.fps, "frames": records,
        "alarms": sorted(alarms.values(), key=lambda x: x["frame"]), "clues": clues,
    }
    (out / "mission.json").write_text(json.dumps(mission, separators=(",", ":")))
    idx = Path(__file__).resolve().parents[1] / "web/missions/index.json"
    names = sorted(d.name for d in idx.parent.iterdir() if (d / "mission.json").exists())
    idx.write_text(json.dumps(names))
    print(f"saved {out} ({len(frames)} frames, {len(alarms)} person tracks confirmed, {len(clues)} clue areas, {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
