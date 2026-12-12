"""Cut thermal false alarms with track persistence, measured on BIRDSAI test videos.

    python -m aerial.persistence --weights MODEL.pth                  # all TestReal videos, every frame
    python -m aerial.persistence --weights MODEL.pth --videos 2 --max-frames 200   # quick check

A hot rock or a sun-warmed bush can look like a person in one frame, but it rarely produces a steady
track. Each person detection joins a track if its centre is close to that track's last position; a
track is "confirmed" once it has hits in N of the last M frames, and only confirmed tracks raise an
alert. The report compares raw detections against confirmed ones at several confidence thresholds:
person recall per frame and false alarms per 1,000 frames (an alarm that matches no real person).
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
from PIL import Image

from aerial.evaluate import ROOT, iou, load_model, predict

PERSON, ANIMAL = 0, 8  # class ids in core_v1 (stats.json order)


class Tracker:
    def __init__(self, n: int, m: int):
        self.n, self.m, self.tracks, self.next_id = n, m, [], 0

    def step(self, boxes: np.ndarray) -> np.ndarray:
        """boxes (K,4) for this frame -> bool (K,) confirmed."""
        centres = (boxes[:, :2] + boxes[:, 2:]) / 2 if len(boxes) else np.zeros((0, 2))
        sizes = np.sqrt((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])) if len(boxes) else np.zeros(0)
        assigned = [-1] * len(boxes)
        free = set(range(len(self.tracks)))
        for k in np.argsort(-sizes):
            best, bd = -1, 1e9
            for t in free:
                d = np.linalg.norm(self.tracks[t]["c"] - centres[k])
                if d < max(25.0, 2.0 * sizes[k]) and d < bd:
                    best, bd = t, d
            if best >= 0:
                free.discard(best)
                assigned[k] = best
        for t in self.tracks:
            t["hits"].append(0)
        for k, t in enumerate(assigned):
            if t < 0:
                self.tracks.append({"c": centres[k], "hits": deque([0] * (self.m - 1), maxlen=self.m), "id": self.next_id})
                self.next_id += 1
                t = len(self.tracks) - 1
                self.tracks[t]["hits"].append(1)
            else:
                self.tracks[t]["hits"][-1] = 1
                self.tracks[t]["c"] = centres[k]
            assigned[k] = t
        out = np.array([sum(self.tracks[t]["hits"]) >= self.n for t in assigned], bool)
        self.tracks = [t for t in self.tracks if sum(t["hits"]) > 0]
        return out


def video_gt(ann: Path):
    gt = defaultdict(list)
    with ann.open() as f:
        for row in csv.reader(f):
            if len(row) >= 7 and int(row[6]) == 1:  # humans only
                fr, x, y, w, h = int(row[0]), *map(float, row[2:6])
                gt[fr].append([x, y, x + w, y + h])
    return gt


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--size", default="large")
    ap.add_argument("--resolution", type=int, default=704)
    ap.add_argument("--tile", type=int, default=0)
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--m", type=int, default=5)
    ap.add_argument("--videos", type=int, default=0)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--name", default=None)
    a = ap.parse_args(argv)

    base = ROOT / "raw/birdsai/data/TestReal"
    model = load_model(a.weights, a.size, a.resolution, 9, a.device)
    thresholds = (0.3, 0.4, 0.5, 0.6, 0.7)
    stats = {t: {"raw": [0, 0], "confirmed": [0, 0]} for t in thresholds}  # [true hits, false alarms]
    n_frames = n_people = 0
    videos = sorted(p.name for p in (base / "images").iterdir() if p.is_dir())
    videos = videos[: a.videos] if a.videos else videos
    for vid in videos:
        gt = video_gt(base / "annotations" / f"{vid}.csv")
        frames = sorted((base / "images" / vid).glob("*.jpg"))
        frames = frames[: a.max_frames] if a.max_frames else frames
        trackers = {t: Tracker(a.n, a.m) for t in thresholds}
        for p in frames:
            fr = int(p.stem.rsplit("_", 1)[1])
            g = np.array(gt.get(fr, [])).reshape(-1, 4)
            with Image.open(p) as im:
                B, S, C = predict(model, im.convert("RGB"), min(thresholds), a.tile or None)
            pb, ps = B[C == PERSON], S[C == PERSON]
            n_frames += 1
            n_people += len(g)
            for t in thresholds:
                keep = ps >= t
                boxes = pb[keep]
                conf = trackers[t].step(boxes)
                for kind, sel in (("raw", np.ones(len(boxes), bool)), ("confirmed", conf)):
                    b = boxes[sel]
                    ious = iou(b, g)
                    matched = ious.max(0) >= 0.3 if len(b) and len(g) else np.zeros(len(g), bool)
                    false = (ious.max(1) < 0.3) if len(g) else np.ones(len(b), bool)
                    stats[t][kind][0] += int(matched.sum())
                    stats[t][kind][1] += int(false.sum())
        print(f"{vid}: {len(frames)} frames", flush=True)
    rows = []
    for t in thresholds:
        r = {"threshold": t}
        for kind in ("raw", "confirmed"):
            hits, fa = stats[t][kind]
            r[f"{kind}_person_recall"] = round(hits / max(1, n_people), 4)
            r[f"{kind}_false_alarms_per_1000_frames"] = round(1000 * fa / max(1, n_frames), 1)
        rows.append(r)
    res = {"weights": str(a.weights), "videos": len(videos), "frames": n_frames, "people_boxes": n_people,
           "confirm_rule": f"{a.n} of last {a.m} frames", "match_iou": 0.3, "tile": a.tile or None, "rows": rows}
    out = Path(__file__).resolve().parents[1] / "results" / (a.name or a.weights.stem) / "birdsai_persistence.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
