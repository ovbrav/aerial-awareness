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


def camera_shift(prev, cur):
    """Global image shift between two greyscale frames (phase correlation). Drones move, so without
    this a person's track breaks every time the camera pans."""
    import cv2

    if prev is None or prev.shape != cur.shape:
        return (0.0, 0.0)
    (dx, dy), response = cv2.phaseCorrelate(prev, cur)
    return (dx, dy) if response > 0.05 else (0.0, 0.0)


def grey(im) -> np.ndarray:
    return np.asarray(im.convert("L"), dtype=np.float32)


class Tracker:
    """Each detection joins the nearest live track (optimal one-to-one assignment, camera motion
    removed). A track is confirmed once it has hits in N of its last M frames, and stays confirmed
    while alive; it dies after max_age frames with no hit, so a person briefly missed keeps their id."""

    def __init__(self, n: int, m: int, max_age: int = 15):
        self.n, self.m, self.max_age, self.tracks, self.next_id = n, m, max_age, [], 0
        self.last_ids = []

    def _realign(self, centres, max_jump=80.0, tol=8.0):
        """Thermal gimbals jump tens of pixels between frames, and phase correlation often misses it on
        low-texture thermal images. Find the single translation that lines up the most recently seen
        tracks with this frame's detections (at least two agreeing pairs), and apply it."""
        recent = [t for t in self.tracks if t["age"] <= 2]
        if len(recent) < 2 or len(centres) < 2:
            return
        tc = np.array([t["c"] for t in recent])
        diffs = (centres[:, None, :] - tc[None, :, :]).reshape(-1, 2)
        diffs = diffs[np.linalg.norm(diffs, axis=1) <= max_jump]
        if not len(diffs):
            return

        def support(v):
            d = np.linalg.norm(centres[:, None, :] - (tc + v)[None, :, :], axis=2)
            return int((d.min(axis=0) <= tol).sum())

        best = max(diffs, key=support)
        if support(best) >= 2 and support(best) > support(np.zeros(2)):
            sel = np.linalg.norm(centres[:, None, :] - (tc + best)[None, :, :], axis=2).min(axis=0) <= tol
            nearest = centres[np.linalg.norm(centres[:, None, :] - (tc + best)[None, :, :], axis=2).argmin(axis=0)]
            v = np.median((nearest - tc)[sel], axis=0)
            for t in self.tracks:
                t["c"] = t["c"] + v

    def step(self, boxes: np.ndarray, shift=(0.0, 0.0)) -> np.ndarray:
        """boxes (K,4) for this frame -> bool (K,) confirmed. shift = camera motion (dx, dy) in pixels
        since the previous frame; track positions are moved by it before matching."""
        from scipy.optimize import linear_sum_assignment

        for t in self.tracks:
            t["c"] = t["c"] + np.asarray(shift, dtype=float)
        centres = (boxes[:, :2] + boxes[:, 2:]) / 2 if len(boxes) else np.zeros((0, 2))
        sizes = np.sqrt((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])) if len(boxes) else np.zeros(0)
        assigned = [-1] * len(boxes)
        self._realign(centres)
        if len(boxes) and self.tracks:
            tc = np.array([t["c"] for t in self.tracks])
            dist = np.linalg.norm(centres[:, None, :] - tc[None, :, :], axis=2)
            gate = np.maximum(20.0, 1.5 * sizes)[:, None] * (1 + 0.25 * np.array([min(t["age"], 4) for t in self.tracks]))[None, :]
            cost = np.where(dist <= gate, dist, 1e6)
            rows, cols = linear_sum_assignment(cost)
            for r, c in zip(rows, cols):
                if cost[r, c] < 1e6:
                    assigned[r] = c
        for t in self.tracks:
            t["hits"].append(0)
            t["age"] += 1
        for k, t in enumerate(assigned):
            if t < 0:
                self.tracks.append({"c": centres[k], "hits": deque([0] * self.m, maxlen=self.m), "id": self.next_id,
                                    "age": 0, "confirmed": False})
                self.next_id += 1
                t = len(self.tracks) - 1
            tr = self.tracks[t]
            tr["hits"][-1] = 1
            tr["c"], tr["age"] = centres[k], 0
            tr["confirmed"] = tr["confirmed"] or sum(tr["hits"]) >= self.n
            assigned[k] = t
        out = np.array([self.tracks[t]["confirmed"] for t in assigned], bool)
        self.last_ids = [self.tracks[t]["id"] for t in assigned]
        self.tracks = [t for t in self.tracks if t["age"] <= self.max_age]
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
        prev = None
        for p in frames:
            fr = int(p.stem.rsplit("_", 1)[1])
            g = np.array(gt.get(fr, [])).reshape(-1, 4)
            with Image.open(p) as im:
                B, S, C = predict(model, im.convert("RGB"), min(thresholds), a.tile or None)
                g_cur = grey(im)
            shift = camera_shift(prev, g_cur)
            prev = g_cur
            pb, ps = B[C == PERSON], S[C == PERSON]
            n_frames += 1
            n_people += len(g)
            for t in thresholds:
                keep = ps >= t
                boxes = pb[keep]
                conf = trackers[t].step(boxes, shift)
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
