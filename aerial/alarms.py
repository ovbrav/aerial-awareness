"""Turn per-frame detections into a few reliable alarms: BoT-SORT tracking, then an alarm layer.

Runs in the tracking environment (Roboflow `trackers`, Apache-2.0; not the AGPL Ultralytics tracker):

    ~/datasets/aerial-awareness/.venv-track/bin/python -m aerial.alarms web/missions/<name>

It reads mission.json (written by aerial.replay), re-tracks the person detections, and writes back
track ids, confirmed flags, alarms and clue areas, plus a scorecard against the hand labels.

Layer 1, tracking: BoT-SORT with camera-motion compensation (sparse optical flow), buffered IoU so
tiny boxes that barely overlap from frame to frame still match, a two-pass match that keeps faint
detections of a live track, and a 2-second lost-track buffer.

Layer 2, alarms (one alarm = "a person may be at this spot", not "a new track id appeared"):
  * confirm: a track needs M hits in its last N frames and a mean score >= min_score
  * place:   every confirmed track is mapped into stabilised first-frame coordinates (homography
             from optical flow); a track within 3 box widths of an alarm raised in the last 30 s joins
             that alarm instead of raising a new one
  * cooldown: one alarm per place per 30 s; later tracks there only update it
A static target is never suppressed for not moving: an unconscious person does not move either.
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import cv2
import numpy as np


class Stabilizer:
    """Accumulates the homography from the current frame to the first frame (sparse optical flow)."""

    def __init__(self, scale: float = 0.5):
        self.prev, self.H, self.s = None, np.eye(3), scale

    def update(self, gray: np.ndarray) -> np.ndarray:
        g = cv2.resize(gray, None, fx=self.s, fy=self.s)
        if self.prev is not None:
            p0 = cv2.goodFeaturesToTrack(self.prev, 300, 0.01, 8)
            if p0 is not None and len(p0) >= 8:
                p1, st, _ = cv2.calcOpticalFlowPyrLK(self.prev, g, p0, None)
                ok = st.ravel() == 1
                if ok.sum() >= 8:
                    S = np.diag([self.s, self.s, 1.0])
                    h, _ = cv2.findHomography(p1[ok], p0[ok], cv2.RANSAC, 3.0)
                    if h is not None:
                        self.H = self.H @ (np.linalg.inv(S) @ h @ S)
        self.prev = g
        return self.H


class AlarmManager:
    def __init__(self, fps: float, m: int = 8, n: int = 12, min_score: float = 0.35,
                 merge_widths: float = 3.0, cooldown_s: float = 30.0):
        self.m, self.n, self.min_score, self.merge_widths = m, n, min_score, merge_widths
        self.cooldown = int(cooldown_s * fps)
        self.hist = collections.defaultdict(lambda: collections.deque(maxlen=n))
        self.alarmed, self.alarms, self.t = set(), [], -1

    def update(self, xyxy, tids, scores, H):
        """-> (set of confirmed track ids this frame, list of new alarms)."""
        self.t += 1
        seen = {int(t): (b, float(s)) for b, t, s in zip(xyxy, tids, scores) if t >= 0}
        for tid in set(self.hist) | set(seen):
            self.hist[tid].append(seen[tid][1] if tid in seen else None)
        confirmed, new = set(), []
        for tid, (box, _) in seen.items():
            h = [s for s in self.hist[tid] if s is not None]
            if tid in self.alarmed:
                confirmed.add(tid)
                continue
            if len(h) < self.m or np.mean(h) < self.min_score:
                continue
            confirmed.add(tid)
            self.alarmed.add(tid)
            cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
            p = H @ np.array([cx, cy, 1.0])
            gx, gy = p[0] / p[2], p[1] / p[2]
            w = max(box[2] - box[0], box[3] - box[1], 8.0)
            for a in self.alarms:
                if self.t - a["last"] < self.cooldown and np.hypot(gx - a["x"], gy - a["y"]) < self.merge_widths * w:
                    a.update(x=gx, y=gy, last=self.t)
                    a["tracks"].append(tid)
                    a["box"] = [float(v) for v in box]
                    break
            else:
                a = {"x": gx, "y": gy, "frame": self.t, "last": self.t, "tracks": [tid], "box": [float(v) for v in box]}
                self.alarms.append(a)
                new.append(a)
        return confirmed, new


def iou(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x0 = np.maximum(a[:, None, 0], b[None, :, 0]); y0 = np.maximum(a[:, None, 1], b[None, :, 1])
    x1 = np.minimum(a[:, None, 2], b[None, :, 2]); y1 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    ar = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])
    return inter / (ar(a)[:, None] + ar(b)[None, :] - inter + 1e-9)


def run(mission_dir: Path, m=8, n=12, min_score=0.35, buffer_ratio=1.0, write=True):
    import supervision as sv
    from trackers import BoTSORTTracker
    from trackers.utils.iou import BIoU

    mission = json.loads((mission_dir / "mission.json").read_text())
    fps = mission["fps"]
    tracker = BoTSORTTracker(lost_track_buffer=int(2 * fps), frame_rate=fps, track_activation_threshold=0.45,
                             minimum_consecutive_frames=3, high_conf_det_threshold=0.35,
                             minimum_iou_threshold_first_assoc=0.1, minimum_iou_threshold_second_assoc=0.1,
                             minimum_iou_threshold_unconfirmed_assoc=0.1, enable_cmc=True,
                             cmc_method="sparseOptFlow", iou=BIoU(buffer_ratio=buffer_ratio))
    stab, alarms_mgr = Stabilizer(), AlarmManager(fps, m=m, n=n, min_score=min_score)
    to_xyxy = lambda b: [b[0], b[1], b[0] + b[2], b[1] + b[3]]
    people_frames = people_hit = false_boxes = 0
    first_seen, first_alarmed = {}, {}
    for i, f in enumerate(mission["frames"]):
        frame = cv2.imread(str(mission_dir / "frames" / f"{i:05d}.jpg"))
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        persons = [d for d in f["dets"] if d["cls"] == "person"]
        dets = sv.Detections(xyxy=np.array([to_xyxy(d["box"]) for d in persons], dtype=float).reshape(-1, 4),
                             confidence=np.array([d["score"] for d in persons], dtype=float),
                             class_id=np.zeros(len(persons), dtype=int))
        tracked = tracker.update(dets, frame=frame)
        H = stab.update(gray)
        tids = tracked.tracker_id if tracked.tracker_id is not None else np.full(len(tracked), -1)
        confirmed, _ = alarms_mgr.update(tracked.xyxy, tids, tracked.confidence, H)
        # write back: tracked person boxes replace raw ones (animals untouched)
        new_dets = [d for d in f["dets"] if d["cls"] != "person"]
        for b, t, s in zip(tracked.xyxy, tids, tracked.confidence):
            new_dets.append({"cls": "person", "score": round(float(s), 3), "track": f"p{int(t)}",
                             "confirmed": int(t) in confirmed,
                             "box": [round(float(b[0]), 1), round(float(b[1]), 1), round(float(b[2] - b[0]), 1), round(float(b[3] - b[1]), 1)]})
        f["dets"] = new_dets
        # scorecard against the hand labels
        gt = np.array([to_xyxy(g["box"]) for g in f["gt"] if g["cls"] == "person"]).reshape(-1, 4)
        cb = np.array([to_xyxy(d["box"]) for d in new_dets if d["cls"] == "person" and d["confirmed"]]).reshape(-1, 4)
        ious = iou(cb, gt)
        if len(gt):
            people_frames += 1
            people_hit += int(len(cb) > 0 and (ious.max(0) >= 0.3).any())
        false_boxes += int((ious.max(1) < 0.3).sum()) if len(gt) else len(cb)
        gids = [g.get("id") for g in f["gt"] if g["cls"] == "person"]
        for j, gid in enumerate(gids):
            first_seen.setdefault(gid, i)
            if len(cb) and ious[:, j].max() >= 0.3:
                first_alarmed.setdefault(gid, i)
    clues = [{"frame": a["frame"], "last_frame": a["last"], "tracks": [f"p{t}" for t in a["tracks"]],
              "box": [round(a["box"][0], 1), round(a["box"][1], 1), round(a["box"][2] - a["box"][0], 1), round(a["box"][3] - a["box"][1], 1)],
              "score": 1.0} for a in alarms_mgr.alarms]
    for c in clues:  # best score among the alarm's tracks, from the written-back frames
        best = 0.0
        for f in mission["frames"][c["frame"]: c["last_frame"] + 1]:
            for d in f["dets"]:
                if d.get("track") in c["tracks"]:
                    best = max(best, d["score"])
        c["score"] = round(best, 3)
    true_people = len({g.get("id") for f in mission["frames"] for g in f["gt"] if g["cls"] == "person" and g.get("id") is not None})
    score = {"tracker": "BoT-SORT (Roboflow trackers), CMC sparse optical flow, BIoU buffer %.2f" % buffer_ratio,
             "alarm_rule": f"{m} of last {n} frames, mean score >= {min_score}, merge within 3 box widths, 30 s cooldown",
             "alarms": len(clues), "true_people_in_clip": true_people or None,
             "confirmed_tracks": len(alarms_mgr.alarmed),
             "people_found": len(first_alarmed),
             "people_found_within_5s": sum(1 for g, t in first_alarmed.items() if t - first_seen[g] <= 5 * fps),
             "frames_with_a_person": people_frames,
             "share_of_those_frames_with_a_confirmed_hit": round(people_hit / max(1, people_frames), 3),
             "false_confirmed_boxes_per_frame": round(false_boxes / max(1, len(mission["frames"])), 3)}
    mission.update(clues=clues, alarms=[{"track": c["tracks"][0], "frame": c["frame"], "score": c["score"], "box": c["box"]} for c in clues],
                   confirm_rule=f"{m} of last {n} frames, mean score ≥ {min_score}", tracking=score)
    if write:
        (mission_dir / "mission.json").write_text(json.dumps(mission, separators=(",", ":")))
    return score


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mission", type=Path)
    ap.add_argument("--m", type=int, default=8)
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--min-score", type=float, default=0.35)
    ap.add_argument("--buffer", type=float, default=1.0)
    ap.add_argument("--sweep", action="store_true", help="try a small grid of settings, write nothing")
    a = ap.parse_args(argv)
    if a.sweep:
        for m, n in ((3, 5), (5, 8), (8, 12), (10, 15)):
            for buf in (0.25, 0.5, 1.0):
                s = run(a.mission, m, n, a.min_score, buf, write=False)
                print(m, n, buf, {k: s[k] for k in ("alarms", "people_found", "confirmed_tracks", "share_of_those_frames_with_a_confirmed_hit", "false_confirmed_boxes_per_frame")})
        return
    print(json.dumps(run(a.mission, a.m, a.n, a.min_score, a.buffer), indent=1))


if __name__ == "__main__":
    main()
