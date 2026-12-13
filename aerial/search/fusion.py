"""Fuse detections from every drone into places on the ground, and confirm a place only after two
independent looks.

  cluster    DBSCAN on map positions in metres (eps 12 m, min_samples 1): one cluster = one candidate place
  position   inverse-variance weighted mean of its detections
  look       one drone's pass over the place that saw it in 2+ frames (it persisted in that drone's
             video; a one-frame blob does not count as a look)
  candidate  a place with one look
  confirmed  2+ looks, from 2+ drones, or from the same drone 30+ s apart
  revisit    a candidate that is not confirmed is sent to the nearest drone for a second look

Voting removes random noise but not steady decoys (a warm rock, a bedded-down deer): those show up on
every look. That is the crop classifier's job, and in the end the human review queue's.

Design rule: places, not people. Confidence counts distinct drones and passes, never identities.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

EPS_M = 12.0
MIN_GAP_S = 30.0


@dataclass
class Place:
    id: int
    xy: np.ndarray
    n_dets: int
    looks: int
    drones: int
    first_t: float
    last_t: float
    best_score: float
    status: str                       # "noise", "candidate" or "confirmed"
    truth: str = "noise"              # majority truth of its detections (simulator only, for scoring)
    det_idx: list = field(default_factory=list)


def status_of(dets, min_gap_s=MIN_GAP_S, min_frames=2):
    per_look = {}
    for d in dets:
        per_look.setdefault((d.drone, d.pass_id), []).append(d.t)
    looks = {k: v for k, v in per_look.items() if len(v) >= min_frames}
    drones = {k[0] for k in looks}
    if len(looks) >= 2:
        starts = sorted(min(v) for v in looks.values())
        if len(drones) >= 2 or starts[-1] - starts[0] >= min_gap_s:
            return "confirmed", len(looks), len(drones)
    if looks:
        return "candidate", len(looks), len(drones)
    return "noise", len(looks), len(drones)


def fuse(detections, eps_m=EPS_M, sigma_m=3.0):
    if not detections:
        return []
    from sklearn.cluster import DBSCAN
    X = np.array([d.xy for d in detections])
    labels = DBSCAN(eps=eps_m, min_samples=1).fit_predict(X)
    order = np.argsort(labels, kind="stable")
    cuts = np.flatnonzero(np.diff(labels[order])) + 1
    places = []
    for pid, idx in enumerate(np.split(order, cuts)):
        dets = [detections[i] for i in idx]
        w = np.full(len(dets), 1 / sigma_m ** 2)   # equal sigma in the sim; geo.position_sigma_m for real flights
        xy = (X[idx] * w[:, None]).sum(0) / w.sum()
        st, looks, drones = status_of(dets)
        truths = [d.truth for d in dets]
        places.append(Place(pid, xy, len(dets), looks, drones, min(d.t for d in dets), max(d.t for d in dets),
                            max(d.score for d in dets), st, max(set(truths), key=truths.count), list(map(int, idx))))
    return places


class Revisits:
    """on_step hook for sim.run_search: every interval, re-fuse and send the nearest drone to each new
    candidate. Nothing is followed: the drone flies to a fixed place, looks, and resumes its search."""

    def __init__(self, interval_s=30.0, max_tries=2, retry_after_s=300.0):
        self.interval, self.last, self.log = interval_s, -1e9, []
        self.max_tries, self.retry_after = max_tries, retry_after_s
        self.sent = []          # [xy, tries, last_t]

    def __call__(self, t, drones, shared):
        if t - self.last < self.interval:
            return
        self.last = t
        for p in fuse(shared.detections):
            if p.status != "candidate":
                continue
            prev = next((s for s in self.sent if np.hypot(*(p.xy - s[0])) < EPS_M), None)
            if prev is not None and (prev[1] >= self.max_tries or t - prev[2] < self.retry_after):
                continue
            d = min(drones, key=lambda d: np.hypot(*(d.xy - p.xy)))
            d.route.insert(0, p.xy.copy())
            d.pass_id += 1                    # the revisit is a new, independent look
            if prev is None:
                self.sent.append([p.xy.copy(), 1, t])
            else:
                prev[1] += 1; prev[2] = t
            self.log.append({"t": t, "drone": d.id, "xy": p.xy.round(1).tolist()})
