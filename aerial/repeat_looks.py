"""How correlated are repeat looks at the same person? Measured from saved detections and labels only.

    python -m aerial.repeat_looks

For AIResQ and WiSARD test frames (tiles 320, hituav_only, frozen threshold 0.5732 = 0.1 false boxes/frame
on MONET), a labelled person counts as detected in a frame when a person box at or above the threshold has
IoU >= 0.5 with it (the matching used in aerial/sar_ops.py). People are linked across two frames of the same
sequence by box centre: the camera shift is the median offset of mutual-nearest label pairs, then labels are
paired by mutual nearest centre after removing that shift, kept when the residual distance is under
max(15 px, 1.5 x the box diagonal). No track ids exist in either set. For each time gap the linked pairs give
P(detected), P(both detected), the phi correlation and the latent (tetrachoric) correlation rho of a
Gaussian copula with those marginals, which is the rho of aerial/search/sim.py CorrelatedLooks. Intervals:
95% bootstrap over sequences (2,000 draws).

Time: AIResQ frames carry a capture time to the second (EXIF DateTime), so gaps are in seconds. WiSARD frames
carry only a frame number (the test set keeps every 5th frame) and no frame rate, so WiSARD gaps are reported
in source frames; turning them into seconds needs a frame rate the data does not give.
"""

from __future__ import annotations

import gzip
import json
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.stats import multivariate_normal, norm

from aerial.bootstrap import ROOT
from aerial.sar_ops import dji_meta, iou

REPO = Path(__file__).resolve().parents[1]
THR, IOU = 0.5732, 0.5


def load(dets_path):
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
        if x["image_id"] in imgs and x["category_id"] == pid and x["score"] >= THR:
            bx, by, bw, bh = x["bbox"]
            boxes[x["image_id"]].append((x["score"], [bx, by, bx + bw, by + bh]))
    return imgs, labels, boxes


def detected(labels, boxes):
    """Per label: matched by a box at the threshold (greedy by score, IoU >= 0.5, as sar_ops.score_frame)."""
    used = set()
    for _, b in sorted(boxes, key=lambda t: -t[0]):
        best, bj = 0.0, None
        for j, g in enumerate(labels):
            if j not in used and (o := iou(b, g)) > best:
                best, bj = o, j
        if best >= IOU:
            used.add(bj)
    return [j in used for j in range(len(labels))]


def centres(L):
    a = np.array(L, float)
    return np.c_[(a[:, 0] + a[:, 2]) / 2, (a[:, 1] + a[:, 3]) / 2], np.hypot(a[:, 2] - a[:, 0], a[:, 3] - a[:, 1])


def mutual_nn(A, B):
    D = np.linalg.norm(A[:, None] - B[None], axis=2)
    i2j, j2i = D.argmin(1), D.argmin(0)
    return [(i, int(i2j[i]), float(D[i, i2j[i]])) for i in range(len(A)) if j2i[i2j[i]] == i]


def link(L1, L2):
    if not L1 or not L2:
        return []
    c1, s1 = centres(L1)
    c2, s2 = centres(L2)
    m = mutual_nn(c1, c2)
    shift = np.median([c2[j] - c1[i] for i, j, _ in m], axis=0) if m else np.zeros(2)
    out = []
    for i, j, _ in mutual_nn(c1 + shift, c2):
        if np.linalg.norm(c1[i] + shift - c2[j]) < max(15.0, 1.5 * max(s1[i], s2[j])):
            out.append((i, j))
    return out


def latent_rho(p1, p2, p11):
    """rho of a bivariate normal with P(Z1<a)=p1, P(Z2<b)=p2 and P(both)=p11."""
    a, b = norm.ppf(p1), norm.ppf(p2)
    f = lambda r: multivariate_normal(mean=[0, 0], cov=[[1, r], [r, 1]]).cdf([a, b]) - p11  # noqa: E731
    lo, hi = f(-0.999), f(0.999)
    if p11 <= p1 * p2 * 0 + max(0.0, p1 + p2 - 1) + 1e-12 or lo > 0:
        return -1.0
    if hi < 0:
        return 1.0
    return float(brentq(f, -0.999, 0.999, xtol=1e-4))


def stats(pairs):
    d = np.array(pairs, float)
    if len(d) < 10:
        return None
    p1, p2, p11 = d[:, 0].mean(), d[:, 1].mean(), (d[:, 0] * d[:, 1]).mean()
    den = np.sqrt(p1 * (1 - p1) * p2 * (1 - p2))
    phi = float((p11 - p1 * p2) / den) if den > 0 else float("nan")
    rho = latent_rho(p1, p2, p11) if 0 < p1 < 1 and 0 < p2 < 1 else float("nan")
    return {"pairs": len(d), "p_detected": round(float((p1 + p2) / 2), 4), "p_both": round(float(p11), 4),
            "phi": round(phi, 4), "latent_rho": round(rho, 4)}


def summarize(by_seq, B=2000, seed=0):
    seqs = sorted(s for s in by_seq if by_seq[s])
    allp = [p for s in seqs for p in by_seq[s]]
    point = stats(allp)
    if point is None:
        return None
    rng = np.random.default_rng(seed)
    rhos, phis = [], []
    for _ in range(B):
        pick = rng.integers(0, len(seqs), len(seqs))
        st = stats([p for k in pick for p in by_seq[seqs[k]]])
        if st:
            rhos.append(st["latent_rho"]); phis.append(st["phi"])
    point["sequences"] = len(seqs)
    point["latent_rho_ci95"] = [round(float(np.nanquantile(rhos, q)), 3) for q in (0.025, 0.975)]
    point["phi_ci95"] = [round(float(np.nanquantile(phis, q)), 3) for q in (0.025, 0.975)]
    return point


def frames_airesq(imgs):
    """(sequence, capture time s, image id). Time: EXIF DateTime (to the second). A sequence is one camera's
    run of frames with no break over 120 s."""
    from PIL import Image

    raw = []
    for iid, im in imgs.items():
        path = ROOT / "raw/airesq/Benchmark/images" / im["file_name"].partition("__")[2]
        t = Image.open(path).getexif().get(306)
        if not t:
            continue
        raw.append((dji_meta(path)["model"], datetime.strptime(t, "%Y:%m:%d %H:%M:%S").timestamp(), iid))
    out, prev, k = [], {}, defaultdict(int)
    for cam, ts, iid in sorted(raw):
        if cam in prev and ts - prev[cam] > 120:
            k[cam] += 1
        prev[cam] = ts
        out.append((f"{cam}/{k[cam]}", ts, iid))
    return out


def frames_wisard(imgs):
    out = []
    for iid, im in imgs.items():
        rest = im["file_name"].partition("__")[2]
        seq = rest.split("__")[0]
        n = int(re.findall(r"(\d+)\.\w+$", rest)[0])
        out.append((seq, float(n), iid))
    return out


def measure(name, dets, frame_fn, gaps, tol, unit):
    imgs, labels, boxes = load(dets)
    det = {i: detected(labels[i], boxes[i]) for i in imgs}
    fr = defaultdict(list)
    for seq, t, iid in frame_fn(imgs):
        fr[seq].append((t, iid))
    res = {"frames": len(imgs), "sequences": len(fr), "unit": unit, "gaps": {}}
    for g in gaps:
        by_seq, linked, hand = defaultdict(list), 0, []
        for seq, F in fr.items():
            F.sort()
            ts = np.array([t for t, _ in F])
            for k, (t, i1) in enumerate(F):
                j = int(np.argmin(np.abs(ts - (t + g))))
                if j == k or abs(ts[j] - (t + g)) > tol * g:
                    continue
                i2 = F[j][1]
                for a, b in link(labels[i1], labels[i2]):
                    by_seq[seq].append((det[i1][a], det[i2][b]))
                    linked += 1
                    if len(hand) < 25 and (k * 7 + a) % 13 == 0:
                        hand.append({"seq": seq, "t1": t, "t2": float(ts[j]), "box1": labels[i1][a], "box2": labels[i2][b]})
        s = summarize(by_seq)
        res["gaps"][str(g)] = s if s else {"pairs": linked, "note": "too few linked pairs"}
        res["gaps"][str(g)]["sample_links_for_hand_check"] = hand
    return res


def main():
    out = {"doc": __doc__.replace("\n", " "), "threshold": THR}
    out["airesq"] = measure("airesq", REPO / "results/hituav_only/test_airesq-tile320.dets.json.gz", frames_airesq,
                            gaps=(1, 2, 5, 10, 30), tol=0.34, unit="seconds (DJI capture time)")
    out["wisard"] = measure("wisard", REPO / "results/hituav_only/test_wisard-tile320.dets.json.gz", frames_wisard,
                            gaps=(5, 25, 50, 150, 300), tol=0.01, unit="source frames (no frame rate in the data)")
    p = REPO / "results/search/repeat_look_correlation.json"
    p.write_text(json.dumps(out, indent=1) + "\n")
    for k in ("airesq", "wisard"):
        print(k, out[k]["frames"], out[k]["sequences"], out[k]["unit"])
        for g, s in out[k]["gaps"].items():
            print("  gap", g, {x: s.get(x) for x in ("pairs", "sequences", "p_detected", "phi", "latent_rho", "latent_rho_ci95")})


if __name__ == "__main__":
    main()
