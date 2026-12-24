"""Calibrate the near-copy confirmation step (DECISIONS.md addition 2026-12-24, part B). Committed before it is run.

Positives: 500 images (167 WiSARD labelled frames, 167 MONET stand-in, 166 HIT-UAV train/valid/test; drawn with
numpy default_rng(0) from each sorted list), each against 5 altered versions of itself:
  resize to 80% and back (bilinear), JPEG quality 50, brightness x1.15, brightness x0.85 (clipped to 0-255),
  crop 2% from every side and resize back.
  -> 2,500 positive pairs. A positive is kept if it passes the confirmation test.
Negatives: every WiSARD-frame x MONET-image pair within 4 bits on the 8x8 dHash (the pairs behind the 3,064 WiSARD
frames removed in 6ef16fe; different countries and cameras, so none is a real copy). A frame still counts as a copy
if ANY of its pairs passes the test. Reported per pair and per frame.
Candidates: dhash16 (distance <= t) and hpcorr (r >= t), see aerial/near_copy.py. For each, t is the loosest value
that keeps at least 99% of the positives (the 1st percentile of positive scores, toward the passing side). The
candidate with the fewest negative frames left wins (ties: fewer negative pairs, then dhash16). If neither keeps 99%
of positives (impossible here by construction unless scores tie in a way that blocks it), the old rule stays.
Note: the positive keep rate is measured on the confirmation test alone, not requiring step 1 to pass as well; the
share of positives that pass step 1 is reported too.
-> results/next/b_nearcopy_calibration.json
"""
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aerial.build_next import ROOT
from aerial.near_copy import features, scores

OUT = Path(__file__).resolve().parents[1] / "results/next/b_nearcopy_calibration.json"


def coco_files(d):
    j = json.loads((d / "_annotations.coco.json").read_text())
    return sorted(d / i["file_name"] for i in j["images"])


def wisard_frames():
    out = []
    for f in sorted(p for p in (ROOT / "raw/wisard/thermal").iterdir() if p.is_dir()):
        out += sorted(i for i in f.iterdir() if i.suffix.lower() in (".jpg", ".jpeg", ".png") and i.with_suffix(".txt").exists())
    return out


def alter(im):
    w, h = im.size
    b = io.BytesIO(); im.save(b, "JPEG", quality=50); b.seek(0)
    a = np.asarray(im, float)
    cx, cy = round(0.02 * w), round(0.02 * h)
    return {
        "resize80": im.resize((round(0.8 * w), round(0.8 * h)), Image.Resampling.BILINEAR).resize((w, h), Image.Resampling.BILINEAR),
        "jpeg50": Image.open(b).convert("L"),
        "bright+15": Image.fromarray(np.clip(a * 1.15, 0, 255).astype(np.uint8)),
        "bright-15": Image.fromarray(np.clip(a * 0.85, 0, 255).astype(np.uint8)),
        "crop2": im.crop((cx, cy, w - cx, h - cy)).resize((w, h), Image.Resampling.BILINEAR),
    }


def main():
    rng = np.random.default_rng(0)
    wis = wisard_frames()
    mon = coco_files(ROOT / "coco/standin/standin_monet")
    hit = sorted(set(coco_files(ROOT / "coco/hituav_only/train") + coco_files(ROOT / "coco/hituav_only/valid")
                     + coco_files(ROOT / "coco/hituav_only/test_hituav_official")), key=str)
    pick = [(s, l[i]) for s, l, k in (("wisard", wis, 167), ("monet", mon, 167), ("hituav", hit, 166))
            for i in sorted(rng.choice(len(l), k, replace=False))]
    pos = []
    for src, p in pick:
        with Image.open(p) as im:
            g = im.convert("L")
        f0 = features(g)
        for kind, a in alter(g).items():
            pos.append({"src": src, "kind": kind, **scores(f0, features(a))})

    # negatives: all WiSARD x MONET pairs within 4 bits
    mf = [features(p) for p in mon]
    md8 = np.array([f["d8"] for f in mf], np.uint64)
    neg = []
    for p in wis:
        f = features(p)
        close = np.nonzero(np.bitwise_count(md8 ^ np.uint64(f["d8"])) <= 4)[0]
        for j in close:
            neg.append({"frame": str(p), **scores(f, mf[j])})
    frames = sorted({n["frame"] for n in neg})

    res = {"positives": len(pos), "positive_images": len(pick), "negative_pairs": len(neg), "negative_frames": len(frames),
           "positives_passing_step1": round(float(np.mean([s["d8"] <= 4 for s in pos])), 4), "candidates": {}}
    for m in ("dhash16", "hpcorr"):
        v = np.array([s[m] for s in pos])
        t = float(np.quantile(v, 0.99, method="higher")) if m == "dhash16" else float(np.quantile(v, 0.01, method="lower"))
        ok = (lambda x: x <= t) if m == "dhash16" else (lambda x: x >= t)
        keep = float(np.mean([ok(x) for x in v]))
        npairs = sum(ok(n[m]) for n in neg)
        nframes = len({n["frame"] for n in neg if ok(n[m])})
        by_kind = {k: round(float(np.mean([ok(s[m]) for s in pos if s["kind"] == k])), 4) for k in sorted({s["kind"] for s in pos})}
        by_src = {k: round(float(np.mean([ok(s[m]) for s in pos if s["src"] == k])), 4) for k in ("wisard", "monet", "hituav")}
        res["candidates"][m] = {"t": round(t, 4), "positives_kept": round(keep, 4), "positives_kept_by_alteration": by_kind,
                                "positives_kept_by_source": by_src, "negative_pairs_left": int(npairs),
                                "negative_frames_left": int(nframes)}
    ok_c = {m: c for m, c in res["candidates"].items() if c["positives_kept"] >= 0.99}
    if ok_c:
        best = min(ok_c, key=lambda m: (ok_c[m]["negative_frames_left"], ok_c[m]["negative_pairs_left"], m != "dhash16"))
        res["chosen"] = {"method": best, "t": ok_c[best]["t"]}
    else:
        res["chosen"] = None
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
