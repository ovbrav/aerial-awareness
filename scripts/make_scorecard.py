"""Scorecard video + PNG: one detector recipe (RF-DETR Large fine-tuned on HIT-UAV only), four tests.

    python scripts/make_scorecard.py      # -> docs/scorecard.mp4 (raw, encode with ffmpeg) and docs/scorecard.png

Every number is read from results/*.bootstrap.json (95 % intervals from resampling whole flights or
capture days), full-frame inference, person AP50 at IoU 0.5.
"""
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parents[1]
RES, OUT = REPO / "results", REPO / "docs"
HN, MENLO = "/System/Library/Fonts/HelveticaNeue.ttc", "/System/Library/Fonts/Menlo.ttc"
GOLD, WHITE, GRAY, DIM = (255, 193, 77), (255, 255, 255), (140, 140, 140), (60, 60, 60)
W = H = 1080
FPS, SECS = 30, 20


def font(n, idx=0, path=HN):
    return ImageFont.truetype(path, n, index=idx)


def ease(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def load(p):
    r = json.loads((RES / p).read_text())
    return r["mAP50"], r["mAP50_ci95"], r.get("clusters"), r.get("images")


TESTS = [  # (file, line 1, line 2, appear time s)
    ("hituav_only/test_hituav_official.bootstrap.json", "HIT-UAV SPLIT", "SHARES FLIGHTS", 2.0),
    ("folds/pooled.bootstrap.json", "WHOLE DAYS", "HELD OUT", 5.0),
    ("hituav_only/test_airesq.bootstrap.json", "AIRESQ", "REAL SAR", 8.0),
    ("hituav_only/test_wisard.bootstrap.json", "WISARD", "FOREST, NIGHT", 11.0),
]
DATA = [(*load(f), a, b, t) for f, a, b, t in TESTS]
X = [260, 460, 660, 860]
Y0, Y1 = 870, 370          # y for AP 0 and AP 1


def y_of(v):
    return Y0 - (Y0 - Y1) * v


def frame(t, still=False):
    img = Image.new("RGB", (W, H), (0, 0, 0))
    d = ImageDraw.Draw(img)
    a = 1.0 if still else ease(t / 0.8)
    # headline (swaps at 14 s with a gold scan line)
    swap = 1.0 if still else ease((t - 14.0) / 0.4)
    h1 = ("Same model.", "Four tests.")
    h2 = ("Strong on its home data.", "Not yet in the wild.")
    if swap < 1:
        for j, line in enumerate(h1):
            d.text((70, 80 + j * 82), line, font=font(74, 1), fill=tuple(int(c * a) for c in WHITE))
    if swap > 0:
        layer = Image.new("RGB", (W, 240), (0, 0, 0)); ld = ImageDraw.Draw(layer)
        for j, line in enumerate(h2):
            ld.text((70, 80 + j * 82), line, font=font(66, 1), fill=WHITE)
        cut = int(240 * swap)
        img.paste(layer.crop((0, 0, W, cut)), (0, 0))
        if swap < 1:
            d.line([(0, cut), (W, cut)], fill=GOLD, width=3)
    # axis
    d.line([(150, Y1 - 20), (150, Y0)], fill=DIM, width=2)
    for v in (0.0, 0.25, 0.5, 0.75, 1.0):
        d.line([(150, y_of(v)), (940, y_of(v))], fill=(22, 22, 22), width=2)
        d.text((80, y_of(v) - 14), f"{v:.2f}", font=font(24, 0, MENLO), fill=GRAY)
    d.text((70, Y1 - 112), "PERSON AP50 (IOU 0.5)", font=font(24, 10), fill=GRAY)
    # published band for AIResQ (other-dataset training, AIResQ paper)
    pa = 1.0 if still else ease((t - 8.4) / 0.6)
    if pa > 0:
        band = Image.new("RGB", (W, H), (0, 0, 0)); bd = ImageDraw.Draw(band)
        bd.rectangle([X[2] - 60, y_of(0.38), X[2] + 60, y_of(0.02)], fill=(46, 46, 46))
        img = Image.fromarray(np.maximum(np.array(img), (np.array(band) * pa).astype(np.uint8)))
        d = ImageDraw.Draw(img)
        d.line([(X[2] - 60, y_of(0.55)), (X[2] + 60, y_of(0.55))], fill=tuple(int(c * pa) for c in GRAY), width=2)
        d.text((X[2] + 66, y_of(0.55) - 24), "trained on", font=font(19), fill=tuple(int(c * pa) for c in GRAY))
        d.text((X[2] + 66, y_of(0.55) - 2), "AIResQ: 0.55", font=font(19), fill=tuple(int(c * pa) for c in GRAY))
        d.text((X[2] + 66, y_of(0.20) - 12), "published,", font=font(19), fill=tuple(int(c * pa) for c in GRAY))
        d.text((X[2] + 66, y_of(0.20) + 10), "other data", font=font(19), fill=tuple(int(c * pa) for c in GRAY))
    # dots, whiskers, connecting line
    shown = [i for i, (*_r, t0) in enumerate(DATA) if still or t >= t0]
    for i in shown[1:]:
        p = 1.0 if still else ease((t - DATA[i][6]) / 0.5)
        x0, y0v = X[i - 1], y_of(DATA[i - 1][0])
        x1, y1v = X[i], y_of(DATA[i][0])
        d.line([(x0, y0v), (x0 + (x1 - x0) * p, y0v + (y1v - y0v) * p)], fill=(120, 95, 40), width=2)
    for i in shown:
        v, (lo, hi), n_cl, n_im, l1, l2, t0 = DATA[i]
        p = 1.0 if still else ease((t - t0) / 0.5)
        yy = y_of(v) - 60 * (1 - p)
        col = tuple(int(c * p) for c in GOLD)
        d.line([(X[i], y_of(lo)), (X[i], y_of(hi))], fill=col, width=3)
        for yv in (lo, hi):
            d.line([(X[i] - 14, y_of(yv)), (X[i] + 14, y_of(yv))], fill=col, width=3)
        d.ellipse([X[i] - 13, yy - 13, X[i] + 13, yy + 13], fill=col)
        d.text(((X[i] - 195, y_of(v) - 30) if i == 2 else (X[i] - 52, y_of(hi) - 70)), f"{v:.2f}", font=font(46, 0, MENLO), fill=tuple(int(c * p) for c in WHITE))
        d.text((X[i] - 70, Y0 + 26), l1, font=font(21, 10), fill=tuple(int(c * p) for c in (220, 220, 220)))
        d.text((X[i] - 70, Y0 + 56), l2, font=font(21, 10), fill=tuple(int(c * p) for c in GRAY))
    # footer
    fa = 1.0 if still else ease((t - 15.0) / 0.8)
    fc = tuple(int(c * fa) for c in GRAY)
    d.text((70, H - 96), "BARS: 95% BOOTSTRAP INTERVAL, RESAMPLING WHOLE FLIGHTS OR DAYS", font=font(19, 10), fill=fc)
    d.text((70, H - 70), "RF-DETR LARGE, FINE-TUNED ON HIT-UAV ONLY. FULL-FRAME INFERENCE.", font=font(19, 10), fill=fc)
    d.text((70, H - 44), "TEST ONLY: AIRESQ, WISARD.  ZHANG & SU REPORT 0.937 ON THE HIT-UAV SPLIT.", font=font(19, 10), fill=fc)
    return img


def main():
    vw = cv2.VideoWriter(str(OUT / "scorecard_raw.mp4"), cv2.VideoWriter_fourcc(*"avc1"), FPS, (W, H))
    for k in range(FPS * SECS):
        vw.write(cv2.cvtColor(np.array(frame(k / FPS)), cv2.COLOR_RGB2BGR))
    vw.release()
    still = frame(99, still=True).resize((2160, 2160), Image.LANCZOS)
    still.save(OUT / "scorecard.png")
    print([(round(v, 3), ci) for v, ci, *_ in DATA])


if __name__ == "__main__":
    main()
