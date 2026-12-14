"""'Find the person' vertical clip (1080x1920, 12 s) from one HIT-UAV test frame.

    python scripts/make_find_person.py   # -> docs/find_person_raw.mp4 (encode with ffmpeg)

Frame choice rule (not cherry-picked by eye): HIT-UAV official test frames with exactly one person,
that person at most 16 px tall, the HIT-UAV-only model finding it (score >= 0.5, IoU >= 0.5) and
no other person detections >= 0.5. Three frames qualify; this is the busiest scene of the three.
The zoom uses nearest-neighbour upscaling so the real pixels stay visible, and the confidence shown
is the model's own score from results/hituav_only/test_hituav_official.dets.json.gz.
"""
import gzip
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

REPO = Path(__file__).resolve().parents[1]
DETS = REPO / "results/hituav_only/test_hituav_official.dets.json.gz"
FILE = "hituav__1_120_30_0_05960.jpg"
HN, MENLO = "/System/Library/Fonts/HelveticaNeue.ttc", "/System/Library/Fonts/Menlo.ttc"
GOLD, WHITE, GRAY = (255, 193, 77), (255, 255, 255), (140, 140, 140)
W, H, FPS, SECS = 1080, 1920, 30, 12
VX, VY, VW, VH = 0, 290, 1080, 864          # footage window
ZMAX = 8.0


def font(n, idx=0, path=HN):
    return ImageFont.truetype(path, n, index=idx)


def ease(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def iou(a, b):
    iw = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    ih = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    i = iw * ih
    return i / (a[2] * a[3] + b[2] * b[3] - i + 1e-9)


d = json.load(gzip.open(DETS))
gt = json.load(open(d["gt"]))
img_meta = next(i for i in gt["images"] if i["file_name"] == FILE)
G = [a["bbox"] for a in gt["annotations"] if a["image_id"] == img_meta["id"] and a["category_id"] == 0]
P = [x for x in d["dets"] if x["image_id"] == img_meta["id"] and x["category_id"] == 0 and x["score"] >= 0.5]
assert len(G) == 1 and len(P) == 1 and iou(G[0], P[0]["bbox"]) >= 0.5
BOX, SCORE = G[0], P[0]["score"]
SRC = np.array(Image.open(Path(d["gt"]).parent / FILE).convert("L"))
SH, SW = SRC.shape
CX, CY = BOX[0] + BOX[2] / 2, BOX[1] + BOX[3] / 2
PX_TALL = int(round(BOX[3]))
ALT = FILE.split("_")[3]          # hituav__{time}_{altitude}_{angle}_...

# pixels of the person that stand out from their surroundings -> particles
x0, y0, x1, y1 = int(BOX[0]), int(BOX[1]), int(np.ceil(BOX[0] + BOX[2])), int(np.ceil(BOX[1] + BOX[3]))
patch = SRC[y0:y1, x0:x1].astype(np.float32)
ring = SRC[max(0, y0 - 6):y1 + 6, max(0, x0 - 6):x1 + 6].astype(np.float32)
dev = np.abs(patch - np.median(ring))
PTS = [(x0 + i + 0.5, y0 + j + 0.5, float(dev[j, i] / (dev.max() + 1e-6)))
       for j in range(patch.shape[0]) for i in range(patch.shape[1]) if dev[j, i] > 0.35 * dev.max()]
rng = np.random.default_rng(3)
START = [(rng.uniform(-1, 1) * 300, rng.uniform(-1, 1) * 300) for _ in PTS]


def zoom_at(t):
    if t < 3.0:
        return 1.0
    if t < 9.0:
        return 1 + (ZMAX - 1) * ease((t - 3.0) / 2.5)
    return 1 + (ZMAX - 1) * (1 - ease((t - 9.0) / 1.0))


def crop(z):
    cw, ch = SW / z, SH / z
    ox = min(max(CX - cw / 2, 0), SW - cw)
    oy = min(max(CY - ch / 2, 0), SH - ch)
    return ox, oy, cw, ch


def to_screen(px, py, c):
    ox, oy, cw, ch = c
    return VX + (px - ox) * VW / cw, VY + (py - oy) * VH / ch


def footage(z):
    ox, oy, cw, ch = crop(z)
    if z < 1.01:
        return cv2.resize(SRC, (VW, VH), interpolation=cv2.INTER_CUBIC), (ox, oy, cw, ch)
    # sample with nearest neighbour so the real pixels show as squares
    xs = np.clip((ox + (np.arange(VW) + 0.5) * cw / VW).astype(int), 0, SW - 1)
    ys = np.clip((oy + (np.arange(VH) + 0.5) * ch / VH).astype(int), 0, SH - 1)
    return SRC[ys][:, xs], (ox, oy, cw, ch)


def text_block(dr, lines, y, size, a, idx=1, gap=None):
    gap = gap or int(size * 1.08)
    for j, line in enumerate(lines):
        aj = ease((a - 0.15 * j) / 0.6) if a < 5 else 1.0
        dr.text((60, y + j * gap + int(24 * (1 - aj))), line, font=font(size, idx), fill=(int(255 * aj),) * 3)


def frame(k):
    t = k / FPS
    z = zoom_at(t)
    foot, c = footage(z)
    fade = ease(t / 0.4)
    canvas = np.zeros((H, W, 3), np.uint8)
    dim = 1.0 if t < 3.0 else 1 - 0.45 * ease((t - 3.0) / 0.6) * (1 - ease((t - 9.0) / 1.0))
    canvas[VY:VY + VH, VX:VX + VW] = (foot[..., None] * fade * dim).astype(np.uint8)
    img = Image.fromarray(canvas)
    glow = Image.new("RGB", (W, H), (0, 0, 0))
    d, g = ImageDraw.Draw(img), ImageDraw.Draw(glow)

    # header
    d.text((60, 140), "THERMAL SEARCH", font=font(28, 10), fill=(235, 235, 235))
    d.rectangle([952, 122, 1020, 182], fill=WHITE)
    d.text((966, 134), "IR", font=font(32, 1), fill=(0, 0, 0))
    lock = "TEST: HIT-UAV TEST SPLIT  ·  NOT IN TRAINING  ·  " + ALT + " M UP"
    d.text((60, 200), lock, font=font(24, 10), fill=GRAY)

    # scan line 2.5-3.0 s; the ring locks when it passes the person
    sx, sy = to_screen(CX, CY, c)
    scan = (t - 2.5) / 0.5
    found = t >= 2.5 and VY + scan * VH >= sy or t >= 3.0
    if 0 <= scan <= 1:
        ly = int(VY + ease(scan) * VH)
        d.line([(0, ly), (W, ly)], fill=GOLD, width=3)
        g.line([(0, ly), (W, ly)], fill=GOLD, width=12)

    if found:
        lt = t - (2.5 + 0.5 * (sy - VY) / VH)
        bh = BOX[3] * VH / c[3]
        r = max(bh * 0.85, 34) + 14 * (1 - ease(lt / 0.35))
        col = GOLD
        d.ellipse([sx - r, sy - r, sx + r, sy + r], outline=col, width=3)
        g.ellipse([sx - r, sy - r, sx + r, sy + r], outline=col, width=10)
        pr = r + 60 * ((t * 0.8) % 1.0)
        pa = 1 - ((t * 0.8) % 1.0)
        d.ellipse([sx - pr, sy - pr, sx + pr, sy + pr], outline=tuple(int(v * pa * 0.6) for v in col), width=2)
        # particles gather onto the person's pixels once zoomed in
        pa2 = ease((t - 5.6) / 1.2) * (1 - ease((t - 9.0) / 0.6))
        if pa2 > 0:
            for (px, py, s), (dx, dy) in zip(PTS, START):
                qx, qy = to_screen(px, py, c)
                qx, qy = qx + dx * (1 - pa2), qy + dy * (1 - pa2)
                rr = 2 + 4 * s
                cc = tuple(int(v * (0.5 + 0.5 * s) * pa2) for v in GOLD)
                d.ellipse([qx - rr, qy - rr, qx + rr, qy + rr], fill=cc)
                g.ellipse([qx - rr * 2, qy - rr * 2, qx + rr * 2, qy + rr * 2], fill=cc)
        # labels next to the ring
        la = ease((t - 3.2) / 0.5) * (1 - ease((t - 9.0) / 0.5)) if t < 9.5 else ease((t - 10.0) / 0.5)
        if la > 0:
            tx = min(sx + r + 24, W - 330)
            ty = sy - 40 if sx + r + 24 < W - 330 else sy + r + 16
            d.text((tx, ty), "ID 01", font=font(30, 1), fill=tuple(int(v * la) for v in GOLD))
            d.text((tx, ty + 40), f"CONFIDENCE {SCORE:.2f}", font=font(26, 0, MENLO), fill=tuple(int(v * la) for v in WHITE))
        # height bracket while zoomed
        ba = ease((t - 4.6) / 0.6) * (1 - ease((t - 9.0) / 0.4))
        if ba > 0:
            _, top = to_screen(CX, BOX[1], c)
            _, bot = to_screen(CX, BOX[1] + BOX[3], c)
            bx = sx - r - 40
            cb = tuple(int(v * ba) for v in WHITE)
            d.line([(bx, top), (bx, bot)], fill=cb, width=3)
            d.line([(bx - 10, top), (bx + 10, top)], fill=cb, width=3)
            d.line([(bx - 10, bot), (bx + 10, bot)], fill=cb, width=3)
            d.text((bx - 190, (top + bot) / 2 - 18), f"{PX_TALL} PX TALL", font=font(30, 1), fill=cb)

    # pixel grid hint at full zoom
    # headline area
    HY = VY + VH + 60
    if t < 2.5:
        d.text((60, HY), "THERE'S A PERSON IN THIS IMAGE.", font=font(30, 10), fill=tuple(int(v * ease(t / 0.5)) for v in WHITE))
        text_block(d, ["Find them."], HY + 60, 110, t / 0.6 * 1.0 + 0.0)
        bw = int((W - 120) * (1 - t / 2.5))
        d.rectangle([60, HY + 210, 60 + bw, HY + 216], fill=GOLD)
    elif t < 9.0:
        a = ease((t - 2.9) / 0.5)
        d.text((60, HY), "THE AI FOUND THEM.", font=font(30, 10), fill=tuple(int(v * a) for v in GOLD))
        text_block(d, [f"{PX_TALL} pixels tall,", f"from {ALT} m up."], HY + 60, 96, (t - 3.0) / 0.6 * 1.0)
    else:
        text_block(d, ["My open-source AI", "finds people", "from drones."], HY, 92, (t - 9.4) / 0.6)
        sa = ease((t - 10.4) / 0.6)
        d.text((60, HY + 320), "IT STILL MISSES SOME. RESULTS IN THE REPO.", font=font(26, 10), fill=tuple(int(v * sa) for v in GRAY))
    d.text((60, H - 350), "FOOTAGE: HIT-UAV, SUO ET AL. 2023, CC BY 4.0", font=font(24, 10), fill=(90, 90, 90))

    glow = glow.filter(ImageFilter.GaussianBlur(12))
    out = np.clip(np.array(img, np.int16) + (np.array(glow, np.int16) * 0.8).astype(np.int16), 0, 255).astype(np.uint8)
    return out


def main():
    vw = cv2.VideoWriter(str(REPO / "docs/find_person_raw.mp4"), cv2.VideoWriter_fourcc(*"avc1"), FPS, (W, H))
    for k in range(FPS * SECS):
        out = frame(k)
        vw.write(cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
        if k in (45, 84, 230, 340):
            Image.fromarray(out).resize((540, 960)).save(f"/private/tmp/claude-501/s/148034468530/scratchpad/fp_{k}.jpg")
    vw.release()
    print(FILE, BOX, round(SCORE, 3), len(PTS))


if __name__ == "__main__":
    main()
