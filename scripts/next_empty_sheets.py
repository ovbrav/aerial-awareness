"""Review sheets for the WiSARD empty-label check (DECISIONS.md addition 2026-12-24, part A).

    python scripts/next_empty_sheets.py empty   -> results/next/a3_empty_sheets/<folder>.jpg   (20 empty-label frames)
    python scripts/next_empty_sheets.py boxed   -> results/next/a4_boxed_sheets/<site>.jpg    (20 frames with boxes)

Frames are picked evenly spaced (aerial.build_next.spaced) over the sorted frames, shown with a 1-99 percentile
contrast stretch so warm bodies stand out; boxed frames have their labelled boxes drawn in green.
"""
import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from aerial.build_next import ROOT, spaced, wisard_boxes, wisard_pool

W, H = 320, 256
def stretch(p):
    a = np.asarray(Image.open(p).convert("L"), float); lo, hi = np.percentile(a, (1, 99))
    return Image.fromarray(np.clip((a - lo) / max(hi - lo, 1) * 255, 0, 255).astype(np.uint8)).convert("RGB")

def sheet(frames, out, boxes=False):
    S = Image.new("RGB", (5 * W, 4 * H))
    for k, p in enumerate(frames):
        im = stretch(p); sx, sy = W / im.width, H / im.height
        im = im.resize((W, H)); d = ImageDraw.Draw(im)
        if boxes:
            with Image.open(p) as o: ow, oh = o.size
            for _, x, y, w, h in wisard_boxes(p, ow, oh):
                d.rectangle([x * sx - 2, y * sy - 2, (x + w) * sx + 2, (y + h) * sy + 2], outline=(0, 255, 0))
        d.text((3, 3), f"{k}", fill=(255, 255, 0)); S.paste(im, ((k % 5) * W, (k // 5) * H))
    S.save(out, quality=90)

mode = sys.argv[1]
pool = wisard_pool()
dst = Path(__file__).resolve().parents[1] / "results/next" / ("a3_empty_sheets" if mode == "empty" else "a4_boxed_sheets")
dst.mkdir(parents=True, exist_ok=True)
for site, folders in sorted(pool.items()):
    if mode == "empty":
        for f, fr in folders.items():
            e = [p for p in fr if not p.with_suffix(".txt").read_text().split()]
            if e: sheet([e[i] for i in spaced(len(e), 20)], dst / f"{f}.jpg")
    else:
        b = [p for f in sorted(folders) for p in folders[f] if p.with_suffix(".txt").read_text().split()]
        sheet([b[i] for i in spaced(len(b), 20)], dst / f"{site}.jpg", boxes=True)
print("done", dst)
