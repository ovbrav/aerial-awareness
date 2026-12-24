"""Do the 1280x1024 AIResQ thermal frames carry more detail than 640x512? Round trip: shrink by 2 (box), enlarge
back (bicubic), PSNR against the original. A frame stored 2x larger than its sensor loses little (high PSNR); a
native frame loses fine detail. Also: share of spectral energy above half the Nyquist frequency.
60 evenly spaced frames per group.  -> results/image_sizes_upscale_check.json"""
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

D = Path.home() / "datasets/aerial-awareness/coco/zeroshot/test_airesq"
REPO = Path(__file__).resolve().parents[1]


def cam(p, f):
    m = (f.getexif().get(0x0110) or "").strip("\x00 ")
    if not m:
        x = re.search(r'tiff:Model="([^"]+)"', p.read_bytes()[:200_000].decode("latin-1"))
        m = x.group(1) if x else "(none)"
    return m


groups = defaultdict(list)
for im in json.loads((D / "_annotations.coco.json").read_text())["images"]:
    p = D / im["file_name"]
    with Image.open(p) as f:
        groups[f"{cam(p, f)} {f.size[0]}x{f.size[1]}"].append(p)
out = {}
for g, ps in sorted(groups.items()):
    ps = sorted(ps)
    ps = [ps[i * len(ps) // 60] for i in range(min(60, len(ps)))]
    psnr, hf = [], []
    for p in ps:
        a = np.asarray(Image.open(p).convert("L"), dtype=np.float64)
        w, h = a.shape[1], a.shape[0]
        b = Image.fromarray(a.astype(np.uint8)).resize((w // 2, h // 2), Image.BOX).resize((w, h), Image.BICUBIC)
        mse = np.mean((a - np.asarray(b, dtype=np.float64)) ** 2)
        psnr.append(99.0 if mse == 0 else 10 * np.log10(255 ** 2 / mse))
        F = np.abs(np.fft.fftshift(np.fft.fft2(a - a.mean()))) ** 2
        cy, cx = h // 2, w // 2
        yy, xx = np.ogrid[:h, :w]
        r = np.maximum(np.abs(yy - cy) / (h / 2), np.abs(xx - cx) / (w / 2))
        hf.append(float(F[r > 0.5].sum() / F.sum()))
    out[g] = {"n_all": len(groups[g]), "n_checked": len(ps), "roundtrip_psnr_median": round(float(np.median(psnr)), 2),
              "high_freq_energy_share_median": round(float(np.median(hf)), 5)}
(REPO / "results/image_sizes_upscale_check.json").write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps(out, indent=1))
