"""One 4x4 sheet of augmented training samples per run type, for review before training (no POP).

    python scripts/next_sheets.py      -> results/next/sheet_<run>.jpg

Uses rfdetr 1.13.1's own training transform with the run settings (896 px, multi-scale off, scale jitter
on, default augmentation = horizontal flip only), on 16 images drawn with numpy default_rng(0), so the
sheet shows what the model is fed. Boxes: green = person, grey = other classes. Images are undone from
the ImageNet normalisation for display only.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from rfdetr.datasets.coco import CocoDetection, make_coco_transforms

ROOT = Path(os.environ.get("AA_DATA", Path.home() / "datasets/aerial-awareness"))
OUT = Path(__file__).resolve().parents[1] / "results/next"
MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
CELL = 320


def main():
    torch.manual_seed(0)
    tf = make_coco_transforms("train", 896, multi_scale=False, expanded_scales=True, scale_jitter=True, aug_config=None)
    OUT.mkdir(parents=True, exist_ok=True)
    for run in ("next_new", "next_ctrl", "next_ablA", "next_ablB"):
        d = ROOT / "coco" / run / "train"
        ds = CocoDetection(d, d / "_annotations.coco.json", tf)
        pick = np.random.default_rng(0).choice(len(ds), 16, replace=False)
        sheet = Image.new("RGB", (4 * CELL, 4 * CELL), (0, 0, 0))
        for k, i in enumerate(pick):
            img, tgt = ds[int(i)]
            arr = img.permute(1, 2, 0).numpy() * STD + MEAN
            h, w = arr.shape[:2]
            im = Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8))
            dr = ImageDraw.Draw(im)
            for (cx, cy, bw, bh), lab in zip(tgt["boxes"].tolist(), tgt["labels"].tolist()):
                x0, y0, x1, y1 = (cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h
                dr.rectangle([x0, y0, x1, y1], outline=(0, 255, 0) if lab == 0 else (150, 150, 150), width=2)
            name = ds.coco.imgs[ds.ids[int(i)]]["file_name"]
            dr.text((4, 4), name[:48], fill=(255, 255, 0))
            im.thumbnail((CELL, CELL))
            sheet.paste(im, ((k % 4) * CELL, (k // 4) * CELL))
        sheet.save(OUT / f"sheet_{run}.jpg", quality=88)
        print(run, len(ds), "->", OUT / f"sheet_{run}.jpg")


if __name__ == "__main__":
    main()
