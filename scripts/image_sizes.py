"""Real pixel sizes of the test images, against the width/height in their COCO files (CPU, files only).

For each split: the size PIL opens (what evaluate.py's tiler gets: it uses Image.open(...).size, with no EXIF
rotation applied), the EXIF orientation tag, the size after an EXIF rotation would be applied, the camera model
(EXIF Model, else XMP tiff:Model), the 320 px tile count from evaluate.tiles(w, h, 320), and any mismatch with
the annotation file.  -> results/image_sizes.json

  python scripts/image_sizes.py
"""
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

from aerial.evaluate import tiles

ROOT = Path.home() / "datasets/aerial-awareness"
REPO = Path(__file__).resolve().parents[1]
SPLITS = {"airesq": ROOT / "coco/zeroshot/test_airesq", "monet": ROOT / "coco/standin/standin_monet",
          "hituav_official": ROOT / "coco/hituav_only/test_hituav_official"}


def camera(path: Path, img: Image.Image) -> str:
    m = (img.getexif().get(0x0110) or "").strip("\x00 ")
    if not m:
        head = path.read_bytes()[:200_000].decode("latin-1")
        x = re.search(r'tiff:Model="([^"]+)"', head) or re.search(r"<tiff:Model>([^<]+)<", head)
        m = x.group(1) if x else ""
    return m or "(none)"


def survey(images, base: Path):
    by_cam = defaultdict(Counter)
    mism, orient, rot_size, ntiles = [], Counter(), Counter(), Counter()
    for im in images:
        p = base / im["file_name"]
        with Image.open(p) as f:
            w, h = f.size
            o = f.getexif().get(0x0112, 1)
            cam = camera(p, f)
        orient[o] += 1
        rw, rh = (h, w) if o in (5, 6, 7, 8) else (w, h)
        rot_size[f"{rw}x{rh}"] += 1
        by_cam[cam][f"{w}x{h}"] += 1
        ntiles[len(tiles(w, h, 320))] += 1
        if (im.get("width"), im.get("height")) != (w, h):
            mism.append({"file": im["file_name"], "coco": [im.get("width"), im.get("height")], "file_size": [w, h]})
    return {"images": len(images), "sizes_by_camera": {k: dict(v) for k, v in sorted(by_cam.items())},
            "exif_orientation": dict(orient), "size_if_exif_rotation_applied": dict(rot_size),
            "tiles320_per_image": dict(ntiles), "coco_mismatch": len(mism), "coco_mismatch_examples": mism[:20]}


out = {}
for name, d in SPLITS.items():
    coco = json.loads((d / "_annotations.coco.json").read_text())
    out[name] = survey(coco["images"], d)
    out[name]["files_on_disk"] = sum(1 for p in d.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".tif", ".tiff"))
# WiSARD: every thermal (IR) frame in the raw download, no annotation file to compare with
wis = [p for p in (ROOT / "raw/wisard").rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".tif", ".tiff")
       and "IR" in str(p.relative_to(ROOT / "raw/wisard"))]
c = Counter()
for p in wis:
    with Image.open(p) as f:
        c[f"{f.size[0]}x{f.size[1]}"] += 1
out["wisard_ir_raw"] = {"images": len(wis), "sizes": dict(c), "tiles320_per_image": {s: len(tiles(*map(int, s.split("x")), 320)) for s in c}}
(REPO / "results/image_sizes.json").write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps({k: {kk: v[kk] for kk in v if kk != "coco_mismatch_examples"} for k, v in out.items()}, indent=1))
