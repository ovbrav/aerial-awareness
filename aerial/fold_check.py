"""Leak check for the HIT-UAV date folds: is anything shared between a fold's training images (train +
valid) and its test images? Checks exact file names, exact file contents (sha256), capture dates (the
dataset's own date_captured, matched through the file name), and near duplicates (64-bit DCT perceptual hash,
Hamming distance <= 6). Also gives per-fold image and person counts.

    python -m aerial.fold_check --out results/folds/fold_leak_check.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.fft import dctn

from aerial.bootstrap import ROOT, hit_dates

FOLDS = ROOT / "coco/hituav_dates"
NEAR = 6


def phash(path: Path) -> int:
    g = np.asarray(Image.open(path).convert("L").resize((32, 32), Image.LANCZOS), dtype=np.float64)
    low = dctn(g, norm="ortho")[:8, :8].ravel()
    bits = low > np.median(low[1:])
    return int("".join("1" if b else "0" for b in bits), 2)


def split_info(d: Path) -> dict:
    ann = json.loads((d / "_annotations.coco.json").read_text())
    person = {c["id"] for c in ann["categories"] if c["name"] == "person"}
    files = [im["file_name"] for im in ann["images"]]
    return {
        "dir": d,
        "files": files,
        "people": sum(a["category_id"] in person for a in ann["annotations"]),
        "images_with_people": len({a["image_id"] for a in ann["annotations"] if a["category_id"] in person}),
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("results/folds/fold_leak_check.json"))
    a = ap.parse_args(argv)
    dates = hit_dates()
    cache: dict[Path, tuple[str, int]] = {}

    def hashes(d: Path, f: str):
        p = d / f
        if p not in cache:
            cache[p] = (hashlib.sha256(p.read_bytes()).hexdigest(), phash(p))
        return cache[p]

    out = {"near_duplicate_rule": f"64-bit DCT pHash, Hamming <= {NEAR}", "folds": {}}
    for fold in ("A", "B", "C"):
        base = FOLDS / f"fold{fold}"
        test = split_info(base / f"fold{fold}_test")
        train = [split_info(base / s) for s in ("train", "valid")]
        tr_files = [(t["dir"], f) for t in train for f in t["files"]]
        te_files = [(test["dir"], f) for f in test["files"]]
        name = lambda f: f.split("__", 1)[1]  # noqa: E731
        tr_dates = {dates.get(name(f)) for _, f in tr_files}
        te_dates = {dates.get(name(f)) for _, f in te_files}
        tr_h = [hashes(d, f) for d, f in tr_files]
        te_h = [hashes(d, f) for d, f in te_files]
        tr_ph = np.array([h[1] for h in tr_h], dtype=np.uint64)
        near = []
        for (d, f), (_, ph) in zip(te_files, te_h, strict=True):
            dist = np.array([bin(int(x)).count("1") for x in np.bitwise_xor(tr_ph, np.uint64(ph))])
            j = int(dist.argmin())
            if dist[j] <= NEAR:
                near.append({"test": f, "train": tr_files[j][1], "hamming": int(dist[j])})
        out["folds"][fold] = {
            "train_images": len(tr_files),
            "test_images": len(te_files),
            "train_people": sum(t["people"] for t in train),
            "test_people": test["people"],
            "test_images_with_people": test["images_with_people"],
            "train_dates": sorted(str(x) for x in tr_dates),
            "test_dates": sorted(str(x) for x in te_dates),
            "shared_file_names": sorted({f for _, f in te_files} & {f for _, f in tr_files}),
            "shared_file_contents": len({h[0] for h in te_h} & {h[0] for h in tr_h}),
            "shared_dates": sorted(str(x) for x in te_dates & tr_dates),
            "images_without_date": sum(dates.get(name(f)) is None for _, f in tr_files + te_files),
            "near_duplicates": len(near),
            "near_duplicate_pairs": near[:50],
        }
        f_ = out["folds"][fold]
        print(fold, {k: f_[k] for k in ("train_images", "test_images", "test_people", "shared_dates", "shared_file_contents", "near_duplicates")}, flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
