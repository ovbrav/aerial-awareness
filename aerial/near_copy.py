"""Near-copy test, two steps (DECISIONS.md addition 2026-12-24, part B). Used for the training sets and, later, for POP.

Step 1 (unchanged, build_core.py): 8x8 dHash, Hamming distance <= 4 bits.
Step 2 (confirmation): a pair found by step 1 counts as a copy only if it also passes the confirmation test that
scripts/next_nearcopy_calib.py picked (written to results/next/b_nearcopy_calibration.json). The candidates are:

  dhash16  16x16 dHash (same construction as build_core.dhash at size 16, 256 bits); pass if distance <= t.
  hpcorr   64x64 grey thumbnail (bilinear), minus its Gaussian blur (sigma 3 px), Pearson correlation of the two
           high-pass thumbnails; pass if r >= t.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

CALIB = Path(__file__).resolve().parents[1] / "results/next/b_nearcopy_calibration.json"


def _grey(img) -> Image.Image:
    if isinstance(img, (str, Path)):
        with Image.open(img) as im:
            return im.convert("L")
    return img.convert("L")


def dhash_bits(img, size: int) -> np.ndarray:
    small = _grey(img).resize((size + 1, size), Image.Resampling.BILINEAR)
    px = np.asarray(small, dtype=np.int16)
    return (px[:, 1:] > px[:, :-1]).flatten()


def dhash8(img) -> int:
    return int(np.packbits(dhash_bits(img, 8)).view(">u8")[0])


def hp_thumb(img) -> np.ndarray:
    t = _grey(img).resize((64, 64), Image.Resampling.BILINEAR)
    a = np.asarray(t, float) - np.asarray(t.filter(ImageFilter.GaussianBlur(3)), float)
    a = a - a.mean()
    n = np.linalg.norm(a)
    return (a / n).ravel() if n > 0 else a.ravel()


def features(img) -> dict:
    g = _grey(img)
    return {"d8": dhash8(g), "d16": dhash_bits(g, 16), "hp": hp_thumb(g)}


def scores(fa: dict, fb: dict) -> dict:
    return {"d8": bin(fa["d8"] ^ fb["d8"]).count("1"), "dhash16": int((fa["d16"] != fb["d16"]).sum()),
            "hpcorr": float(fa["hp"] @ fb["hp"])}


def confirm_rule() -> dict | None:
    """The chosen confirmation test, or None if the calibration kept the old rule (step 1 only)."""
    if not CALIB.exists():
        raise SystemExit(f"{CALIB} missing: run scripts/next_nearcopy_calib.py first")
    return json.loads(CALIB.read_text())["chosen"]


def passes(s: dict, rule: dict | None) -> bool:
    if s["d8"] > 4:
        return False
    if rule is None:
        return True
    return s[rule["method"]] <= rule["t"] if rule["method"] == "dhash16" else s[rule["method"]] >= rule["t"]
