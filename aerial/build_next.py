"""Training sets for the rescue model experiment (DECISIONS.md, 2026-12-24 section). No POP, no AIResQ,
MONET, BIRDSAI or simulated images in any training set.

    python -m aerial.build_next            # writes coco/next_{new,ctrl,ablA,ablB}/{train,valid} + stats.json
    python -m aerial.build_next --dry-run  # counts only, writes nothing under coco/

Every epoch has 8,116 images:

    next_new   HIT-UAV official train (2,029) x 2  + 4,058 WiSARD (all labelled sites)
    next_ctrl  HIT-UAV official train x 4
    next_ablA  HIT-UAV official train x 2           + 4,058 RGBTDronePerson (thermal train split)
    next_ablB  HIT-UAV official train x 2           + 4,058 WiSARD from Airfield, Baker and Carnation only

Fixed here before anything is computed (the rules leave these open):

  * HIT-UAV: coco/hituav_only/train exactly as used for hituav_only (2,029 images, its 9 classes). Each
    repeat is a separate image entry with its own link name (..._r0, _r1, ...), same file and labels.
    Validation for every run: coco/hituav_only/valid (290 images). It does not pick the weights:
    the model that counts is last_ema.pth after the last epoch.
  * WiSARD empty labels: in the folders in DROP_EMPTY only frames with boxes are used (DECISIONS.md addition
    2026-12-24, part A).
  * WiSARD: raw/wisard/thermal. Site = second part of the folder name (200704_Baker_FLIR_IR_1 -> Baker).
    A frame is labelled when its .txt exists; an empty .txt is an image with no person. Folders without
    any .txt are not labelled flight folders and are never used (Hannegan has none, so it is not a site).
    Sites are taken in alphabetical order. 4,058 is split equally between sites (the remainder goes
    one each to the first sites), then equally between the site's labelled folders (folders sorted by
    name, remainder to the first folders). A folder with fewer frames than its share gives all of them
    and the site's other folders share the shortfall equally, repeated until it is placed. Inside a
    folder the frames are sorted by file name (= time order) and picked evenly spaced:
    index i * n // k for i = 0 .. k-1. YOLO class 0 -> person; boxes converted with the image's own size.
  * RGBTDronePerson: thermal train split (raw/rgbtdroneperson/train/thermal + train_thermal.json).
    Images sorted by file name, 4,058 picked evenly spaced as above. person and rider -> person;
    crowd and uncertain boxes are greyed out (value 114) as ignore regions, the way build_core.py
    treats ignore regions, so they are neither positives nor background. Greyed copies go to
    coco/_masked/rgbt.
  * Near copies (check 3): 8x8 dHash within 4 bits (build_core.py), confirmed by the second test that
    scripts/next_nearcopy_calib.py picked (aerial/near_copy.py; DECISIONS.md addition 2026-12-24, part B).
    Every added candidate (WiSARD, RGBTDronePerson) that is a near copy of any MONET (coco/standin/
    standin_monet) or AIResQ benchmark image (coco/zeroshot/test_airesq) is removed from the pool
    BEFORE sampling, so every run still gets 4,058 added images. Near copies of HIT-UAV test or valid
    images are counted and reported only. HIT-UAV's official split is left as published.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from aerial.build_core import CLASSES
from aerial.near_copy import confirm_rule, features, passes, scores

ROOT = Path(os.environ.get("AA_DATA", Path.home() / "datasets/aerial-awareness"))
N_HIT, N_ADDED = 2029, 4058
ABL_B_SITES = ("Airfield", "Baker", "Carnation")
# DECISIONS.md addition 2026-12-24 (part A): in these folders 2 or more of 20 evenly spaced empty-label frames show a
# clearly visible person, so "empty label = no person" does not hold there. Their empty-label frames leave the pool;
# their frames with boxes stay. (Rule fixed before looking; per-folder counts in results/next/checks.md.)
DROP_EMPTY = frozenset({"220109_Baker_Enterprise_IR_2", "220109_Baker_Enterprise_IR_1",
                        "210924_FHL_Enterprise_IR_0404", "210529_Carnation_Enterprise_IR_0024"})
PERSON = CLASSES.index("person")


def spaced(n: int, k: int) -> list[int]:
    """k indices evenly spaced over range(n): i * n // k for i = 0 .. k-1 (distinct whenever k <= n)."""
    if k >= n:
        return list(range(n))
    return [i * n // k for i in range(k)]


def split_equally(total: int, names: list[str]) -> dict[str, int]:
    base, extra = divmod(total, len(names))
    return {n: base + (i < extra) for i, n in enumerate(names)}


def fill(total: int, sizes: dict[str, int]) -> dict[str, int]:
    """Equal shares; a member smaller than its share gives all it has and the rest share the shortfall."""
    out, left, todo = {}, total, sorted(sizes)
    while todo:
        share = split_equally(left, todo)
        short = [n for n in todo if sizes[n] < share[n]]
        if not short:
            out.update(share)
            break
        for n in short:
            out[n] = sizes[n]
            left -= sizes[n]
        todo = [n for n in todo if n not in short]
    if sum(out.values()) != total:
        raise SystemExit(f"not enough images: wanted {total}, have {sum(out.values())}")
    return out


def wisard_pool() -> dict[str, dict[str, list[Path]]]:
    """site -> folder -> labelled frames (sorted by name)."""
    pool: dict[str, dict[str, list[Path]]] = defaultdict(dict)
    for folder in sorted(p for p in (ROOT / "raw/wisard/thermal").iterdir() if p.is_dir()):
        frames = sorted(i for i in folder.iterdir() if i.suffix.lower() in (".jpg", ".jpeg", ".png")
                        and i.with_suffix(".txt").exists())
        if folder.name in DROP_EMPTY:
            frames = [i for i in frames if i.with_suffix(".txt").read_text().split()]
        if frames:
            pool[folder.name.split("_")[1]][folder.name] = frames
    return pool


def wisard_boxes(img: Path, w: int, h: int) -> list:
    boxes = []
    for line in img.with_suffix(".txt").read_text().splitlines():
        p = line.split()
        if len(p) != 5:
            continue
        x, y, bw, bh = map(float, p[1:])
        boxes.append((PERSON, (x - bw / 2) * w, (y - bh / 2) * h, bw * w, bh * h))
    return boxes


def pick_wisard(pool, sites, drop: set) -> tuple[list, dict]:
    pool = {s: {f: [i for i in fr if str(i) not in drop] for f, fr in pool[s].items()} for s in sites}
    per_site = fill(N_ADDED, {s: sum(len(v) for v in pool[s].values()) for s in sites})
    picked, counts = [], {}
    for s in sites:
        per_folder = fill(per_site[s], {f: len(v) for f, v in pool[s].items()})
        for f, k in per_folder.items():
            frames = pool[s][f]
            idx = spaced(len(frames), k)
            if len(idx) != k:
                raise SystemExit(f"spacing gave {len(idx)} of {k} frames in {f}")
            picked += [(s, f, frames[i]) for i in idx]
            counts[f] = k
    return picked, {"per_site": per_site, "per_folder": counts}


def rgbt_pool() -> list[dict]:
    base = ROOT / "raw/rgbtdroneperson"
    d = json.loads((base / "RGBTDronePerson/train_thermal.json").read_text())
    names = {c["id"]: c["name"] for c in d["categories"]}
    anns = defaultdict(list)
    for a in d["annotations"]:
        anns[a["image_id"]].append((names[a["category_id"]], a["bbox"]))
    out = []
    for im in sorted(d["images"], key=lambda i: i["file_name"]):
        boxes = [(PERSON, *b) for n, b in anns[im["id"]] if n in ("person", "rider")]
        ignore = [tuple(b) for n, b in anns[im["id"]] if n in ("crowd", "uncertain")]
        out.append({"path": base / "train/thermal" / im["file_name"], "w": im["width"], "h": im["height"],
                    "boxes": boxes, "ignore": ignore})
    return out


def masked(path: Path, ignore, cache: Path) -> Path:
    if not ignore:
        return path.resolve()
    dst = cache / path.name
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(path) as im:
            arr = np.array(im.convert("RGB"))
        for x, y, w, h in ignore:
            arr[int(y):int(np.ceil(y + h)), int(x):int(np.ceil(x + w))] = 114
        Image.fromarray(arr).save(dst, quality=95)
    return dst


def write(out: Path, entries: list[dict]) -> dict:
    """entries: {name, target, w, h, boxes, source, site}. Writes links + _annotations.coco.json."""
    names = [e["name"] for e in entries]
    if len(set(names)) != len(names):
        raise SystemExit(f"{out}: {len(names) - len(set(names))} repeated file names")
    out.mkdir(parents=True, exist_ok=True)
    stray = {p.name for p in out.iterdir() if p.name != "_annotations.coco.json"} - set(names)
    if stray:
        raise SystemExit(f"{out}: {len(stray)} files from an earlier build that this build does not list, e.g. {sorted(stray)[:3]}")
    coco = {"images": [], "annotations": [],
            "categories": [{"id": i, "name": n, "supercategory": "none"} for i, n in enumerate(CLASSES)]}
    aid = 0
    for iid, e in enumerate(entries):
        link = out / e["name"]
        if link.is_symlink():
            if os.readlink(link) != e["target"]:
                raise SystemExit(f"{link} points at {os.readlink(link)}, expected {e['target']}")
        elif link.exists():
            raise SystemExit(f"{link} is a file, expected a link to {e['target']}")
        else:
            os.symlink(e["target"], link)
        if not link.exists():
            raise SystemExit(f"{link}: target {e['target']} is missing")
        coco["images"].append({"id": iid, "file_name": e["name"], "width": e["w"], "height": e["h"], "source": e["source"]})
        for c, x, y, w, h in e["boxes"]:
            coco["annotations"].append({"id": aid, "image_id": iid, "category_id": c,
                                        "bbox": [round(x, 2), round(y, 2), round(w, 2), round(h, 2)],
                                        "area": round(w * h, 1), "iscrowd": 0})
            aid += 1
    (out / "_annotations.coco.json").write_text(json.dumps(coco))
    return summary(entries)


def summary(entries) -> dict:
    by_src, by_site, empty, people = defaultdict(int), defaultdict(int), defaultdict(int), defaultdict(int)
    for e in entries:
        by_src[e["source"]] += 1
        empty[e["source"]] += not any(b[0] == PERSON for b in e["boxes"])
        people[e["source"]] += sum(b[0] == PERSON for b in e["boxes"])
        if e.get("site"):
            by_site[e["site"]] += 1
    return {"images": len(entries), "by_source": dict(by_src), "by_wisard_site": dict(by_site),
            "people_by_source": dict(people),
            "no_person_share_by_source": {s: round(empty[s] / by_src[s], 4) for s in by_src},
            "no_person_share": round(sum(empty.values()) / len(entries), 4)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)

    hit_dir = ROOT / "coco/hituav_only/train"
    hit = json.loads((hit_dir / "_annotations.coco.json").read_text())
    if len(hit["images"]) != N_HIT:
        raise SystemExit(f"HIT-UAV train has {len(hit['images'])} images, expected {N_HIT}")
    hanns = defaultdict(list)
    for x in hit["annotations"]:
        hanns[x["image_id"]].append((x["category_id"], *x["bbox"]))

    def hit_entries(times):
        return [{"name": f"{Path(im['file_name']).stem}_r{r}{Path(im['file_name']).suffix}",
                 "target": os.path.realpath(hit_dir / im["file_name"]), "w": im["width"], "h": im["height"],
                 "boxes": hanns[im["id"]], "source": "hituav"} for r in range(times) for im in hit["images"]]

    # near copies of MONET / AIResQ (removed) and of HIT-UAV valid/test (reported): two-step test, aerial/near_copy.py
    def feats(d):
        j = json.loads((d / "_annotations.coco.json").read_text())
        return [features(d / im["file_name"]) for im in j["images"]]

    rule = confirm_rule()
    protected = feats(ROOT / "coco/standin/standin_monet") + feats(ROOT / "coco/zeroshot/test_airesq")
    hit_eval = feats(ROOT / "coco/hituav_only/valid") + feats(ROOT / "coco/hituav_only/test_hituav_official")
    wpool = wisard_pool()
    wfiles = [i for s in wpool.values() for fr in s.values() for i in fr]
    rpool = rgbt_pool()
    wf = [features(p) for p in wfiles]
    rf = [features(e["path"]) for e in rpool]

    def copies(cands, refs):
        """per candidate: is any reference within 4 bits (step 1) / within 4 bits and confirmed (step 2)?"""
        r8 = np.array([f["d8"] for f in refs], np.uint64)
        s1, s2 = [], []
        for f in cands:
            close = np.nonzero(np.bitwise_count(r8 ^ np.uint64(f["d8"])) <= 4)[0]
            s1.append(len(close) > 0)
            s2.append(any(passes(scores(f, refs[j]), rule) for j in close))
        return np.array(s1), np.array(s2)

    w1, w2 = copies(wf, protected)
    r1, r2 = copies(rf, protected)
    wh1, wh2 = copies(wf, hit_eval)
    rh1, rh2 = copies(rf, hit_eval)
    near = {
        "rule": "8x8 dHash <= 4 bits, confirmed by " + (f"{rule['method']} at {rule['t']}" if rule else "nothing (old rule kept)"),
        "wisard_candidates": len(wfiles), "rgbt_candidates": len(rpool),
        "wisard_near_monet_or_airesq_step1": int(w1.sum()), "wisard_near_monet_or_airesq_removed": int(w2.sum()),
        "rgbt_near_monet_or_airesq_step1": int(r1.sum()), "rgbt_near_monet_or_airesq_removed": int(r2.sum()),
        "wisard_near_hituav_valid_or_test_step1": int(wh1.sum()), "wisard_near_hituav_valid_or_test_reported": int(wh2.sum()),
        "rgbt_near_hituav_valid_or_test_step1": int(rh1.sum()), "rgbt_near_hituav_valid_or_test_reported": int(rh2.sum()),
        "wisard_removed_files": sorted(str(p) for p, d in zip(wfiles, w2) if d),
        "rgbt_removed_files": sorted(str(e["path"]) for e, d in zip(rpool, r2) if d),
    }
    wdrop = {str(p) for p, d in zip(wfiles, w2) if d}
    rkeep = [e for e, d in zip(rpool, r2) if not d]

    def wisard_entries(sites):
        picked, plan = pick_wisard(wpool, sites, wdrop)
        out = []
        for s, f, img in picked:
            with Image.open(img) as im:
                w, h = im.size
            out.append({"name": f"wisard__{f}__{img.stem.replace(' ', '_')}{img.suffix.lower()}",
                        "target": str(img.resolve()), "w": w, "h": h, "boxes": wisard_boxes(img, w, h),
                        "source": "wisard", "site": s})
        return out, plan

    cache = ROOT / "coco/_masked/rgbt"
    ridx = spaced(len(rkeep), N_ADDED)
    if len(ridx) != N_ADDED:
        raise SystemExit(f"RGBTDronePerson: {len(ridx)} of {N_ADDED}")
    rgbt_sel = [rkeep[i] for i in ridx]

    def rgbt_entries():
        return [{"name": f"rgbt__{e['path'].name}",
                 "target": str(e["path"].resolve()) if a.dry_run else str(masked(e["path"], e["ignore"], cache)),
                 "w": e["w"], "h": e["h"], "boxes": e["boxes"], "source": "rgbtdroneperson"} for e in rgbt_sel]

    w_all, plan_all = wisard_entries(sorted(wpool))
    w_b, plan_b = wisard_entries(list(ABL_B_SITES))
    runs = {
        "next_new": (hit_entries(2) + w_all, plan_all),
        "next_ctrl": (hit_entries(4), None),
        "next_ablA": (hit_entries(2) + rgbt_entries(), {"rgbt_ignore_boxes_greyed": sum(len(e["ignore"]) for e in rgbt_sel)}),
        "next_ablB": (hit_entries(2) + w_b, plan_b),
    }
    valid = json.loads((ROOT / "coco/hituav_only/valid/_annotations.coco.json").read_text())
    report = {"near_copies": near, "runs": {}}
    for name, (entries, plan) in runs.items():
        if len(entries) != 8116:
            raise SystemExit(f"{name}: {len(entries)} images, expected 8116")
        base = ROOT / "coco" / name
        s = summary(entries) if a.dry_run else write(base / "train", entries)
        if not a.dry_run:
            vdir = base / "valid"
            vdir.mkdir(parents=True, exist_ok=True)
            for im in valid["images"]:
                link = vdir / im["file_name"]
                if not link.is_symlink():
                    os.symlink(os.path.realpath(ROOT / "coco/hituav_only/valid" / im["file_name"]), link)
            (vdir / "_annotations.coco.json").write_text(json.dumps(valid))
            (base / "stats.json").write_text(json.dumps({"train": s, "plan": plan, "near_copies": near,
                                                         "classes": CLASSES}, indent=2) + "\n")
        report["runs"][name] = {**s, "plan": plan}
    print(json.dumps(report, indent=1))
    return report


if __name__ == "__main__":
    main()
