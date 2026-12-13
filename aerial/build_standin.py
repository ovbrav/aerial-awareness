"""Stand-in set for choosing settings: MONET validation (CC BY 4.0, Riz et al., CVPRW 2023).

    python -m aerial.build_standin        # writes coco/standin/standin_monet

Tile size, flip test-time augmentation and the deployed confidence threshold are picked here, never
on AIResQ or WiSARD (see DECISIONS.md). MONET is rural thermal drone footage from Cyprus: two
validation sequences (dirt road at 120 m, runway at 27 m), 800x600, oblique camera (gimbal -20 deg),
median person 12-27 px. Kept out of training so it stays a fair judge.

Only people are scored. MONET's "vehicle" boxes are dropped (the class list differs and vehicles are
not what is being tuned); "exclude" regions are painted grey like other ignore regions. Images are
named standin__<sequence>__<file> so aerial/bootstrap.py can resample by sequence.
"""
import json
from pathlib import Path

import aerial.build_core as bc

SRC = bc.RAW / "monet/monet_val"


def main():
    items = []
    for seq in sorted(p.name for p in SRC.iterdir() if p.is_dir()):
        d = json.loads((SRC / seq / seq / "annotations/labels.json").read_text())
        cats = {c["id"]: c["name"] for c in d["categories"]}
        by = {}
        for a in d["annotations"]:
            by.setdefault(a["image_id"], []).append(a)
        for im in d["images"]:
            W, H = im["width"], im["height"]
            boxes, ignore = [], []
            for a in by.get(im["id"], []):
                b = bc.clip_box(*a["bbox"], W, H)
                if not b:
                    continue
                if cats[a["category_id"]] == "person":
                    boxes.append((bc.CID["person"], *b))
                elif cats[a["category_id"]] == "exclude":
                    ignore.append(b)
            items.append(bc.Item("standin", f"{seq}__{im['file_name']}", SRC / seq / seq / "lwir" / im["file_name"],
                                 W, H, boxes, ignore, "standin_monet"))
    base = bc.ROOT / "coco/standin"
    st = bc.write_split(items, base / "standin_monet", bc.ROOT / "coco/_masked")
    (base / "stats.json").write_text(json.dumps({"classes": bc.CLASSES, "standin_monet": st}, indent=2) + "\n")
    print(st)


if __name__ == "__main__":
    main()
