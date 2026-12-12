"""Add the unfiltered official HIT-UAV test split, so results compare 1:1 with published numbers.

The main test_thermal split drops images that look like near-copies of training images (honest
generalisation). Papers report on the full official split, so this adds it as test_hituav_official.
"""
from aerial.build_core import ROOT, load_hit_uav, write_split

if __name__ == "__main__":
    items = [i for i in load_hit_uav() if i.split == "test_thermal"]
    for name in ("core_v1", "core_v1_tierA"):
        s = write_split(items, ROOT / "coco" / name / "test_hituav_official", ROOT / "coco/_masked")
        print(name, s)
