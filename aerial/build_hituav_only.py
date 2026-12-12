"""HIT-UAV-only training set, so BIRDSAI becomes a true outside test (different country, camera,
altitude and season). Same 9-class list as core_v1; test sets are shared with core_v1_tierA."""
import json, os
from aerial.build_core import ROOT, load_hit_uav, write_split

if __name__ == "__main__":
    items = load_hit_uav()
    base = ROOT / "coco/hituav_only"
    stats = {}
    for split in ("train", "valid"):
        stats[split] = write_split([i for i in items if i.split == split], base / split, ROOT / "coco/_masked")
    for t in ("test_thermal", "test_hituav_official"):
        link = base / t
        if not link.exists():
            os.symlink(ROOT / "coco/core_v1_tierA" / t, link)
    stats["classes"] = json.loads((ROOT / "coco/core_v1/stats.json").read_text())["classes"]
    (base / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(stats)
