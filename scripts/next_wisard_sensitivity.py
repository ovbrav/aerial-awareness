"""Sensitivity only (DECISIONS.md addition 2026-12-24, part A, item 5): WiSARD person AP50 of the existing models
with the empty-label frames of the folders found to have unlabelled people left out. Saved detections only;
existing results are not touched. -> results/next/a5_wisard_sensitivity.json
"""
import gzip, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aerial.bootstrap import score
from aerial.build_next import DROP_EMPTY

R = Path.home() / "Library/Mobile Documents/com~apple~CloudDocs/drone test /aerial-awareness/results"
out = {"dropped_folders": sorted(DROP_EMPTY), "models": {}}
for m in ("hituav_only", "thermal_v1", "thermal_v2"):
    for v in ("", "-tile320"):
        d = json.load(gzip.open(R / m / f"test_wisard{v}.dets.json.gz", "rt")); gt = json.load(open(d["gt"]))
        pid = d["classes"].index("person"); keep = set(d["image_ids"])
        ims = [i for i in gt["images"] if i["id"] in keep]
        anns = [a for a in gt["annotations"] if a["image_id"] in keep and a["category_id"] == pid]
        boxed = {a["image_id"] for a in anns}
        drop = {i["id"] for i in ims if i["file_name"].split("__")[1] in DROP_EMPTY and i["id"] not in boxed}
        dets = [x for x in d["dets"] if x["category_id"] == pid]
        full = float(score(ims, anns, dets, [pid])[0])
        ims2 = [i for i in ims if i["id"] not in drop]
        sens = float(score(ims2, anns, [x for x in dets if x["image_id"] not in drop], [pid])[0])
        out["models"][f"{m}{v}"] = {"frames": len(ims), "frames_left_out": len(drop), "ap50_all": round(full, 4), "ap50_without": round(sens, 4)}
        print(m + v, out["models"][f"{m}{v}"])
Path(__file__).resolve().parents[1].joinpath("results/next/a5_wisard_sensitivity.json").write_text(json.dumps(out, indent=1) + "\n")
