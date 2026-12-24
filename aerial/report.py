"""Build the headline results table from whatever is in results/, honest number first.

    python -m aerial.report            # writes results/HEADLINE.md and prints it

Order and labels follow the project's rule for reporting:
  1. HIT-UAV held out by capture day (three folds pooled), person AP50 with a 95% flight-level
     bootstrap interval. This is the headline: no test day was seen in training.
  2. HIT-UAV official split, labelled "optimistic": its test frames come from the same flights as
     training frames. Shown only so it can be compared with published numbers, which use it.
  3. Search-and-rescue numbers at the 0.1 false-boxes-per-image threshold: detection per look and
     false alarms per km² (aerial/sar_metrics.py).
Missing results print as "pending", never as a guess.
"""

from __future__ import annotations

import json
from pathlib import Path

RES = Path(__file__).resolve().parents[1] / "results"
BASELINES = {
    "person_official": "YOLOv8-s 0.937 (arXiv 2611.11735, Table XIII, 3 seeds); HIT-UAV paper's YOLOv4 0.899 (arXiv 2204.03245, Table 4)",
    "four_class_official": "YOLOv4 0.848 (HIT-UAV paper, arXiv 2204.03245, Table 4)",
}


def load(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def ci(b, key="mAP50"):
    return f"{b[key]:.3f} [{b[key + '_ci95'][0]:.3f}, {b[key + '_ci95'][1]:.3f}]" if b else None


TILE_LABEL = {"": ", whole frame", "-tile352": ", 352 px tiles", "-tile320": ", 320 px tiles, final frozen run"}


def main():
    rows = []
    pooled = load(RES / "folds/pooled.bootstrap.json")
    folds = {f: load(RES / f"hituav_fold{f}/fold{f}_test.json") for f in "ABC"}
    per_fold = ", ".join(f"{f} {r['person']['mAP50']:.3f}" for f, r in folds.items() if r and r.get("person")) or "pending"
    rows.append(("**HIT-UAV held out by capture day** (headline; 3 folds pooled)", "person AP50 [95% CI]",
                 ci(pooled) or "pending", f"per fold: {per_fold}", "held-out HIT-UAV tests also in arXiv 2611.20127, SkySplit-UAV (Ouyang et al. 2026) and thermal-uav-detection (different folds)"))
    for model in ("thermal_v1", "hituav_only"):
        r = load(RES / model / "test_hituav_official.json")
        b = load(RES / model / "test_hituav_official.bootstrap.json")
        if r:
            rows.append((f"HIT-UAV official split, *optimistic* ({model})", "person AP50 [95% CI]",
                         ci(b) or f"{r['person']['mAP50']:.3f}", "same flights in train and test", BASELINES["person_official"]))
            rows.append((f"HIT-UAV official split, *optimistic* ({model})", "4-class mAP50",
                         f"{r['hituav_headline']['all_four_classes']['mAP50']:.3f}", "", BASELINES["four_class_official"]))
        s = load(RES / model / "test_hituav_official.sar.json")
        if s:
            a = s["detection_per_look"]["all"]
            rows.append((f"Detection per look, official split ({model})", f"threshold {s['threshold']}",
                         f"{a['rate']:.3f} [{a['ci95'][0]:.3f}, {a['ci95'][1]:.3f}]", f"{a['people']} people", "n/a"))
            rows.append((f"False alarms per km² imaged ({model})", f"threshold {s['threshold']}",
                         f"{s['false_alarms_per_km2']}", f"{s['imaged_km2']} km² in {s['frames']} frames", "no matched comparison"))
    for model in ("hituav_only", "thermal_v1", "thermal_v2", "core_v1"):
        for split, what in (("test_airesq", "AIResQ, rescue-organization footage"), ("test_wisard", "WiSARD, Washington forest/snow/night")):
            for tile in ("", "-tile352", "-tile320"):
                r = load(RES / model / f"{split}{tile}.json")
                if not r:
                    continue
                b = load(RES / model / f"{split}{tile}.bootstrap.json")
                ops = {o["false_alarms_per_image"]: o["recall"] for o in r["person_field_metrics"].get("operating_points", [])}
                rows.append((f"**{what}** ({model}{TILE_LABEL[tile]})", "person AP50 [95% CI]",
                             ci(b) or f"{r['person']['mAP50']:.3f}", f"recall {ops.get(0.1, float('nan')):.2f} at 0.1 false boxes/frame; never trained on",
                             "AIResQ authors ~0.55 when trained on it" if split == "test_airesq" else "none comparable"))
    for f in "ABC":
        s = load(RES / f"hituav_fold{f}/fold{f}_test.sar.json")
        if s:
            a = s["detection_per_look"]["all"]
            rows.append((f"Fold {f}: detection per look / false alarms per km²", f"threshold {s['threshold']}",
                         f"{a['rate']:.3f} / {s['false_alarms_per_km2']}", f"{a['people']} people, {s['imaged_km2']} km²", "n/a"))
    md = ["| Test | Metric | This project | Note | Published baseline |", "|---|---|---|---|---|"]
    md += [f"| {' | '.join(str(c) for c in r)} |" for r in rows]
    text = "\n".join(md) + "\n"
    (RES / "HEADLINE.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
