"""WiSARD recall per site (after-the-fact description; changes no headline, model or setting).

    PYTHONPATH=. python scripts/recall_per_site.py   -> results/recall_per_site.json

"Recall per site", not "leave one site out": no model is retrained; the one frozen hituav_only model was never
trained on WiSARD, and this only splits its saved detections (results/hituav_only/test_wisard-tile320.dets.json.gz,
320 px tiles, no inference) by the site in the WiSARD folder name, as aerial/sar_extra.py `misses` does.
Frozen threshold 0.5732 (0.1 false boxes/frame on MONET), greedy matching by score at IoU >= 0.5.
Per site: frames, people (labelled boxes), sequences, recall with a 95% percentile bootstrap over that site's
sequences (aerial.bootstrap clusters, 2,000 draws, seed 0); sites with under 30 people are marked thin, and
sites with under 5 sequences are marked few_sequences (an interval from 3 sequences means little). Also the
spread across sites (lowest, highest, unweighted mean of site recalls). Only WiSARD records a site; AIResQ,
HIT-UAV and MONET do not, so they have no per-site rows.
Caveat (as in README.md): some WiSARD people are not labelled. In four folders a spot check found clearly visible
people in frames whose label file is empty. Recall here counts labelled people only, so an unlabelled person is
neither a find nor a miss; finding one counts as a false alarm elsewhere. Sites holding those folders may read
differently for that reason alone.
"""

from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path

from aerial.bootstrap import hit_dates
from aerial.sar_extra import THR, ci_recall, load, match

REPO = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("OUT_JSON", REPO / "results/recall_per_site.json"))


def main():
    frames = load("hituav_only/test_wisard-tile320", hit_dates())
    people, nframes = defaultdict(list), defaultdict(int)
    for f in frames:
        site = f["site"] or "unknown"
        nframes[site] += 1
        _, used = match(f, THR)
        for j in range(len(f["labels"])):
            people[site].append((f["cluster"], j in used))
            people["all sites"].append((f["cluster"], j in used))
    sites = sorted(k for k in people if k != "all sites")
    rows = {}
    for s in sites + ["all sites"]:
        r, ci = ci_recall(people[s])
        rows[s] = {"frames": nframes[s] if s != "all sites" else len(frames), "people": len(people[s]),
                   "sequences": len({c for c, _ in people[s]}), "recall": r, "ci95": ci,
                   **({"thin": True} if len(people[s]) < 30 else {}),
                   **({"few_sequences": True} if len({c for c, _ in people[s]}) < 5 else {})}
    rec = [rows[s]["recall"] for s in sites]
    res = {"doc": __doc__.replace("\n", " "), "set": "WiSARD (hituav_only, tile320)", "sites": len(sites),
           "frames_without_people": sum(nframes.values()) - sum(1 for f in frames if f["labels"]),
           "rows": rows, "spread_across_sites": {"lowest": min(rec), "highest": max(rec),
                                                 "unweighted_mean": round(sum(rec) / len(rec), 4)}}
    ref = json.loads((REPO / "results/sar_misses.json").read_text())["wisard"]["all"]["all"]
    res["check_vs_sar_misses"] = {"recall": ref["recall"], "people": ref["people"],
                                  "ok": ref["recall"] == rows["all sites"]["recall"] and ref["people"] == rows["all sites"]["people"]}
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: (v["people"], v["recall"]) for k, v in rows.items()}), res["check_vs_sar_misses"], flush=True)
    if not res["check_vs_sar_misses"]["ok"]:
        raise SystemExit("overall recall does not match results/sar_misses.json")


if __name__ == "__main__":
    main()
