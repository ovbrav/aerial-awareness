"""The search simulation rerun with the measured detection rates instead of the assumed 0.8.

    python -m aerial.search.recall_sweep --out results/search/benchmark_measured_recall.json

Same worlds, seeds, planners and settings as aerial/search/benchmark.py (50 runs, 120 minutes, 3 drones);
only the recall passed to run_search changes. Rates come from results/sar_ops_metrics.json at the deployed
setting (0.1 false boxes per frame on MONET), with their 95% interval ends; 0.8 is kept as the reference row.

Not the same quantity: the simulator's recall is a per-look probability (one look per second, each look an
independent draw, times canopy visibility), while the measured recall is per labelled person per frame on
still test images. Consecutive frames of the same person are correlated, so a per-frame rate used as an
independent per-second rate is optimistic about repeated looks; and the test frames include people the
simulator would hide under canopy. Read these rows as a sensitivity sweep over plausible per-look rates.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
PLANNERS = ("lawnmower", "spiral", "greedy")
SETTING = "0.1 false boxes/frame on MONET"


def one(args):
    planner, seed, minutes, drones, power, recall = args
    from aerial.search.planners import PLANNERS as P
    from aerial.search.prior import make_world
    from aerial.search.sim import run_search

    world = make_world(seed, terrain_power=power)
    r = run_search(world, P[planner](), n_drones=drones, minutes=minutes, seed=seed, recall=recall)
    found = r["found_at_s"][0]
    return {"planner": planner, "seed": seed, "recall": recall, "pos": r["curve"][:, 1].tolist(),
            "found_min": None if found is None else found / 60}


def summarize(rows, minutes):
    out = {}
    for p in PLANNERS:
        R = [r for r in rows if r["planner"] == p]
        pos = np.array([r["pos"] for r in R])
        found = np.array([np.inf if r["found_min"] is None else r["found_min"] for r in R])
        out[p] = {
            "pos_at_min": {m: round(float(pos[:, m].mean()), 3) for m in (15, 30, 60, 90, 120) if m < pos.shape[1]},
            "people_found_share": {m: round(float((found <= m).mean()), 3) for m in (15, 30, 60, 90, 120)},
            "median_minutes_to_find": None if np.isinf(np.median(found)) else round(float(np.median(found)), 1),
        }
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=int, default=50)
    ap.add_argument("--minutes", type=int, default=120)
    ap.add_argument("--drones", type=int, default=3)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", type=Path, default=REPO / "results/search/benchmark_measured_recall.json")
    a = ap.parse_args(argv)
    m = json.loads((REPO / "results/sar_ops_metrics.json").read_text())["sets"]
    rates = {"assumed 0.8 (reference, as in benchmark.json)": 0.8}
    for label, key in (("HIT-UAV date folds pooled", "hituav folds A+B+C pooled"),
                       ("AIResQ", "airesq (hituav_only)"), ("WiSARD", "wisard (hituav_only)")):
        r = m[key]["by_threshold"][SETTING]["recall"]
        rates[f"{label}, measured"] = r["value"]
        rates[f"{label}, 95% low"] = r["ci95"][0]
        rates[f"{label}, 95% high"] = r["ci95"][1]
    jobs = [(p, s, a.minutes, a.drones, 1.0, v) for v in sorted(set(rates.values())) for s in range(a.runs) for p in PLANNERS]
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(one, jobs, chunksize=4))
    by_rate = {v: summarize([r for r in rows if r["recall"] == v], a.minutes) for v in set(rates.values())}
    res = {
        "setup": {"runs": a.runs, "minutes": a.minutes, "drones": a.drones, "terrain_power": 1.0,
                  "everything else": "as results/search/benchmark.json", "rates_from": f"results/sar_ops_metrics.json, {SETTING}"},
        "caveat": __doc__.split("\n\n")[2].replace("\n", " "),
        "rows": {label: {"recall_per_look": v, **by_rate[v]} for label, v in rates.items()},
    }
    a.out.write_text(json.dumps(res, indent=1) + "\n")
    for label, row in res["rows"].items():
        print(label, row["recall_per_look"], {p: (row[p]["pos_at_min"].get(120), row[p]["people_found_share"][120]) for p in PLANNERS})


if __name__ == "__main__":
    main()
