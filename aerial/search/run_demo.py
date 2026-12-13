"""One multi-drone search, end to end, written out for the web review-queue map (web/search/index.html).

    ~/datasets/aerial-awareness/.venv-track/bin/python -m aerial.search.run_demo --drones 3 --planner greedy

Pipeline: Koester prior -> drones search the shared map -> detections in map metres -> DBSCAN fusion
-> two-look confirmation with revisits -> a review queue of places for a person to Confirm, Dismiss
or send for another look. Alarms are places, never people: nothing in the pipeline follows anyone.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from aerial.search.fusion import Revisits, fuse
from aerial.search.planners import PLANNERS
from aerial.search.prior import FEATURE_NAMES, make_world
from aerial.search.sim import run_search

REPO = Path(__file__).resolve().parents[2]


def to_png(arr, path, cmap="inferno", vmin=None, vmax=None, size=300):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    rgba = plt.get_cmap(cmap)(np.clip((arr - vmin) / (vmax - vmin), 0, 1))
    im = Image.fromarray((rgba[::-1] * 255).astype(np.uint8)).resize((size, size), Image.BILINEAR)
    im.save(path, optimize=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--drones", type=int, default=3)
    ap.add_argument("--planner", default="greedy", choices=sorted(PLANNERS))
    ap.add_argument("--minutes", type=int, default=120)
    ap.add_argument("--seed", type=int, default=4)
    ap.add_argument("--out", type=Path, default=REPO / "web/search/demo")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)

    world = make_world(a.seed)
    lo, hi = np.log10(world.prior.max()) - 3.2, np.log10(world.prior.max())
    snaps, paths = [], {i: [] for i in range(a.drones)}

    def on_step(t, drones, shared, rv=Revisits()):
        rv(t, drones, shared)
        if int(t) % 10 == 0:
            for d in drones:
                paths[d.id].append([round(float(d.xy[0]), 1), round(float(d.xy[1]), 1)])
        if int(t) % 300 == 0:
            name = f"map_{int(t) // 60:03d}.png"
            to_png(np.log10(shared.mass + 1e-14), a.out / name, vmin=lo, vmax=hi)
            snaps.append({"minute": int(t) // 60, "file": name, "pos": round(shared.pos, 4)})
        on_step.rv = rv

    r = run_search(world, PLANNERS[a.planner](), n_drones=a.drones, minutes=a.minutes, seed=a.seed, on_step=on_step)
    places = fuse(r["shared"].detections)
    dets = r["shared"].detections
    queue = []
    for p in places:
        if p.status == "noise":
            continue
        ds = [dets[i] for i in p.det_idx]
        queue.append({"id": p.id, "status": p.status, "xy": p.xy.round(1).tolist(), "looks": p.looks, "drones": p.drones,
                      "drone_ids": sorted({d.drone for d in ds}), "first_min": round(p.first_t / 60, 1),
                      "last_min": round(p.last_t / 60, 1), "detections": p.n_dets, "best_score": round(p.best_score, 2),
                      "sim_truth": p.truth})
    queue.sort(key=lambda q: (q["status"] != "confirmed", q["first_min"]))
    feat = np.zeros(world.shape + (4,), np.uint8)
    colours = {"trail": (240, 200, 120, 200), "drainage": (90, 170, 230, 200), "field": (150, 200, 120, 90), "water": (60, 120, 220, 230)}
    for k, name in enumerate(FEATURE_NAMES):
        if name in colours:
            feat[world.features == k] = colours[name]
    from PIL import Image
    Image.fromarray(feat[::-1]).resize((600, 600), Image.NEAREST).save(a.out / "features.png", optimize=True)
    person = [t for t in r["targets"] if t.kind == "person"][0]
    meta = {"planner": a.planner, "drones": a.drones, "minutes": a.minutes, "seed": a.seed,
            "half_m": world.half_m, "snapshots": snaps, "paths": paths, "queue": queue,
            "revisits": on_step.rv.log,
            "sim_person": {"xy": person.xy.round(1).tolist(), "found_min": None if person.found_at is None else round(person.found_at / 60, 1)},
            "summary": {"pos": round(r["shared"].pos, 3), "confirmed": sum(q["status"] == "confirmed" for q in queue),
                        "candidates": sum(q["status"] == "candidate" for q in queue),
                        "km2_searched": round(float((r["shared"].looks > 0).sum() * world.cell_m ** 2 / 1e6), 2),
                        "random_detections_dropped": sum(p.status == "noise" for p in places)}}
    (a.out / "demo.json").write_text(json.dumps(meta, separators=(",", ":")))
    print(json.dumps(meta["summary"]), meta["sim_person"], "queue:", [(q["status"], q["sim_truth"]) for q in queue if q["status"] == "confirmed"])


if __name__ == "__main__":
    main()
