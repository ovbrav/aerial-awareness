"""Long, stoppable search-simulation sweeps (CPU filler). Every finished run is appended to
~/local/cpu_work/filler/rows.jsonl, so it can stop at any point and resume; each block is summarised into
results/search/filler_sweeps.json (committed) as soon as it is complete.

    python -m aerial.search.filler_sweeps --workers 10

Blocks, in order, each at per-look rates 0.80 (reference) and 0.4408 (AIResQ measured), all three planners,
independent looks, 120 min, otherwise benchmark.py settings:
  base200   3 drones, 60 m, 200 seeds (benchmark.py used 50)
  drones    1, 2, 4, 6 drones (3 is base200), 200 seeds
  altitude  40, 90, 120 m (60 is base200), 200 seeds
  canopy    canopy strength 0, 0.5, 0.9 (the world default is 0.75: visibility = 1 - strength x canopy)
Reported per setting: share of people found by 15/30/60/90/120 min with 95% bootstrap intervals over seeds
(10,000 draws) and mean POS at 120 min.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
WORK = Path.home() / "local/cpu_work/filler"
PLANNERS = ("lawnmower", "spiral", "greedy")
RATES = (0.8, 0.4408)
SEEDS = 200
BLOCKS = {
    "base200": [{"drones": 3, "alt": 60.0, "canopy": 0.75}],
    "drones": [{"drones": n, "alt": 60.0, "canopy": 0.75} for n in (1, 2, 4, 6)],
    "altitude": [{"drones": 3, "alt": a, "canopy": 0.75} for a in (40.0, 90.0, 120.0)],
    "canopy": [{"drones": 3, "alt": 60.0, "canopy": c} for c in (0.0, 0.5, 0.9)],
}


def key(s, p, seed, rate):
    return f"{s['drones']}|{s['alt']}|{s['canopy']}|{p}|{seed}|{rate}"


def one(args):
    s, p, seed, rate = args
    from aerial.search.planners import PLANNERS as P
    from aerial.search.prior import make_world
    from aerial.search.sim import run_search

    w = make_world(seed, terrain_power=1.0)
    if s["canopy"] != 0.75:
        w.visibility = 1.0 - (s["canopy"] / 0.75) * (1.0 - w.visibility)
    r = run_search(w, P[p](), n_drones=s["drones"], minutes=120, seed=seed, recall=rate, alt_m=s["alt"])
    f = r["found_at_s"][0]
    return {"key": key(s, p, seed, rate), "pos120": float(r["curve"][120, 1]), "found_min": None if f is None else f / 60}


def boot(found, B=10_000, seed=0):
    rng = np.random.default_rng(seed)
    out = {}
    for m in (15, 30, 60, 90, 120):
        x = (found <= m).astype(float)
        bs = x[rng.integers(0, len(x), (B, len(x)))].mean(1)
        out[str(m)] = {"share": round(float(x.mean()), 3), "ci95": [round(float(np.quantile(bs, q)), 3) for q in (0.025, 0.975)]}
    return out


def summarise(done, out_path):
    res = {"doc": __doc__.replace("\n", " "), "blocks": {}}
    for b, settings in BLOCKS.items():
        rows = []
        for s in settings:
            for rate in RATES:
                for p in PLANNERS:
                    R = [done.get(key(s, p, sd, rate)) for sd in range(SEEDS)]
                    if any(r is None for r in R):
                        break
                    found = np.array([np.inf if r["found_min"] is None else r["found_min"] for r in R])
                    rows.append(s | {"rate": rate, "planner": p, "seeds": SEEDS, "people_found": boot(found),
                                     "mean_pos_120": round(float(np.mean([r["pos120"] for r in R])), 3)})
        if len(rows) == len(settings) * len(RATES) * len(PLANNERS):
            res["blocks"][b] = rows
    out_path.write_text(json.dumps(res, indent=1) + "\n")
    return list(res["blocks"])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=int(os.environ.get("CPU_WORKERS", 6)))
    ap.add_argument("--out", type=Path, default=REPO / "results/search/filler_sweeps.json")
    a = ap.parse_args(argv)
    WORK.mkdir(parents=True, exist_ok=True)
    rows_f = WORK / "rows.jsonl"
    done = {}
    if rows_f.exists():
        for line in rows_f.read_text().splitlines():
            r = json.loads(line); done[r["key"]] = r
    committed = set(summarise(done, a.out)) if a.out.exists() else set()
    for b, settings in BLOCKS.items():
        todo = [(s, p, sd, rate) for s in settings for rate in RATES for p in PLANNERS for sd in range(SEEDS)
                if key(s, p, sd, rate) not in done]
        print(f"block {b}: {len(todo)} runs to do", flush=True)
        if todo:
            with ProcessPoolExecutor(a.workers) as ex, rows_f.open("a") as fh:
                futs = [ex.submit(one, j) for j in todo]
                for i, fu in enumerate(as_completed(futs), 1):
                    r = fu.result(); fh.write(json.dumps(r) + "\n"); fh.flush(); done[r["key"]] = r
                    if i % 100 == 0:
                        print(f"  {b} {i}/{len(todo)}", flush=True)
        blocks = summarise(done, a.out)
        if b in blocks and b not in committed:
            subprocess.run([str(Path.home() / "local/cpu_commit.sh"), str(REPO), f"Search simulation sweeps: block {b} done",
                            "results/search/filler_sweeps.json", "aerial/search/filler_sweeps.py", "aerial/search/sim.py"], check=False)
            committed.add(b)


if __name__ == "__main__":
    main()
