"""The search simulation with correlated repeat looks at the same person (see sim.CorrelatedLooks).

    python -m aerial.search.correlated_looks --workers 10

Grid, fixed in DECISIONS.md (2026-12-22) before running: per-look rates 0.80 (reference) and the measured
AIResQ and WiSARD recalls at 0.1 false boxes/frame on MONET (0.4408, 0.4106); rho 0, 0.25, 0.5, 0.75, 0.9,
1.0; mode "person" with all three planners and mode "pass" (u redrawn after 60 s unseen or a different drone)
with spiral only; 50 seeds, 120 minutes, 3 drones, everything else as benchmark.py. rho 0 must reproduce
results/search/benchmark_measured_recall.json exactly; the run stops if it does not. Reported: share of
people found within 120 min (and at 15/30/60/90), with 95% bootstrap intervals over seeds (10,000 draws).
The planners' own map update still assumes independent looks (unchanged); only the detection draw changes.
Resumable: finished runs are kept in ~/local/cpu_work/correlated_looks/rows.jsonl.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"   # the greedy planner's k-means is only run-to-run identical with one thread

import argparse  # noqa: E402
import json  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
WORK = Path.home() / "local/cpu_work/correlated_looks"
PLANNERS = ("lawnmower", "spiral", "greedy")
RHOS = (0.0, 0.25, 0.5, 0.75, 0.9, 1.0)
SETTING = "0.1 false boxes/frame on MONET"


def one(args):
    mode, rho, planner, seed, recall = args
    from aerial.search.planners import PLANNERS as P
    from aerial.search.prior import make_world
    from aerial.search.sim import run_search

    r = run_search(make_world(seed, terrain_power=1.0), P[planner](), n_drones=3, minutes=120, seed=seed,
                   recall=recall, look_corr=(mode, rho))
    f = r["found_at_s"][0]
    return {"mode": mode, "rho": rho, "planner": planner, "seed": seed, "recall": recall,
            "pos120": float(r["curve"][120, 1]), "found_min": None if f is None else f / 60}


def boot(found, B=10_000, seed=0):
    rng = np.random.default_rng(seed)
    out = {}
    for m in (15, 30, 60, 90, 120):
        x = (found <= m).astype(float)
        bs = x[rng.integers(0, len(x), (B, len(x)))].mean(1)
        out[str(m)] = {"share": round(float(x.mean()), 3), "ci95": [round(float(np.quantile(bs, q)), 3) for q in (0.025, 0.975)]}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=int(os.environ.get("CPU_WORKERS", 6)))
    ap.add_argument("--runs", type=int, default=50)
    ap.add_argument("--out", type=Path, default=REPO / "results/search/benchmark_correlated_looks.json")
    a = ap.parse_args(argv)
    m = json.loads((REPO / "results/sar_ops_metrics.json").read_text())["sets"]
    rates = {"assumed 0.8 (reference)": 0.8,
             "AIResQ, measured": m["airesq (hituav_only)"]["by_threshold"][SETTING]["recall"]["value"],
             "WiSARD, measured": m["wisard (hituav_only)"]["by_threshold"][SETTING]["recall"]["value"]}
    jobs = [("person", rho, p, s, v) for v in rates.values() for rho in RHOS for p in PLANNERS for s in range(a.runs)]
    jobs += [("pass", rho, "spiral", s, v) for v in rates.values() for rho in RHOS for s in range(a.runs)]
    WORK.mkdir(parents=True, exist_ok=True)
    rows_f = WORK / "rows.jsonl"
    done = {}
    if rows_f.exists():
        for line in rows_f.read_text().splitlines():
            r = json.loads(line); done[(r["mode"], r["rho"], r["planner"], r["seed"], r["recall"])] = r
    todo = [j for j in jobs if j not in done]
    # rho 0 first, so the exactness check runs early
    todo.sort(key=lambda j: (j[1] != 0.0, j[1]))
    print(f"{len(done)} done, {len(todo)} to run, {a.workers} workers", flush=True)
    with ProcessPoolExecutor(a.workers) as ex, rows_f.open("a") as fh:
        futs = [ex.submit(one, j) for j in todo]
        for i, fu in enumerate(as_completed(futs), 1):
            r = fu.result(); fh.write(json.dumps(r) + "\n"); fh.flush()
            done[(r["mode"], r["rho"], r["planner"], r["seed"], r["recall"])] = r
            if i % 50 == 0:
                print(f"{len(done)}/{len(jobs)}", flush=True)
    ref = json.loads((REPO / "results/search/benchmark_measured_recall.json").read_text())["rows"]
    ref_by_rate = {row["recall_per_look"]: row for row in ref.values()}
    out_rows, check = [], []
    for label, v in rates.items():
        for mode in ("person", "pass"):
            for rho in RHOS:
                for p in (PLANNERS if mode == "person" else ("spiral",)):
                    R = sorted((done[(mode, rho, p, s, v)] for s in range(a.runs)), key=lambda r: r["seed"])
                    found = np.array([np.inf if r["found_min"] is None else r["found_min"] for r in R])
                    row = {"rate_label": label, "recall_per_look": v, "mode": mode, "rho": rho, "planner": p,
                           "people_found": boot(found), "mean_pos_120": round(float(np.mean([r["pos120"] for r in R])), 3)}
                    out_rows.append(row)
                    if rho == 0.0:
                        exp = ref_by_rate[v][p]
                        ok = all(abs(row["people_found"][k]["share"] - exp["people_found_share"][k]) < 1e-9 for k in exp["people_found_share"]) \
                            and abs(row["mean_pos_120"] - exp["pos_at_min"]["120"]) < 1e-9
                        check.append({"rate": v, "mode": mode, "planner": p, "matches_benchmark_measured_recall": ok})
    if not all(c["matches_benchmark_measured_recall"] for c in check):
        raise SystemExit(f"rho 0 does not reproduce benchmark_measured_recall.json: {check}")
    res = {"setup": __doc__.split("\n\n", 2)[2].replace("\n", " "),
           "model": "Gaussian copula: detected if sqrt(rho)*u + sqrt(1-rho)*e < Phi^-1(p_eff), p_eff = rate x canopy "
                    "visibility; e from the same uniform draw the independent model uses, u from a separate stream "
                    "(aerial/search/sim.py, CorrelatedLooks). Each look keeps probability p_eff.",
           "planner_belief_update": "unchanged: the planners still update their map as if looks were independent",
           "rho0_check": check, "rows": out_rows}
    a.out.write_text(json.dumps(res, indent=1) + "\n")
    for r in out_rows:
        print(r["rate_label"], r["mode"], r["rho"], r["planner"], r["people_found"]["120"])


if __name__ == "__main__":
    main()
