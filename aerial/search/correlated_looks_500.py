"""Correlated repeat looks, 500 seeds, only where it matters (k1).

    python -m aerial.search.correlated_looks_500 --workers 10

Grid, fixed in DECISIONS.md (2026-12-22, "k1") before running. Mode "person" only. Rates: the measured
AIResQ and WiSARD recalls at 0.1 false boxes/frame on MONET (0.4408, 0.4106) with rho 0, 0.42, 0.5, 0.6,
0.72, 0.75 and all three planners; plus the ends of each rate's 95% interval (AIResQ 0.2446 / 0.7125,
WiSARD 0.3178 / 0.5207, from results/sar_ops_metrics.json) at rho 0.6 with spiral only. Seeds 0-499,
120 minutes, 3 drones, everything else as benchmark.py and correlated_looks.py (same `one`).
Check: seeds 0-49 must reproduce ~/local/cpu_work/correlated_looks/rows.jsonl exactly where the grids
overlap (rates 0.4408 / 0.4106, rho 0 / 0.5 / 0.75, all planners); the summary stops if not.
Reported per cell: share found by 15/30/60/90/120 min with 95% bootstrap intervals over seeds (10,000
draws), mean POS at 120 min; paired differences between planners by seed (found by 120 min, and mean
POS at 120), 95% paired bootstrap intervals. Blocks (AIResQ rate, WiSARD rate, interval ends) are
summarised and committed as each finishes. Resumable: ~/local/cpu_work/correlated_looks_500/rows.jsonl.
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

from aerial.search.correlated_looks import PLANNERS, SETTING, boot, one  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
WORK = Path.home() / "local/cpu_work/correlated_looks_500"
OLD_ROWS = Path.home() / "local/cpu_work/correlated_looks/rows.jsonl"
RHOS = (0.0, 0.42, 0.5, 0.6, 0.72, 0.75)
OUT = REPO / "results/search/benchmark_correlated_looks_500.json"
PAIRS = (("spiral", "lawnmower"), ("greedy", "lawnmower"), ("greedy", "spiral"))


def key(r):
    return (r["mode"], r["rho"], r["planner"], r["seed"], r["recall"])


# Rates and interval ends as locked in DECISIONS.md (b05e9df). The AIResQ range in sar_ops_metrics.json moved later
# (regrouped resampling, 10945d9); the run keeps the locked values.
LOCKED = {"AIResQ": (0.4408, (0.2446, 0.7125)), "WiSARD": (0.4106, (0.3178, 0.5207))}


def blocks(runs):
    m = json.loads((REPO / "results/sar_ops_metrics.json").read_text())["sets"]
    out, ends = {}, []
    for label, name in (("AIResQ", "airesq (hituav_only)"), ("WiSARD", "wisard (hituav_only)")):
        rec = m[name]["by_threshold"][SETTING]["recall"]
        assert rec["value"] == LOCKED[label][0], (label, rec["value"])
        out[f"{label} rate {rec['value']}"] = [("person", rho, p, s, rec["value"]) for rho in RHOS for p in PLANNERS for s in range(runs)]
        ends += [(label, e) for e in LOCKED[label][1]]   # the ends written in DECISIONS.md, not the file's current range
    out["interval ends, rho 0.6, spiral"] = [("person", 0.6, "spiral", s, e) for _, e in ends for s in range(runs)]
    return out, ends


def paired(a, b, B=10_000, seed=0):
    d = a - b
    rng = np.random.default_rng(seed)
    bs = d[rng.integers(0, len(d), (B, len(d)))].mean(1)
    return {"mean_diff": round(float(d.mean()), 4), "ci95": [round(float(np.quantile(bs, q)), 4) for q in (0.025, 0.975)]}


def summarise(done, runs, jobs_by_block, ends):
    res = {"setup": __doc__.split("\n\n", 2)[2].replace("\n", " "), "seeds": runs, "interval_ends": ends,
           "blocks": {}, "seed0_49_check": {}}
    old = {}
    if OLD_ROWS.exists():
        for line in OLD_ROWS.read_text().splitlines():
            r = json.loads(line); old[key(r)] = r
    bad = []
    for b, jobs in jobs_by_block.items():
        if not all(j in done for j in jobs):
            continue
        cells = sorted({j[:3] + (j[4],) for j in jobs})
        rows, per = [], {}
        for mode, rho, p, v in cells:
            R = [done[(mode, rho, p, s, v)] for s in range(runs)]
            found = np.array([np.inf if r["found_min"] is None else r["found_min"] for r in R])
            pos = np.array([r["pos120"] for r in R])
            per[(rho, v, p)] = (found, pos)
            rows.append({"recall_per_look": v, "rho": rho, "planner": p, "people_found": boot(found),
                         "mean_pos_120": round(float(pos.mean()), 4)})
            for s in range(min(50, runs)):
                o = old.get((mode, rho, p, s, v))
                if o is not None and (o["found_min"] != R[s]["found_min"] or abs(o["pos120"] - R[s]["pos120"]) > 1e-12):
                    bad.append([rho, v, p, s])
        diffs = []
        for (rho, v) in sorted({(k[0], k[1]) for k in per}):
            for a, c in PAIRS:
                if (rho, v, a) in per and (rho, v, c) in per:
                    fa, pa = per[(rho, v, a)]; fc, pc = per[(rho, v, c)]
                    diffs.append({"recall_per_look": v, "rho": rho, "pair": f"{a} - {c}",
                                  "found_by_120": paired((fa <= 120).astype(float), (fc <= 120).astype(float)),
                                  "mean_pos_120": paired(pa, pc)})
        res["blocks"][b] = {"rows": rows, "paired_planner_differences": diffs}
    n_overlap = sum(1 for k in old if k[3] < 50 and k[4] in {j[4] for js in jobs_by_block.values() for j in js}
                    and k[1] in RHOS and k[0] == "person")
    res["seed0_49_check"] = {"old_rows_overlapping": n_overlap, "mismatches": bad, "ok": not bad}
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    if bad:
        raise SystemExit(f"seeds 0-49 do not reproduce the old rows: {bad[:10]}")
    return list(res["blocks"])


def early_check(done, jobs):
    old = {}
    if OLD_ROWS.exists():
        for line in OLD_ROWS.read_text().splitlines():
            r = json.loads(line); old[key(r)] = r
    n, bad = 0, []
    for j in jobs:
        if j[3] < 50 and j in old and j in done:
            n += 1
            o, r = old[j], done[j]
            if o["found_min"] != r["found_min"] or abs(o["pos120"] - r["pos120"]) > 1e-12:
                bad.append(list(j))
    if bad:
        raise SystemExit(f"seeds 0-49 do not reproduce the old rows ({len(bad)} of {n}): {bad[:10]}")
    return f"{n} overlapping runs, all identical"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=int(os.environ.get("CPU_WORKERS", 6)))
    ap.add_argument("--runs", type=int, default=500)
    ap.add_argument("--no-commit", action="store_true")
    a = ap.parse_args(argv)
    jobs_by_block, ends = blocks(a.runs)
    WORK.mkdir(parents=True, exist_ok=True)
    rows_f = WORK / "rows.jsonl"
    done = {}
    if rows_f.exists():
        for line in rows_f.read_text().splitlines():
            if line.strip():
                r = json.loads(line); done[key(r)] = r
    committed = set()
    for b, jobs in jobs_by_block.items():
        todo = sorted((j for j in jobs if j not in done), key=lambda j: (j[3] >= 50, j[3], j[1], j[2]))  # seeds 0-49 first
        print(f"block {b}: {len(todo)} of {len(jobs)} runs to do, {a.workers} workers", flush=True)
        for phase in (0, 1):   # phase 0: seeds 0-49, then the reproduction check; phase 1: seeds 50+
            part = [j for j in todo if (j[3] >= 50) == bool(phase)]
            if part:
                with ProcessPoolExecutor(a.workers) as ex, rows_f.open("a") as fh:
                    futs = [ex.submit(one, j) for j in part]
                    for i, fu in enumerate(as_completed(futs), 1):
                        r = fu.result(); fh.write(json.dumps(r) + "\n"); fh.flush(); done[key(r)] = r
                        if i % 100 == 0:
                            print(f"  {b} phase {phase} {i}/{len(part)}", flush=True)
            if phase == 0:
                print(f"  {b} seeds 0-49 vs old rows: {early_check(done, jobs)}", flush=True)
        finished = summarise(done, a.runs, jobs_by_block, ends)
        if b in finished and not a.no_commit:
            subprocess.run([str(Path.home() / "local/cpu_commit.sh"), str(REPO),
                            f"Correlated looks, 500 seeds: block {b} done", str(OUT.relative_to(REPO)),
                            "aerial/search/correlated_looks_500.py", "DECISIONS.md"], check=True)
            committed.add(b)


if __name__ == "__main__":
    main()
