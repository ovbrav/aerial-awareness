"""Correlated repeat looks, 500 seeds, two more correlation strengths (after-the-fact sensitivity; no headline changes).

    python -m aerial.search.correlated_looks_500_rho --workers 6

Same model, code (aerial/search/correlated_looks.py `one`, mode "person") and settings as the k1 run
(aerial/search/correlated_looks_500.py, DECISIONS.md 2026-12-22): rates 0.4408 (AIResQ) and 0.4106 (WiSARD), the
recalls locked in DECISIONS.md; lawnmower, spiral and greedy; seeds 0-499; 120 min, 3 drones. Only rho changes:
0.25 and 0.9, which bracket the measured latent correlation (results/search/repeat_look_correlation.json: about
0.25-0.45 at 30 s, 0.6-0.75 at 5-10 s) from outside the k1 grid (0, 0.42, 0.5, 0.6, 0.72, 0.75). Both values are in
the 50-seed grid, so seeds 0-49 run first and must reproduce ~/local/cpu_work/correlated_looks/rows.jsonl exactly
for every overlapping run; the run stops otherwise. Reported as k1: share found by 15/30/60/90/120 min with 95%
bootstrap intervals over seeds (10,000 draws), mean POS at 120 min, paired planner differences by seed.
Sensitivity only: it changes no headline, planner choice or setting.
Resumable: ~/local/cpu_work/correlated_looks_500_rho/rows.jsonl. Output results/search/benchmark_correlated_looks_500_rho.json.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
from pathlib import Path  # noqa: E402

import aerial.search.correlated_looks_500 as k1  # noqa: E402
from aerial.search.correlated_looks import PLANNERS  # noqa: E402

RHOS = (0.25, 0.9)
WORK = Path.home() / "local/cpu_work/correlated_looks_500_rho"
OUT = k1.REPO / "results/search/benchmark_correlated_looks_500_rho.json"


def blocks(runs):
    out = {}
    for label, (rate, _) in k1.LOCKED.items():
        out[f"{label} rate {rate}"] = [("person", rho, p, s, rate) for rho in RHOS for p in PLANNERS for s in range(runs)]
    return out, []


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=int(os.environ.get("CPU_WORKERS", 6)))
    ap.add_argument("--runs", type=int, default=500)
    ap.add_argument("--no-commit", action="store_true")
    a = ap.parse_args(argv)
    # Reuse k1's runner, check and summary with this grid, work folder, output and description.
    k1.RHOS, k1.WORK, k1.OUT, k1.__doc__ = RHOS, WORK, OUT, __doc__
    k1.blocks = blocks
    orig_run = subprocess.run

    def commit(cmd, **kw):   # k1 commits its own file names; commit this module's instead
        if cmd and cmd[0].endswith("cpu_commit.sh"):
            b = cmd[2].split("block ", 1)[1].removesuffix(" done")
            cmd = [cmd[0], cmd[1], f"Correlated looks, 500 seeds, rho 0.25 and 0.9 (sensitivity): block {b} done",
                   str(OUT.relative_to(k1.REPO)), "aerial/search/correlated_looks_500_rho.py", "DECISIONS.md"]
        return orig_run(cmd, **kw)

    k1.subprocess.run = commit
    k1.main(["--workers", str(a.workers), "--runs", str(a.runs)] + (["--no-commit"] if a.no_commit else []))
    res = json.loads(OUT.read_text())
    print("seed 0-49 check:", res["seed0_49_check"], flush=True)


if __name__ == "__main__":
    main()
