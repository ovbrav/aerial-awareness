"""Race the planners: N random searches each (new landscape, new lost person every search), same
seeds for every planner, then plot probability found and people found against minutes.

    ~/datasets/aerial-awareness/.venv-track/bin/python -m aerial.search.benchmark --runs 50

Writes results/search/benchmark.json and web/search/planner_race.png, plus the prior heat map.
Time-discounted score follows SAREnv: sum of probability found each minute x exp(-lambda t), with
lambda set so 95 % of the weight falls inside the time budget.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]


def one(args):
    planner, seed, minutes, drones, power = args
    from aerial.search.planners import PLANNERS
    from aerial.search.prior import make_world
    from aerial.search.sim import run_search
    world = make_world(seed, terrain_power=power)
    r = run_search(world, PLANNERS[planner](), n_drones=drones, minutes=minutes, seed=seed)
    found = r["found_at_s"][0]
    dets = r["shared"].detections
    return {"planner": planner, "seed": seed, "pos": r["curve"][:, 1].tolist(),
            "found_min": None if found is None else found / 60,
            "false_detections": sum(d.truth != "person" for d in dets),
            "km2_searched": float((r["shared"].looks > 0).sum() * world.cell_m ** 2 / 1e6)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=50)
    ap.add_argument("--minutes", type=int, default=120)
    ap.add_argument("--drones", type=int, default=3)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--terrain-power", type=float, default=1.0)
    ap.add_argument("--tag", default="")
    a = ap.parse_args(argv)
    planners = ("lawnmower", "spiral", "greedy")
    jobs = [(p, s, a.minutes, a.drones, a.terrain_power) for s in range(a.runs) for p in planners]
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(one, jobs, chunksize=2))

    t = np.arange(0, a.minutes + 1)  # one point per minute
    lam = -np.log(0.05) / a.minutes
    summary = {}
    for p in planners:
        R = [r for r in rows if r["planner"] == p]
        pos = np.array([r["pos"] for r in R])
        found = np.array([np.inf if r["found_min"] is None else r["found_min"] for r in R])
        gain = np.diff(np.c_[np.zeros(len(pos)), pos], axis=1)
        tds = (gain * np.exp(-lam * t[: gain.shape[1]])).sum(1)
        summary[p] = {
            "pos_at_min": {m: round(float(pos[:, m].mean()), 3) for m in (15, 30, 60, 90, 120) if m < pos.shape[1]},
            "people_found_share": {m: round(float((found <= m).mean()), 3) for m in (15, 30, 60, 90, 120)},
            "median_minutes_to_find": None if np.isinf(np.median(found)) else round(float(np.median(found)), 1),
            "time_discounted_score": round(float(tds.mean()), 4),
            "false_detections_per_km2": round(float(np.mean([r["false_detections"] / max(r["km2_searched"], 1e-9) for r in R])), 1),
            "pos_curve_mean": pos.mean(0).round(4).tolist(),
            "found_curve": [round(float((found <= m).mean()), 3) for m in t],
        }
    out = REPO / "results/search"; out.mkdir(parents=True, exist_ok=True)
    meta = {"runs": a.runs, "minutes": a.minutes, "drones": a.drones, "drone": "60 m, 45 deg HFOV, 10 m/s, 40 m track spacing",
            "sensor": "fast mode: recall 0.8 x canopy visibility per look, random noise 0.05 per look, steady decoys: rocks 8/km2 (15 % of looks) and animals 1/km2 (30 %)",
            "prior": "Koester temperate mountains (SAREnv rings), +/-3 km around the IPP, synthetic trails/drainage/fields/lake/canopy",
            "people": "1 per search, 80 % sampled from the prior, 20 % anywhere", "terrain_power": a.terrain_power}
    (out / f"benchmark{a.tag}.json").write_text(json.dumps({"setup": meta, "results": summary}, indent=1))
    plot(summary, meta, t, a.tag)
    for p in planners:
        print(p, {k: summary[p][k] for k in ("pos_at_min", "people_found_share", "median_minutes_to_find", "time_discounted_score")})


def plot(summary, meta, t, tag=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colours = {"lawnmower": "#8a8f98", "spiral": "#3c8dd6", "greedy": "#ff5a36"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)
    for p, s in summary.items():
        axes[0].plot(np.arange(len(s["pos_curve_mean"])), s["pos_curve_mean"], color=colours[p], lw=2, label=p)
        axes[1].plot(t, s["found_curve"], color=colours[p], lw=2, label=p)
    axes[0].set(title="Probability of success (map)", xlabel="minutes", ylabel="share of prior searched x POD")
    axes[1].set(title="Lost person found (single look)", xlabel="minutes", ylabel=f"share of {meta['runs']} searches")
    for ax in axes:
        ax.grid(alpha=.25); ax.set_ylim(0, 1); ax.set_xlim(0, t[-1]); ax.spines[["top", "right"]].set_visible(False)
    axes[1].legend(frameon=False, loc="lower right")
    terr = "" if meta["terrain_power"] == 1 else f", trails and drainages weighted x{meta['terrain_power']:g} (power)"
    fig.suptitle(f"{meta['drones']} drones, {meta['runs']} random searches per planner, Koester temperate-mountain prior{terr}", fontsize=10)
    fig.tight_layout()
    web = REPO / "web/search"; web.mkdir(parents=True, exist_ok=True)
    fig.savefig(web / f"planner_race{tag}.png"); plt.close(fig)


if __name__ == "__main__":
    main()
