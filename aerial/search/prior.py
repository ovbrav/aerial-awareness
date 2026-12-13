"""Where is the lost person likely to be? A prior probability map from Koester's lost-person data.

Koester's ISRID ring radii (25/50/75/95 % of finds within these distances of the initial planning
point, IPP), as published in SAREnv (Grontved et al., Drones 2025, Table 2; MIT code):

    temperate mountains 1.1 / 3.1 / 5.8 / 18.3 km      temperate flat 0.6 / 1.8 / 3.2 / 9.9 km
    dry mountains       1.6 / 3.2 / 6.5 / 19.3 km      dry flat       1.3 / 2.1 / 6.6 / 13.1 km

The distance to the find follows a log-normal, fitted here the way SAREnv does it (least squares of
log radius on the normal z-scores). One step matters and is easy to miss: the log-normal is the
density of the *distance*, and a ring at radius r holds 2*pi*r times more cells than the centre, so
the per-cell density is f(r) / (2*pi*r). SAREnv's map uses f(r) per cell without that division, which
pushes probability outward; check_against_sarenv() measures the difference against the published rings.

Terrain: people are found disproportionately on trails, drainages and fields (SAREnv Table 1:
linear features 25 % of finds, field 14 %, drainage 12 %, water 8 %). Without an OpenStreetMap
download, the demo draws a synthetic landscape (trails, a drainage, a lake, fields) and gives those
features a weight; with OSM data the same weights apply to real features.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

RINGS_KM = {
    ("temperate", "mountains"): (1.1, 3.1, 5.8, 18.3),
    ("temperate", "flat"): (0.6, 1.8, 3.2, 9.9),
    ("dry", "mountains"): (1.6, 3.2, 6.5, 19.3),
    ("dry", "flat"): (1.3, 2.1, 6.6, 13.1),
}
PCTS = (0.25, 0.50, 0.75, 0.95)
# Relative per-area weight of a cell on each feature (illustrative; 1.0 = neutral).
FEATURE_WEIGHT = {"trail": 3.0, "drainage": 2.5, "field": 1.5, "water": 0.15, "neutral": 1.0}


def fit_lognormal(rings_km):
    z = norm.ppf(PCTS)
    A = np.c_[np.ones(4), z]
    mu, sigma = np.linalg.lstsq(A, np.log(rings_km), rcond=None)[0]
    return float(mu), float(abs(sigma))


def lognormal_pdf(r_km, mu, sigma):
    r = np.clip(r_km, 1e-6, None)
    return np.exp(-((np.log(r) - mu) ** 2) / (2 * sigma ** 2)) / (r * sigma * np.sqrt(2 * np.pi))


def distance_prior(half_km, cell_m, mu, sigma, per_cell=True):
    """Prior over a square grid centred on the IPP. per_cell=False reproduces SAREnv's (no 1/2*pi*r)."""
    xs = (np.arange(-half_km * 1000, half_km * 1000, cell_m) + cell_m / 2) / 1000
    X, Y = np.meshgrid(xs, xs)
    r = np.hypot(X, Y)
    p = lognormal_pdf(r, mu, sigma)
    if per_cell:
        p = p / (2 * np.pi * np.maximum(r, cell_m / 2000))
    return p / p.sum(), r


def check_against_sarenv(env=("temperate", "mountains"), half_km=40.0, cell_m=100.0):
    """Share of map probability inside each published ring, ours vs SAREnv's per-cell formula.
    A correct map puts 25/50/75/95 % inside the rings (minus what falls off the grid)."""
    mu, sigma = fit_lognormal(RINGS_KM[env])
    out = {"rings_km": RINGS_KM[env], "target": PCTS, "mu": round(mu, 4), "sigma": round(sigma, 4)}
    for name, per_cell in (("this_project", True), ("sarenv_formula", False)):
        p, r = distance_prior(half_km, cell_m, mu, sigma, per_cell)
        out[name] = tuple(round(float(p[r <= k].sum()), 3) for k in RINGS_KM[env])
    return out


@dataclass
class World:
    prior: np.ndarray        # (H, W), sums to 1
    features: np.ndarray     # (H, W) int codes into FEATURE_NAMES
    visibility: np.ndarray   # (H, W) share of a person the thermal camera can see (canopy, 1 = open)
    cell_m: float
    half_m: float            # map spans [-half_m, half_m) in x (east) and y (north); IPP at (0, 0)

    def to_cell(self, xy):
        xy = np.asarray(xy, float)
        c = np.floor((xy + self.half_m) / self.cell_m).astype(int)
        return c[..., 1], c[..., 0]  # row (north index), col (east index)

    def cell_centre(self, row, col):
        return np.stack([col * self.cell_m - self.half_m + self.cell_m / 2,
                         row * self.cell_m - self.half_m + self.cell_m / 2], -1)

    @property
    def shape(self):
        return self.prior.shape


FEATURE_NAMES = ("neutral", "trail", "drainage", "field", "water")


def synthetic_landscape(n, cell_m, half_m, rng):
    """Trails, a drainage, a lake, fields and forest canopy, drawn procedurally for the demo."""
    feat = np.zeros((n, n), np.int8)
    yy, xx = np.mgrid[0:n, 0:n]
    X = xx * cell_m - half_m
    Y = yy * cell_m - half_m

    def polyline(pts, width_m, code):
        for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
            d = np.array([x1 - x0, y1 - y0]); L = np.hypot(*d) + 1e-9; d = d / L
            t = np.clip((X - x0) * d[0] + (Y - y0) * d[1], 0, L)
            dist = np.hypot(X - (x0 + t * d[0]), Y - (y0 + t * d[1]))
            feat[(dist <= width_m) & (feat != 4)] = code

    def wander(start, heading, steps, step_m, wiggle):
        pts, (x, y), h = [start], start, heading
        for _ in range(steps):
            h += rng.normal(0, wiggle); x += step_m * np.cos(h); y += step_m * np.sin(h); pts.append((x, y))
        return pts

    # lake and fields first, lines on top
    lx, ly = rng.uniform(-0.6, 0.6, 2) * half_m
    feat[np.hypot(X - lx, Y - ly) < rng.uniform(0.08, 0.14) * half_m] = 4
    for _ in range(4):
        fx, fy = rng.uniform(-0.8, 0.8, 2) * half_m
        feat[(np.abs(X - fx) < rng.uniform(80, 250)) & (np.abs(Y - fy) < rng.uniform(80, 250)) & (feat == 0)] = 3
    # the trail system passes through the IPP (a trailhead or car park)
    for h in rng.uniform(0, 2 * np.pi, 3):
        polyline(wander((0.0, 0.0), h, 40, half_m / 25, 0.25), 15, 1)
    polyline(wander((-half_m, rng.uniform(-0.5, 0.5) * half_m), 0.0, 60, half_m / 25, 0.15), 20, 2)
    # canopy: smooth random field, open over fields, water and trails
    noise = rng.normal(size=(n // 10 + 2, n // 10 + 2))
    from scipy.ndimage import zoom, gaussian_filter
    canopy = gaussian_filter(zoom(noise, 10, order=1)[:n, :n], 3)
    canopy = (canopy - canopy.min()) / (np.ptp(canopy) + 1e-9)
    vis = 1.0 - 0.75 * canopy            # 0.25 under the densest canopy, 1.0 in the open
    vis[np.isin(feat, (1, 3, 4))] = 1.0
    return feat, vis


def make_world(seed=0, half_km=3.0, cell_m=10.0, env=("temperate", "mountains"), terrain=True, terrain_power=1.0):
    """terrain_power raises the feature weights to a power: 1 = the default weights, 2 = trails and
    drainages matter much more (e.g. a hiker known to stay on trails)."""
    """The demo map: +/- half_km around the IPP (3 km covers the 50 % ring in temperate mountains)."""
    rng = np.random.default_rng(seed)
    mu, sigma = fit_lognormal(RINGS_KM[env])
    p, _ = distance_prior(half_km, cell_m, mu, sigma)
    n = p.shape[0]
    if terrain:
        feat, vis = synthetic_landscape(n, cell_m, half_km * 1000, rng)
        w = np.vectorize(lambda c: FEATURE_WEIGHT[FEATURE_NAMES[c]])(np.arange(len(FEATURE_NAMES)))[feat]
        p = p * w ** terrain_power
    else:
        feat, vis = np.zeros_like(p, np.int8), np.ones_like(p)
    return World(prior=p / p.sum(), features=feat, visibility=vis, cell_m=cell_m, half_m=half_km * 1000)


if __name__ == "__main__":
    import json
    print(json.dumps(check_against_sarenv(), indent=1))


def plot_prior(path, seed=0):
    """Heat map PNG: the demo prior with terrain, and the ring check against the published radii."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    w = make_world(seed)
    chk = check_against_sarenv()
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6), dpi=150, gridspec_kw={"width_ratios": [1.1, 1]})
    ext = [-w.half_m / 1000, w.half_m / 1000] * 2
    im = ax[0].imshow(np.log10(w.prior + 1e-12), origin="lower", extent=ext, cmap="inferno",
                      vmin=np.log10(w.prior.max()) - 3)
    ax[0].contour(np.where(w.features == 4, 1, 0), [0.5], colors="#3c8dd6", origin="lower", extent=ext, linewidths=1)
    for k, r in zip(PCTS[:2], RINGS_KM[("temperate", "mountains")][:2]):
        ax[0].add_patch(plt.Circle((0, 0), r, fill=False, ls="--", color="w", lw=.8))
        ax[0].text(r * .7, r * .72, f"{int(k * 100)}%", color="w", fontsize=8)
    ax[0].plot(0, 0, "w+", ms=10)
    ax[0].set(title="Prior: where the lost person is likely to be (log scale)", xlabel="km east of IPP", ylabel="km north")
    fig.colorbar(im, ax=ax[0], shrink=.8, label="log10 probability per 10 m cell")
    x = np.arange(4)
    ax[1].bar(x - .25, chk["target"], .25, label="Koester / ISRID rings", color="#8a8f98")
    ax[1].bar(x, chk["this_project"], .25, label="this map (f(r) / 2πr)", color="#ff5a36")
    ax[1].bar(x + .25, chk["sarenv_formula"], .25, label="SAREnv export formula (f(r) per cell)", color="#3c8dd6")
    ax[1].set_xticks(x, [f"≤{r} km" for r in chk["rings_km"]])
    ax[1].set(title="Share of probability inside each published ring", ylim=(0, 1))
    ax[1].legend(frameon=False, fontsize=8, loc="upper left")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)
    return chk
