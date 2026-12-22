"""A 2D multi-drone search simulator with one shared probability map.

Fast sensor mode (this file): a person inside a drone's footprint is detected with probability
recall x visibility on each look (one look per second). False alarms come in two kinds, because they
need different fixes:
  * random noise: a Poisson count per look at random places (default 0.05 per look, an assumption for
    what is left after the in-video tracker; the demo clip showed 0.7 false boxes per frame at 10 fps
    *before* the alarm layer, and most of those were the same few warm objects frame after frame)
  * steady decoys: sun-warmed rocks (about 8 per km2) and animals (about 1 per km2), each called
    "person" on a share of looks. They come back on every pass, so two-look voting cannot remove them. It runs a whole search in about a second, so planners can be compared over many
random searches. Image mode (real thermal frames through the real detector) plugs in at sense().

Search theory (US Coast Guard, Theory of Search, Frost 1996): after a look with probability of
detection POD, the probability of area of every seen cell becomes POA x (1 - POD). The map is kept
unnormalised as "remaining mass", so 1 - remaining = cumulative probability of success (POS) so far.

Design rule: drones search places. Nothing here follows a person; detections become map positions.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from aerial.search.prior import World


@dataclass
class Target:
    xy: np.ndarray
    kind: str                 # "person", "animal" or "rock"
    visibility: float
    found_at: float | None = None


@dataclass
class Detection:
    t: float
    drone: int
    pass_id: int
    xy: np.ndarray            # map position in metres (east, north)
    score: float
    truth: str                # "person", "animal" or "noise": known to the simulator only, for scoring


@dataclass
class Drone:
    id: int
    xy: np.ndarray
    alt: float = 60.0
    hfov_deg: float = 45.0
    speed: float = 10.0       # m/s, a fair multirotor search speed
    route: list = field(default_factory=list)
    flown_m: float = 0.0
    pass_id: int = 0          # increments every time the planner gives a new leg

    @property
    def half_w(self):         # half the footprint width on flat ground, metres
        return self.alt * np.tan(np.radians(self.hfov_deg) / 2)

    @property
    def track_spacing(self):  # 20 % overlap between neighbouring passes
        return 2 * self.half_w * 0.8


class SharedMap:
    """The one map every drone reads and writes: remaining probability mass, looks per cell, detections."""

    def __init__(self, world: World):
        self.w = world
        self.mass = world.prior.astype(np.float64).copy()
        self.looks = np.zeros(world.shape, np.int16)
        self.detections: list[Detection] = []

    def footprint(self, xy, half_w):
        """Cells whose centres are inside the footprint (a cell only half under it is not counted as seen)."""
        w = self.w
        lo = np.ceil((np.asarray(xy) - half_w + w.half_m) / w.cell_m - 0.5).astype(int)
        hi = np.floor((np.asarray(xy) + half_w + w.half_m) / w.cell_m - 0.5).astype(int)
        H, W = w.shape
        return slice(max(0, lo[1]), min(H, hi[1] + 1)), slice(max(0, lo[0]), min(W, hi[0] + 1))

    def look(self, xy, half_w, recall):
        rs, cs = self.footprint(xy, half_w)
        pod = recall * self.w.visibility[rs, cs]
        self.mass[rs, cs] *= 1.0 - pod
        self.looks[rs, cs] += 1

    @property
    def pos(self):            # cumulative probability of success so far
        return 1.0 - float(self.mass.sum())


DECOY_RATE = {"person": 1.0, "animal": 0.3, "rock": 0.15}   # share of looks the detector says "person"


def place_targets(world: World, rng, n_people=1, off_prior=0.2, animals_per_km2=1.0, rocks_per_km2=8.0):
    """People sampled from the prior (so the prior is honest), some placed anywhere (so it can be wrong)."""
    H, W = world.shape
    flat = world.prior.ravel()
    out = []
    for _ in range(n_people):
        if rng.random() < off_prior:
            r, c = rng.integers(0, H), rng.integers(0, W)
        else:
            r, c = np.unravel_index(rng.choice(flat.size, p=flat), world.shape)
        xy = world.cell_centre(r, c) + rng.uniform(-world.cell_m / 2, world.cell_m / 2, 2)
        out.append(Target(xy, "person", float(world.visibility[r, c])))
    km2 = (2 * world.half_m / 1000) ** 2
    for kind, dens in (("animal", animals_per_km2), ("rock", rocks_per_km2)):
        for _ in range(rng.poisson(dens * km2)):
            r, c = rng.integers(0, H), rng.integers(0, W)
            vis = float(world.visibility[r, c]) if kind == "animal" else 1.0 if world.features[r, c] != 4 else 0.0
            out.append(Target(world.cell_centre(r, c), kind, vis))
    return out


class CorrelatedLooks:
    """Optional dependence between repeat looks at the same person (Gaussian copula); default off.

    A look detects the person when z = sqrt(rho)*u + sqrt(1-rho)*e < Phi^-1(p), where p is the usual
    recall x visibility, e = Phi^-1(r) with r the same uniform draw the independent model uses (so the main
    random stream, and with it the worlds and the paths, is consumed exactly as before), and u comes from a
    separate stream. Each look keeps detection probability p; only the dependence changes. rho = 0 gives
    the independent model exactly. Modes: "person" draws one u per person for the whole search, shared by
    all drones (the pessimistic end); "pass" redraws u when the person has not been looked at for gap_s
    seconds or a different drone looks. Only people are correlated; decoys and noise are unchanged, and the
    planners' map update still assumes independent looks.
    """

    def __init__(self, mode: str, rho: float, seed: int, gap_s: float = 60.0):
        from statistics import NormalDist

        assert mode in ("person", "pass") and 0.0 <= rho <= 1.0
        self.mode, self.rho, self.gap_s = mode, rho, gap_s
        self.a, self.b = float(np.sqrt(rho)), float(np.sqrt(1.0 - rho))
        self.rng = np.random.default_rng([seed, 7_919])    # separate stream for the shared component u
        self.nd = NormalDist()
        self.state = {}                                     # id(target) -> [u, last look t, last drone]

    def detect(self, tg, drone_id, t, r, p):
        if p <= 0.0:
            return False
        if p >= 1.0:
            return True
        st = self.state.get(id(tg))
        if st is None or (self.mode == "pass" and (t - st[1] > self.gap_s or drone_id != st[2])):
            st = [float(self.rng.standard_normal()), t, drone_id]
            self.state[id(tg)] = st
        st[1], st[2] = t, drone_id
        if self.rho == 0.0:
            return r < p
        e = self.nd.inv_cdf(min(max(r, 1e-12), 1 - 1e-12))
        return self.a * st[0] + self.b * e < self.nd.inv_cdf(p)


def sense_fast(drone: Drone, targets, shared: SharedMap, t, rng, recall=0.8, fa_rate=0.05, loc_err_m=3.0,
               corr: CorrelatedLooks | None = None):
    """One look: update the shared map and return detections (in map metres, with a few metres of error)."""
    shared.look(drone.xy, drone.half_w, recall)
    dets = []
    for tg in targets:
        if np.all(np.abs(tg.xy - drone.xy) < drone.half_w):
            p = recall * tg.visibility * DECOY_RATE[tg.kind]
            r = rng.random()
            hit = corr.detect(tg, drone.id, t, r, p) if (corr is not None and tg.kind == "person") else r < p
            if hit:
                dets.append(Detection(t, drone.id, drone.pass_id, tg.xy + rng.normal(0, loc_err_m, 2),
                                      float(rng.uniform(0.4, 0.95)), tg.kind))
                if tg.kind == "person" and tg.found_at is None:
                    tg.found_at = t
    for _ in range(rng.poisson(fa_rate)):
        xy = drone.xy + rng.uniform(-drone.half_w, drone.half_w, 2)
        dets.append(Detection(t, drone.id, drone.pass_id, xy, float(rng.uniform(0.3, 0.6)), "noise"))
    shared.detections.extend(dets)
    return dets


def fly(drone: Drone, dt):
    """Advance along the route by speed*dt metres; pops waypoints as they are reached."""
    budget = drone.speed * dt
    while budget > 0 and drone.route:
        d = drone.route[0] - drone.xy
        L = float(np.hypot(*d))
        if L <= budget:
            drone.xy = drone.route.pop(0).astype(float); budget -= L; drone.flown_m += L
        else:
            drone.xy = drone.xy + d / L * budget; drone.flown_m += budget; budget = 0


def run_search(world: World, planner, n_drones=3, minutes=120, seed=0, dt=1.0, recall=0.8,
               fa_rate=0.05, record_every=60, on_step=None, off_prior=0.2, look_corr=None, alt_m=60.0):
    """Simulate one search. Returns a curve of POS and people found over time, plus the shared map.

    look_corr: None (independent looks, the default) or (mode, rho) for CorrelatedLooks."""
    rng = np.random.default_rng(seed)
    corr = None if look_corr is None else CorrelatedLooks(look_corr[0], look_corr[1], seed)
    targets = place_targets(world, rng, off_prior=off_prior)
    shared = SharedMap(world)
    drones = [Drone(i, np.zeros(2), alt=alt_m) for i in range(n_drones)]   # all launch at the IPP
    planner.reset(world, shared, drones, rng)
    curve, t, end = [], 0.0, minutes * 60
    while t <= end:
        for d in drones:
            if not d.route:
                d.route = [np.asarray(p, float) for p in planner.next_leg(d, t)]
                d.pass_id += 1
            fly(d, dt)
            sense_fast(d, targets, shared, t, rng, recall, fa_rate, corr=corr)
        if on_step:
            on_step(t, drones, shared)
        if int(t) % record_every == 0:
            people = [tg for tg in targets if tg.kind == "person"]
            curve.append((t / 60, shared.pos, sum(tg.found_at is not None for tg in people) / len(people)))
        t += dt
    found = [tg.found_at for tg in targets if tg.kind == "person"]
    return {"curve": np.array(curve), "found_at_s": found, "shared": shared, "drones": drones, "targets": targets}
