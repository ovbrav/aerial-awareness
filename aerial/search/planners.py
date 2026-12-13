"""Three search planners behind one interface: reset(world, shared, drones, rng) and next_leg(drone, t).

lawnmower  The area is cut into equal-width strips, one per drone; each drone sweeps its strip in
           back-and-forth lines, starting at the IPP's row (so it is not a strawman that begins at a
           far corner). Proves full coverage; spends early minutes on low-probability ground.
spiral     Interleaved outward spirals from the IPP, one arm per drone, arms one track spacing apart.
           Fits a Koester prior that peaks at the IPP; ignores trails and drainages.
greedy     Each drone owns an equal share of *probability* (k-means on map blocks weighted by the
           remaining mass, re-split every 15 minutes) and flies to the block with the most remaining
           probability per second of travel. Because the shared map lowers every cell any drone has
           seen, drones stop chasing the same hotspot without extra code.
"""

from __future__ import annotations

import numpy as np

BLOCK = 5  # greedy plans over blocks of BLOCK x BLOCK cells (50 m at 10 m cells)


class Lawnmower:
    name = "lawnmower"

    def reset(self, world, shared, drones, rng):
        self.legs = {}
        half, n = world.half_m, len(drones)
        sp = drones[0].track_spacing
        for i, d in enumerate(drones):
            x0, x1 = -half + 2 * half * i / n + sp / 2, -half + 2 * half * (i + 1) / n - sp / 2
            north = np.arange(0.0, half, sp)
            south = np.arange(-sp, -half, -sp)
            rows, legs, flip = np.r_[north, south], [], False
            for k, y in enumerate(rows):
                if k == len(north):
                    flip = False  # coming back to the IPP row before sweeping south
                xs = (x1, x0) if flip else (x0, x1)
                legs.append([(xs[0], y), (xs[1], y)])
                flip = not flip
            self.legs[d.id] = legs

    def next_leg(self, d, t):
        return self.legs[d.id].pop(0) if self.legs[d.id] else [(0.0, 0.0)]


class Spiral:
    name = "spiral"

    def reset(self, world, shared, drones, rng):
        self.n, self.sp, self.half = len(drones), drones[0].track_spacing, world.half_m
        self.theta = {d.id: 0.0 for d in drones}

    def next_leg(self, d, t):
        pitch = self.n * self.sp                     # arms interleave, so neighbours are sp apart
        phase = 2 * np.pi * d.id / self.n
        th0 = self.theta[d.id]
        ths = th0 + np.arange(1, 41) * (2 * np.pi / 40)  # one revolution per leg
        r = pitch * ths / (2 * np.pi)
        self.theta[d.id] = float(ths[-1])
        pts = np.c_[r * np.cos(ths + phase), r * np.sin(ths + phase)]
        pts = pts[np.all(np.abs(pts) < self.half, 1)]
        return [tuple(p) for p in pts] or [(0.0, 0.0)]


class Greedy:
    name = "greedy"

    def __init__(self, resplit_s=900, dwell_s=5.0, candidates=150):
        self.resplit_s, self.dwell_s, self.candidates = resplit_s, dwell_s, candidates

    def reset(self, world, shared, drones, rng):
        self.w, self.shared, self.drones, self.rng = world, shared, drones, rng
        H, W = world.shape
        self.bh, self.bw = H // BLOCK, W // BLOCK
        bc = np.arange(self.bh) * BLOCK * world.cell_m - world.half_m + BLOCK * world.cell_m / 2
        BX, BY = np.meshgrid(bc, bc)
        self.centres = np.c_[BX.ravel(), BY.ravel()]
        self.last_split, self.region = -1e9, None

    def block_mass(self):
        m = self.shared.mass[: self.bh * BLOCK, : self.bw * BLOCK]
        return m.reshape(self.bh, BLOCK, self.bw, BLOCK).sum((1, 3)).ravel()

    def split(self, mass):
        """Equal share of probability per drone: weighted k-means on block centres."""
        from sklearn.cluster import KMeans
        keep = mass > mass.max() * 1e-4
        km = KMeans(len(self.drones), n_init=4, random_state=int(self.rng.integers(1 << 30)))
        km.fit(self.centres[keep], sample_weight=mass[keep])
        # assign every block (also the near-empty ones) to its nearest centre
        d = np.linalg.norm(self.centres[:, None] - km.cluster_centers_[None], axis=2)
        lab = d.argmin(1)
        # match clusters to drones by distance so a drone keeps roughly the same area after a re-split
        from scipy.optimize import linear_sum_assignment
        cost = np.linalg.norm(np.array([dr.xy for dr in self.drones])[:, None] - km.cluster_centers_[None], axis=2)
        rows, cols = linear_sum_assignment(cost)
        remap = {c: r for r, c in zip(rows, cols)}
        self.region = np.vectorize(remap.get)(lab)

    def next_leg(self, d, t):
        mass = self.block_mass()
        if t - self.last_split >= self.resplit_s:
            self.split(mass)
            self.last_split = t
        mine = self.region == d.id
        travel = np.linalg.norm(self.centres - d.xy, axis=1) / d.speed
        score = np.where(mine, mass / (travel + self.dwell_s), -1)
        # Look ahead: for the best candidates, count everything the camera sweeps on the way there,
        # not only the destination block, and pick the leg with the most probability per second.
        cand = np.argsort(-score)[: self.candidates]
        cand = cand[score[cand] > 0]
        if not len(cand):
            return [(0.0, 0.0)]
        size = BLOCK * self.w.cell_m
        best, best_v = cand[0], -1.0
        for k in cand:
            tgt = self.centres[k]
            L = float(np.linalg.norm(tgt - d.xy))
            n = max(1, int(L // size))
            pts = d.xy + (tgt - d.xy) * (np.arange(1, n + 1) / n)[:, None]
            bi = np.clip(((pts + self.w.half_m) // size).astype(int), 0, [self.bw - 1, self.bh - 1])
            ids = np.unique(bi[:, 1] * self.bw + bi[:, 0])
            v = mass[ids].sum() / (L / d.speed + self.dwell_s)
            if v > best_v:
                best, best_v = k, v
        return [tuple(self.centres[best])]


PLANNERS = {"lawnmower": Lawnmower, "spiral": Spiral, "greedy": Greedy}
