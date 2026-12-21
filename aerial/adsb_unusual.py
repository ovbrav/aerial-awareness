"""Unusual-aircraft-behaviour layer from one day of public ADS-B tracks (adsb.lol globe history, ODbL).

    python -m aerial.adsb_unusual                 # 2026-12-11, worldwide -> web/flights/
    python -m aerial.adsb_unusual --limit 3000    # quick test on the first 3,000 aircraft

Four explainable checks; every flag carries a plain-words reason:

  circling   net 1,440 degrees of turning (left cancels right) within 25 minutes, above 300 ft:
             the rule of Advisory Circular (MIT), the bot behind the LA circling accounts.
             Serpentine paths cancel out and are not caught; the loitering check covers some of them.
  loitering  stays within 5 km for 30 minutes while flying at real speed (40 kt or more):
             racetracks and figure-eights the circling check misses.
  emergency  squawk 7500 / 7600 / 7700 held for at least 60 seconds
             and 3 reports (single bad decodes happen). 7500 is labelled "code seen, not confirmed".
  fast_low   indicated airspeed above 270 kt (the 250 kt limit plus a 20 kt margin) below 10,000 ft for
             a minute. Aircraft that do not send indicated airspeed are skipped (ground speed carries the
             wind). "Fast for its altitude", never "illegal": controllers can waive the limit, rules differ
             outside the US, and military aircraft are exempt; airliners and military are labelled so.

Normal patterns are labelled, not hidden, so the map can say "circling, likely flight training":
near an airport or heliport (OurAirports), helicopter, training type, glider or balloon, likely ATC
holding (large aircraft or above 10,000 ft), survey grid (back-and-forth headings), and known police,
medical, government / coastguard / search-and-rescue, firefighting, survey, research, skydiving and
military aircraft (plane-alert-db, ODbL). Hotspots are built from flags with no normal label.

Privacy, by design: the layer flags behaviour, not people. No ICAO address, registration, callsign or
owner is written out; aircraft that ask for privacy (LADD, dbFlags & 8; PIA, dbFlags & 4) are treated
the same as everyone else, which already shows no identity. The data is a past day (no live following),
and README.md gives a removal route. Precision is measured by hand (web/flights/review.html), because
no published false-positive rate exists for these rules.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import math
import random
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("AA_DATA", Path.home() / "datasets/aerial-awareness"))
DAY = ROOT / "raw/adsb/data"
REPO = Path(__file__).resolve().parents[1]

STEP_S = 10                 # resample to one point per 10 s
GAP_S = 120                 # a gap longer than this starts a new segment
CIRCLE_DEG, CIRCLE_WIN_S, CIRCLE_MIN_ALT = 1440.0, 25 * 60, 300
LOITER_KM, LOITER_WIN_S, LOITER_MIN_KT = 5.0, 30 * 60, 40.0
EMERG_MIN_S, EMERG_MIN_PTS, EMERG_MERGE_S = 60, 3, 30 * 60
FAST_KT, FAST_ALT, FAST_MIN_S, FAST_MARGIN = 250, 10000, 60, 20
COOLDOWN_S = 30 * 60        # a new flag of the same kind needs 30 min since the last

CATEGORY = {"A1": "light aircraft", "A2": "small aircraft", "A3": "large aircraft", "A4": "high-vortex large",
            "A5": "heavy aircraft", "A6": "high performance", "A7": "rotorcraft", "B1": "glider",
            "B2": "balloon", "B4": "ultralight", "B6": "drone", "C1": "surface emergency vehicle"}
TRAINING_TYPES = {"C150", "C152", "C162", "C172", "C72R", "P28A", "P28B", "P28R", "PA28", "SR20", "SR22", "DA20", "DA40",
                  "DA42", "DV20", "PA44", "BE76", "C42", "TB10", "TB20", "G115", "RV7", "ATL", "AAT3", "C182", "P2002",
                  "PA38", "PIAT", "PIVI", "SLG2", "SLG4", "CH7A", "CH7B", "BL8", "AT3T", "TOBA", "C140", "J3"}
HELICOPTER_PREFIX = ("R22", "R44", "R66", "EN28", "EN48", "AS50", "AS55", "AS65", "AS3", "EC20", "EC30", "EC35", "EC45",
                     "EC55", "EC75", "H160", "H125", "B06", "B407", "B412", "B427", "B429", "B505", "A109", "A119", "A139",
                     "A169", "A189", "H500", "MD52", "MD60", "S76", "S92", "UH1", "H60", "BK17", "G2CA", "CABR", "AW09", "NH90")
MIL_TRAINER = {"KT1", "G12T", "TEX2", "PC21", "PC7", "T38", "HAWK", "M346", "L39", "T6", "TUCA", "SF26", "PC9", "K8"}
AIRLINER_PREFIX = ("A31", "A32", "A33", "A34", "A35", "A38", "A2", "B37", "B38", "B39", "B73", "B74", "B75", "B76", "B77",
                   "B78", "BCS", "CRJ", "E17", "E19", "E29", "E75", "DH8", "AT4", "AT7", "MD8", "MD9", "B71", "A22", "SU95")
PLANE_ALERT_LABEL = {
    "Police Forces": "police", "UK National Police Air Service": "police", "Flying Doctors": "medical",
    "Governments": "government", "Quango": "government", "Coastguard": "coastguard / search and rescue",
    "CAP": "coastguard / search and rescue", "Aerial Firefighter": "firefighting", "Fire Fighting": "firefighting",
    "Ptolemy would be proud": "survey / mapping", "Climate Crisis": "research", "Jump Johnny Jump": "skydiving",
    "Aerobatic Teams": "aerobatics", "Gas Bags": "balloon / airship", "Dogs with Jobs": "working aircraft",
    "USAF": "military", "Other Air Forces": "military", "Toy Soldiers": "military", "United States Navy": "military",
    "GAF": "military", "United States Marine Corps": "military", "RAF": "military", "Army Air Corps": "military",
    "Other Navies": "military", "Royal Navy Fleet Air Arm": "military", "Special Forces": "military",
    "Gunship": "military", "Ukraine": "military", "Zoomies": "military"}


# ------------------------------------------------------------------ reference data
_AIRPORTS = _PLANE_ALERT = None


def airports():
    global _AIRPORTS
    if _AIRPORTS is None:
        _AIRPORTS = defaultdict(list)
        with open(ROOT / "raw/ourairports/airports.csv", newline="") as f:
            for r in csv.DictReader(f):
                if r["type"] in ("small_airport", "medium_airport", "large_airport", "heliport", "seaplane_base"):
                    la, lo = float(r["latitude_deg"]), float(r["longitude_deg"])
                    _AIRPORTS[(int(la * 10), int(lo * 10))].append((la, lo, r["type"]))
    return _AIRPORTS


def plane_alert():
    global _PLANE_ALERT
    if _PLANE_ALERT is None:
        _PLANE_ALERT = {}
        with open(ROOT / "raw/plane-alert-db/plane-alert-db.csv", newline="") as f:
            for r in csv.DictReader(f):
                lab = PLANE_ALERT_LABEL.get(r["Category"])
                if lab:
                    _PLANE_ALERT[r["$ICAO"].strip().lower()] = lab
    return _PLANE_ALERT


def km(lat1, lon1, lat2, lon2):
    p = math.pi / 180
    a = math.sin((lat2 - lat1) * p / 2) ** 2 + math.cos(lat1 * p) * math.cos(lat2 * p) * math.sin((lon2 - lon1) * p / 2) ** 2
    return 12742 * math.asin(math.sqrt(min(1.0, a)))


def nearest_airport(lat, lon, km_max=5.0):
    grid, best = airports(), None
    ci, cj = int(lat * 10), int(lon * 10)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            for la, lo, kind in grid.get((ci + di, cj + dj), []):
                d = km(lat, lon, la, lo)
                lim = min(2.0, km_max) if kind == "heliport" else km_max
                if d <= lim and (best is None or d < best[0]):
                    best = (d, kind)
    return best


# ------------------------------------------------------------------ loading
def load(path: Path):
    with gzip.open(path, "rt") as f:
        j = json.load(f)
    t0 = j["timestamp"]
    rows, cat, squawk, emerg = [], j.get("category"), None, None
    sq_runs = []                                  # (code, t) for every report carrying an emergency
    for r in j.get("trace", []):
        info = r[8] if len(r) > 8 and isinstance(r[8], dict) else None
        if info:
            cat = info.get("category", cat)
            squawk = info.get("squawk", squawk)
            emerg = info.get("emergency", emerg)
        t, lat, lon, alt, gs, trk = t0 + r[0], r[1], r[2], r[3], r[4], r[5]
        if lat is None:
            continue
        # squawk codes only: in the first review pass the readsb emergency field alone ("downed",
        # "minfuel", "reserved") stayed set for hours on ordinary airliners, so it is not trusted by itself
        code = squawk if squawk in ("7500", "7600", "7700") else None
        if code:
            sq_runs.append((code, t, lat, lon))
        if alt == "ground" or alt is None or gs is None or trk is None:
            continue
        ias = r[12] if len(r) > 12 else None
        new_leg = bool(r[6] & 2) if isinstance(r[6], int) else False
        rows.append((t, lat, lon, float(alt), float(gs), float(trk), ias if ias is not None else np.nan, new_leg))
    meta = {"category": CATEGORY.get(cat, cat or "unknown"), "type": j.get("t"), "db_flags": j.get("dbFlags", 0) or 0,
            "icao": str(j.get("icao", "")).lower(), "lifeguard": emerg == "lifeguard"}
    return rows, meta, sq_runs


def resample(rows):
    """One point per STEP_S seconds; returns arrays split into segments at gaps and new legs."""
    if not rows:
        return []
    a = np.array([r[:7] for r in rows], float)
    legs = np.array([r[7] for r in rows])
    keep = np.r_[True, np.diff(np.floor(a[:, 0] / STEP_S)) > 0]
    a, legs = a[keep], legs[keep]
    cut = np.flatnonzero((np.diff(a[:, 0]) > GAP_S) | legs[1:]) + 1
    return [s for s in np.split(a, cut) if len(s) >= 10]


# ------------------------------------------------------------------ checks
def runs(mask):
    """(start, end) index pairs of True runs."""
    d = np.diff(np.r_[0, mask.astype(int), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1))


def circling(seg):
    t, trk, alt = seg[:, 0], seg[:, 5], seg[:, 3]
    turn = np.r_[0, (np.diff(trk) + 180) % 360 - 180]
    C = np.cumsum(turn)
    i0 = np.searchsorted(t, t - CIRCLE_WIN_S)
    net = C - C[i0]
    hit = (np.abs(net) >= CIRCLE_DEG) & (alt >= CIRCLE_MIN_ALT)
    out = []
    for a, b in runs(hit):
        s = i0[a]
        recent = (t >= t[a] - 180) & (t <= t[a])
        out.append({"i0": int(s), "i1": int(b), "turns": round(float(np.abs(net[a:b + 1]).max()) / 360, 1),
                    "clat": float(seg[recent, 1].mean()), "clon": float(seg[recent, 2].mean()),
                    "reason": f"net {abs(net[a:b + 1]).max():.0f} degrees of turning in 25 min"})
    return out


def loitering(seg):
    t, lat, lon, gs = seg[:, 0], seg[:, 1], seg[:, 2], seg[:, 4]
    n = int(LOITER_WIN_S / STEP_S)
    if len(seg) < n:
        return []
    from numpy.lib.stride_tricks import sliding_window_view as sw
    la, lo = sw(lat, n), sw(lon, n)
    clat, clon = la.mean(1), lo.mean(1)
    dy = (la - clat[:, None]) * 111.2
    dx = (lo - clon[:, None]) * 111.2 * np.cos(np.radians(clat))[:, None]
    rad = np.sqrt(dx ** 2 + dy ** 2).max(1)
    full = (t[n - 1:] - t[: len(t) - n + 1]) <= LOITER_WIN_S + 2 * STEP_S   # window really spans ~30 min of data
    hit = (rad <= LOITER_KM) & (sw(gs, n).mean(1) >= LOITER_MIN_KT) & full
    out = []
    for a, b in runs(hit):
        out.append({"i0": int(a), "i1": int(b + n - 1), "clat": float(clat[a:b + 1].mean()), "clon": float(clon[a:b + 1].mean()),
                    "minutes": round(float(t[b + n - 1] - t[a]) / 60), "radius_km": round(float(rad[a:b + 1].max()), 1),
                    "reason": f"stayed within {rad[a:b + 1].max():.1f} km for {(t[b + n - 1] - t[a]) / 60:.0f} min"})
    return out


def fast_low(seg):
    t, alt, gs, ias = seg[:, 0], seg[:, 3], seg[:, 4], seg[:, 6]
    # only indicated airspeed is honest here: ground speed carries the wind. FAST_MARGIN absorbs rounding
    # and gusts, so a flag means clearly over the limit, not grazing it.
    speed = ias
    hit = (alt < FAST_ALT) & (alt > 1000) & (speed > FAST_KT + FAST_MARGIN)
    out = []
    for a, b in runs(hit):
        if t[b] - t[a] >= FAST_MIN_S:
            src = "indicated"
            out.append({"i0": int(a), "i1": int(b), "clat": float(seg[a:b + 1, 1].mean()), "clon": float(seg[a:b + 1, 2].mean()),
                        "reason": f"about {np.median(speed[a:b + 1]):.0f} kt ({src}) below 10,000 ft for {(t[b] - t[a]) / 60:.0f} min"})
    return out


def emergencies(sq_runs):
    out, by = [], defaultdict(list)
    for code, t, la, lo in sq_runs:
        by[code].append((t, la, lo))
    for code, pts in by.items():
        pts.sort()
        start = 0
        for k in range(1, len(pts) + 1):
            if k == len(pts) or pts[k][0] - pts[k - 1][0] > EMERG_MERGE_S:
                run = pts[start:k]
                if len(run) >= EMERG_MIN_PTS and run[-1][0] - run[0][0] >= EMERG_MIN_S:
                    name = {"7500": "unlawful interference: code seen, not confirmed", "7600": "radio failure",
                            "7700": "general emergency"}.get(code, code)
                    out.append({"code": code, "t0": run[0][0], "t1": run[-1][0], "clat": run[0][1], "clon": run[0][2],
                                "reason": f"{'squawk ' + code if code.isdigit() else 'emergency: ' + code} ({name}) for {(run[-1][0] - run[0][0]) / 60:.0f} min"})
                start = k
    return out


def jitter(seg):
    """Share of 10-second steps that turn more than 90 degrees. A standard-rate turn is 30 degrees per
    10 s, so a lot of these means the positions or track are jumping, not the aircraft."""
    turn = np.abs((np.diff(seg[:, 5]) + 180) % 360 - 180)
    return float((turn > 90).mean()) if len(turn) else 0.0


def survey_grid(seg):
    """Back-and-forth straight legs: most headings on one line (h or h+180)."""
    h = np.round((seg[:, 5] % 180) / 10).astype(int) % 18
    c = np.bincount(h, minlength=18)
    top = max(c[k] + c[(k + 1) % 18] for k in range(18))
    return top / max(1, len(h)) >= 0.6 and np.abs(np.diff(seg[:, 5])).max(initial=0) > 120


# ------------------------------------------------------------------ labels
def labels(kind, ev, seg, meta):
    lab = []
    near = nearest_airport(ev["clat"], ev["clon"], 2.5 if kind == "circling" else 5.0)
    if not near and seg is not None and kind in ("circling", "loitering"):
        # pattern work: the loops pass over a runway even when their centre does not
        for la, lo in seg[ev["i0"]:ev["i1"] + 1:6, 1:3]:
            near = nearest_airport(la, lo, 1.5)
            if near:
                break
    if near:
        lab.append("heliport nearby" if near[1] == "heliport" else "near an airport")
    if meta["category"] == "rotorcraft" or (meta["type"] or "").upper().startswith(HELICOPTER_PREFIX):
        lab.append("helicopter")
    if meta["category"] in ("glider", "balloon"):
        lab.append(meta["category"])
    if (meta["type"] or "").upper() in TRAINING_TYPES and kind in ("circling", "loitering"):
        lab.append("training type")
    if (meta["type"] or "").upper() in MIL_TRAINER and kind in ("circling", "loitering"):
        lab.append("military trainer")
    if kind in ("circling", "loitering") and (meta["category"] in ("large aircraft", "heavy aircraft", "high-vortex large")
                                              or (meta["type"] or "").upper().startswith(AIRLINER_PREFIX)
                                              or (seg is not None and np.median(seg[ev["i0"]:ev["i1"] + 1, 3]) > 10000)):
        lab.append("likely ATC holding")
    if kind in ("circling", "loitering") and seg is not None and jitter(seg[ev["i0"]:ev["i1"] + 1]) > 0.15:
        lab.append("noisy positions")
    if kind == "loitering" and seg is not None and survey_grid(seg[ev["i0"]:ev["i1"] + 1]):
        lab.append("survey grid")
    if meta["lifeguard"]:
        lab.append("medical")
    pa = plane_alert().get(meta["icao"].lstrip("~"))
    if pa:
        lab.append(pa)
    if kind == "fast_low" and meta["db_flags"] & 1 and "military" not in lab:
        lab.append("military")
    if kind == "fast_low" and (meta["category"] in ("large aircraft", "heavy aircraft", "high-vortex large")
                               or (meta["type"] or "").upper().startswith(AIRLINER_PREFIX)):
        lab.append("airliner (limit often waived by ATC)")
    return lab


CHECKS = [("circling", circling), ("loitering", loitering)]


def process(path: str, fast: bool = False):
    try:
        rows, meta, sq_runs = load(Path(path))
    except Exception:
        return []
    out = []
    for seg in resample(rows):
        for kind, fn in CHECKS + ([("fast_low", fast_low)] if fast else []):
            last = -1e18
            for ev in fn(seg):
                if seg[ev["i0"], 0] - last < COOLDOWN_S:
                    continue
                last = seg[ev["i1"], 0]
                s = seg[ev["i0"]: ev["i1"] + 1]
                step = max(1, len(s) // 80)
                lab = labels(kind, ev, seg, meta)
                out.append({"kind": kind, "lat": round(ev["clat"], 4), "lon": round(ev["clon"], 4),
                            "start": float(s[0, 0]), "end": float(s[-1, 0]), "alt_ft": int(np.median(s[:, 3])),
                            "speed_kt": int(np.median(s[:, 4])), "category": meta["category"], "aircraft_type": meta["type"],
                            "reason": ev["reason"], "labels": lab, "likely_normal": bool(lab),
                            "track": [[round(float(x), 4), round(float(y), 4)] for y, x in s[::step, 1:3]]})
    for ev in emergencies(sq_runs):
        lab = labels("emergency", ev, None, meta)
        out.append({"kind": "emergency", "lat": round(ev["clat"], 4), "lon": round(ev["clon"], 4), "start": ev["t0"], "end": ev["t1"],
                    "category": meta["category"], "aircraft_type": meta["type"], "reason": ev["reason"], "code": ev["code"],
                    "labels": lab, "likely_normal": False, "track": []})
    return out


def hotspots(events, cell_deg=0.25):
    grid = defaultdict(list)
    for e in events:
        grid[(round(e["lat"] / cell_deg), round(e["lon"] / cell_deg))].append(e)
    spots = []
    for evs in grid.values():
        if len(evs) < 2:
            continue
        spots.append({"lat": round(sum(e["lat"] for e in evs) / len(evs), 3), "lon": round(sum(e["lon"] for e in evs) / len(evs), 3),
                      "events": len(evs), "kinds": dict(Counter(e["kind"] for e in evs)),
                      "categories": sorted({e["category"] for e in evs}), "first": min(e["start"] for e in evs),
                      "last": max(e["end"] for e in evs)})
    return sorted(spots, key=lambda s: -s["events"])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="world-2026-12-11")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--review", type=int, default=50, help="random flags written out for hand review")
    ap.add_argument("--seed", type=int, default=2, help="review sample seed; pass 1 used seed 1 before tuning")
    ap.add_argument("--fast-low", action="store_true", help="also run the fast-for-altitude check (0 of 14 hand-reviewed flags were unusual)")
    a = ap.parse_args(argv)
    files = sorted(str(p) for p in (DAY / "traces").rglob("trace_full_*.json"))
    if a.limit:
        files = files[: a.limit]
    events = []
    with ProcessPoolExecutor(a.workers) as ex:
        for k, ev in enumerate(ex.map(partial(process, fast=a.fast_low), files, chunksize=128)):
            events += ev
            if k % 10000 == 0:
                print(f"{k}/{len(files)} aircraft, {len(events)} flags", flush=True)
    flagged = [e for e in events if not e["likely_normal"]]
    spots = hotspots([e for e in flagged if e["kind"] in ("circling", "loitering")])
    out = REPO / "web/flights"
    out.mkdir(parents=True, exist_ok=True)
    feats = [{"type": "Feature", "geometry": {"type": "Point", "coordinates": [e["lon"], e["lat"]]},
              "properties": {k: v for k, v in e.items() if k not in ("lat", "lon", "track")}} for e in events]
    feats += [{"type": "Feature", "geometry": {"type": "Point", "coordinates": [s["lon"], s["lat"]]},
               "properties": {"kind": "hotspot", **{k: v for k, v in s.items() if k not in ("lat", "lon")}}} for s in spots]
    (out / f"{a.name}.geojson").write_text(json.dumps({"type": "FeatureCollection",
        "license": "ODbL-1.0. Derived from adsb.lol globe history 2026-12-11 (ODbL), plane-alert-db (ODbL) and OurAirports (public domain)",
        "features": feats}, separators=(",", ":")))
    table = defaultdict(lambda: {"flags": 0, "likely_normal": 0})
    lab_counts = Counter()
    for e in events:
        table[e["kind"]]["flags"] += 1
        table[e["kind"]]["likely_normal"] += e["likely_normal"]
        lab_counts.update(e["labels"])
    summary = {"aircraft_files": len(files), "flags": len(events), "unexplained": len(flagged), "hotspots": len(spots),
               "by_kind": dict(table), "labels": dict(lab_counts.most_common()),
               "rules": {"circling": "net 1440 deg in 25 min above 300 ft", "loitering": "within 5 km for 30 min at 40+ kt",
                         "emergency": "squawk 7500/7600/7700 for 60+ s and 3+ reports", "fast_low": "indicated airspeed >270 kt below 10,000 ft for 60+ s"},
               "top_hotspots": spots[:10]}
    rev = REPO / "results/flights/precision_review.json"
    if rev.exists():
        p2 = json.loads(rev.read_text())["pass2"]["by_kind"]
        summary["precision"] = {"n": sum(v["n"] for v in p2.values()), "by_kind": p2}
    (out / f"{a.name}.summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out / "index.json").write_text(json.dumps(sorted(p.name for p in out.glob("*.geojson"))))
    # hand-review sample: unexplained flags first (they are what the map shows), stratified by kind
    rng = random.Random(a.seed)
    pool = defaultdict(list)
    for e in flagged:
        pool[e["kind"]].append(e)
    sample = []
    for kind, n in (("circling", 25), ("loitering", 15), ("emergency", 10), ("fast_low", 7 if a.fast_low else 0)):
        sample += rng.sample(pool[kind], min(n, len(pool[kind])))
    (out / "review_sample.json").write_text(json.dumps([{"id": i, **e} for i, e in enumerate(sample[: a.review])], separators=(",", ":")))
    print(json.dumps({k: v for k, v in summary.items() if k != "top_hotspots"}, indent=1))


if __name__ == "__main__":
    main()
