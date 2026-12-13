"""Flight-data layer: find aircraft that circle or loiter, from one day of public ADS-B tracks.

    python -m aerial.adsb_loiter                       # all of 2026-12-11, worldwide
    python -m aerial.adsb_loiter --bbox -125,32,-114,42 --name california

Why it matters for search and rescue: aircraft circling one spot are often a search, a fire, a
medical evacuation or an incident on the ground. Several different aircraft circling the same area
on the same day is a stronger signal still, so events are also grouped into hotspots.

Most circling is ordinary: training circuits at airports and air-traffic holding patterns. Each event
is checked against every open airport and heliport (OurAirports, public domain) and flagged
near_airport (within 5 km, 2 km for heliports) or atc_hold_likely (airliner category or above
10,000 ft). Hotspots are built only from the remaining "unexplained" loiters.

A loiter event is a stretch of airborne flight where, inside a 20-minute window, the aircraft turns
through at least two full circles (720 degrees of heading change) while staying within 8 km of the
window's centre. Emergency squawks (7700 general, 7600 radio failure, 7500 hijack) are reported too.

Privacy: output contains no aircraft identifiers (no ICAO address, registration or callsign), only
the emitter category (light aircraft, rotorcraft, ...), times, positions and the shape of the orbit.
Hotspots are the useful product; individual aircraft are not.

Data: adsb.lol globe history, Open Database License 1.0. Outputs derived from it are published under
the same license (see DATASETS.md).
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path.home() / "datasets/aerial-awareness"
DAY = ROOT / "raw/adsb/data"
WINDOW_S, MIN_TURN, MAX_RADIUS_KM, MIN_SPEED_KT = 20 * 60, 720.0, 8.0, 40.0
GAP_S = 15 * 60
CATEGORY = {"A1": "light aircraft", "A2": "small aircraft", "A3": "large aircraft", "A4": "high-vortex large",
            "A5": "heavy aircraft", "A6": "high performance", "A7": "rotorcraft", "B1": "glider",
            "B2": "balloon", "B4": "ultralight", "B6": "drone", "C1": "surface emergency vehicle"}


def km(lat1, lon1, lat2, lon2):
    p = math.pi / 180
    a = math.sin((lat2 - lat1) * p / 2) ** 2 + math.cos(lat1 * p) * math.cos(lat2 * p) * math.sin((lon2 - lon1) * p / 2) ** 2
    return 12742 * math.asin(math.sqrt(min(1.0, a)))


def load(path: Path):
    with gzip.open(path, "rt") as f:
        j = json.load(f)
    t0, pts, cat, squawks = j["timestamp"], [], None, {}
    for row in j.get("trace", []):
        t, lat, lon, alt, gs, trk = row[0], row[1], row[2], row[3], row[4], row[5]
        info = row[8] if len(row) > 8 and isinstance(row[8], dict) else {}
        cat = info.get("category", cat)
        if info.get("squawk") in ("7500", "7600", "7700") and info["squawk"] not in squawks and lat is not None:
            squawks[info["squawk"]] = (info["squawk"], t0 + t, lat, lon)  # first report per code only
        if alt == "ground" or alt is None or lat is None or trk is None or gs is None:
            continue
        pts.append((t0 + t, lat, lon, alt, gs, trk))
    if not cat:
        cat = j.get("category")
    return pts, cat, list(squawks.values())


def loiters(pts):
    """Yield (start, end, centre_lat, centre_lon, turns, mean_alt_ft, radius_km) for each loiter event."""
    out, i, n = [], 0, len(pts)
    while i < n - 3:
        turn, j, prev = 0.0, i + 1, pts[i][5]
        while j < n and pts[j][0] - pts[i][0] <= WINDOW_S and pts[j][0] - pts[j - 1][0] < GAP_S:
            d = (pts[j][5] - prev + 540) % 360 - 180
            turn += d
            prev = pts[j][5]
            if abs(turn) >= MIN_TURN:
                seg = pts[i : j + 1]
                clat = sum(p[1] for p in seg) / len(seg)
                clon = sum(p[2] for p in seg) / len(seg)
                rad = max(km(clat, clon, p[1], p[2]) for p in seg)
                spd = sum(p[4] for p in seg) / len(seg)
                if rad <= MAX_RADIUS_KM and spd >= MIN_SPEED_KT:
                    # extend while the aircraft keeps circling near the same centre
                    k = j
                    while k + 1 < n and pts[k + 1][0] - pts[k][0] < GAP_S and km(clat, clon, pts[k + 1][1], pts[k + 1][2]) <= MAX_RADIUS_KM * 1.25:
                        d = (pts[k + 1][5] - prev + 540) % 360 - 180
                        turn += d
                        prev = pts[k + 1][5]
                        k += 1
                    seg = pts[i : k + 1]
                    out.append((seg[0][0], seg[-1][0], round(clat, 4), round(clon, 4), round(abs(turn) / 360, 1),
                                round(sum(p[3] for p in seg if isinstance(p[3], (int, float))) / len(seg)), round(rad, 2)))
                    i = k
                break
            j += 1
        i += 1
    return out


def process(path: str):
    try:
        pts, cat, squawks = load(Path(path))
    except Exception:
        return [], []
    ev = [explain(dict(start=s, end=e, lat=la, lon=lo, turns=tu, alt_ft=al, radius_km=r,
               category=CATEGORY.get(cat, cat or "unknown"))) for s, e, la, lo, tu, al, r in loiters(pts)]
    sq = [dict(squawk=s, time=t, lat=la, lon=lo, category=CATEGORY.get(cat, cat or "unknown")) for s, t, la, lo in squawks]
    return ev, sq


_AIRPORTS = None


def airports():
    """Grid of open airports and heliports (OurAirports, public domain), 0.1 degree cells."""
    global _AIRPORTS
    if _AIRPORTS is None:
        import csv
        _AIRPORTS = defaultdict(list)
        with open(ROOT / "raw/ourairports/airports.csv", newline="") as f:
            for r in csv.DictReader(f):
                if r["type"] in ("small_airport", "medium_airport", "large_airport", "heliport", "seaplane_base"):
                    la, lo = float(r["latitude_deg"]), float(r["longitude_deg"])
                    _AIRPORTS[(int(la * 10), int(lo * 10))].append((la, lo, r["type"]))
    return _AIRPORTS


def explain(e):
    """Mark loiters with an ordinary explanation: airport circuits and ATC holding."""
    grid, near = airports(), None
    ci, cj = int(e["lat"] * 10), int(e["lon"] * 10)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            for la, lo, kind in grid.get((ci + di, cj + dj), []):
                d = km(e["lat"], e["lon"], la, lo)
                if d <= (2.0 if kind == "heliport" else 5.0) and (near is None or d < near[0]):
                    near = (d, kind)
    e["near_airport"] = near[1] if near else None
    e["atc_hold_likely"] = e["category"] in ("large aircraft", "heavy aircraft", "high-vortex large") or (e["alt_ft"] or 0) > 10000
    e["unexplained"] = not e["near_airport"] and not e["atc_hold_likely"]
    return e


def hotspots(events, cell_deg=0.25):
    grid = defaultdict(list)
    for e in events:
        grid[(round(e["lat"] / cell_deg), round(e["lon"] / cell_deg))].append(e)
    spots = []
    for evs in grid.values():
        if len(evs) < 2:
            continue
        spots.append({"lat": round(sum(e["lat"] for e in evs) / len(evs), 3), "lon": round(sum(e["lon"] for e in evs) / len(evs), 3),
                      "events": len(evs), "categories": sorted({e["category"] for e in evs}),
                      "first": min(e["start"] for e in evs), "last": max(e["end"] for e in evs),
                      "total_turns": round(sum(e["turns"] for e in evs), 1)})
    return sorted(spots, key=lambda s: -s["events"])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bbox", default=None, help="lon_min,lat_min,lon_max,lat_max")
    ap.add_argument("--name", default="world-2026-12-11")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    files = sorted(str(p) for p in (DAY / "traces").rglob("trace_full_*.json"))
    events, squawks = [], []
    with ProcessPoolExecutor(a.workers) as ex:
        for k, (ev, sq) in enumerate(ex.map(process, files, chunksize=256)):
            events += ev
            squawks += sq
            if k % 10000 == 0:
                print(f"{k}/{len(files)} aircraft, {len(events)} loiter events", flush=True)
    if a.bbox:
        x0, y0, x1, y1 = map(float, a.bbox.split(","))
        inside = lambda e: x0 <= e["lon"] <= x1 and y0 <= e["lat"] <= y1
        events, squawks = [e for e in events if inside(e)], [s for s in squawks if inside(s)]
    spots = hotspots([e for e in events if e["unexplained"]])
    feats = [{"type": "Feature", "geometry": {"type": "Point", "coordinates": [e["lon"], e["lat"]]},
              "properties": {"kind": "loiter", **{k: v for k, v in e.items() if k not in ("lat", "lon")}}} for e in events]
    feats += [{"type": "Feature", "geometry": {"type": "Point", "coordinates": [s["lon"], s["lat"]]},
               "properties": {"kind": "hotspot", **{k: v for k, v in s.items() if k not in ("lat", "lon")}}} for s in spots]
    feats += [{"type": "Feature", "geometry": {"type": "Point", "coordinates": [s["lon"], s["lat"]]},
               "properties": {"kind": "squawk", **{k: v for k, v in s.items() if k not in ("lat", "lon")}}} for s in squawks]
    out = Path(__file__).resolve().parents[1] / "web/flights" / f"{a.name}.geojson"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"type": "FeatureCollection", "license": "ODbL-1.0, derived from adsb.lol globe history 2026-12-11",
                               "features": feats}, separators=(",", ":")))
    by_cat = defaultdict(int)
    for e in events:
        by_cat[e["category"]] += 1
    summary = {"aircraft_files": len(files), "loiter_events": len(events),
               "near_airport": sum(bool(e["near_airport"]) for e in events),
               "atc_hold_likely": sum(e["atc_hold_likely"] for e in events),
               "unexplained": sum(e["unexplained"] for e in events), "hotspots": len(spots),
               "emergency_squawks": len(squawks), "loiters_by_category": dict(sorted(by_cat.items(), key=lambda x: -x[1])),
               "top_hotspots": spots[:10]}
    out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    idx = out.parent / "index.json"
    idx.write_text(json.dumps(sorted(p.name for p in out.parent.glob("*.geojson"))))
    print(json.dumps({k: v for k, v in summary.items() if k != "top_hotspots"}, indent=1))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
