"""A light street map behind a run's route, from the local map store (cache/mapstore.sqlite).

    streets(s, w, n, e) -> {"covered": bool, "ways": [[cls, lat0, lon0, dlat1, dlon1, ...], ...]}

cls is 0 for major roads, 1 for other streets and 2 for paths (park paths, tracks, cycleways).
Coordinates are in 1e-5 degrees (about a metre), the first point absolute and the rest as
deltas, which keeps a Manhattan 5K's map to a few tens of kB. Sidewalks, crossings, steps,
service roads and tunnels are left out: they crowd the picture and aren't where you ran. The
bigger the box, the less is drawn (paths go first, then minor streets). Nothing is fetched from
the internet: outside the map store's regions you get covered: false and no ways.
"""
import json
import math
import os
import sqlite3

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE_DIR = os.environ.get("CACHE_DIR", os.path.join(HERE, "cache"))
MAX_SPAN_DEG = 0.4

MAJOR = {"motorway", "trunk", "primary", "secondary", "tertiary",
         "motorway_link", "trunk_link", "primary_link", "secondary_link", "tertiary_link"}
STREET = {"residential", "unclassified", "living_street", "pedestrian", "road"}
PATH = {"footway", "path", "cycleway", "track", "bridleway"}
SKIP_FOOTWAY = {"sidewalk", "crossing", "traffic_island", "access_aisle"}


def classify(t):
    """0 major, 1 street, 2 path, or None to leave the way out."""
    if t.get("tunnel") not in (None, "no") or t.get("area") == "yes":
        return None
    hw = t.get("highway")
    if hw in MAJOR:
        return 0
    if hw in STREET:
        return 1
    if hw in PATH:
        return None if t.get("footway") in SKIP_FOOTWAY else 2
    if not hw and t.get("leisure") == "track":
        return 2
    return None


def _thin(a, b, tol, kx):
    """Drop points closer than tol (1e-5 degree units, east-west scaled by kx) to the last kept
    one, always keeping the ends. A street's shape survives; only extra detail goes."""
    keep, la, lo = [0], a[0], b[0]
    for i in range(1, len(a) - 1):
        if ((a[i] - la) ** 2 + ((b[i] - lo) * kx) ** 2) >= tol * tol:
            keep.append(i)
            la, lo = a[i], b[i]
    keep.append(len(a) - 1)
    return [a[i] for i in keep], [b[i] for i in keep]


def _encode(cls, la, lo, tol, kx):
    a = np.round(la * 1e5).astype(np.int64)
    b = np.round(lo * 1e5).astype(np.int64)
    if len(a) < 2:
        return None
    a, b = _thin(a.tolist(), b.tolist(), tol, kx) if len(a) > 2 else (a, b)
    a, b = np.asarray(a), np.asarray(b)
    if a[0] == a[-1] and b[0] == b[-1] and len(a) < 3:
        return None
    out = [cls, int(a[0]), int(b[0])]
    for da, db in zip(np.diff(a).tolist(), np.diff(b).tolist()):
        out += (da, db)
    return out


def streets(s, w, n, e, cache_dir=None):
    if not (-90 <= s < n <= 90 and -180 <= w < e <= 180):
        raise ValueError("bad box")
    if n - s > MAX_SPAN_DEG or e - w > MAX_SPAN_DEG:
        raise ValueError("box too big")
    path = os.path.join(cache_dir or CACHE_DIR, "mapstore.sqlite")
    if not os.path.exists(path):
        return {"covered": False, "ways": []}
    db = sqlite3.connect("file:%s?mode=ro" % path, uri=True)
    try:
        regions = json.loads(db.execute("SELECT value FROM meta WHERE key='regions'").fetchone()[0])
        # Covered if the box overlaps a region; ways outside the regions just aren't there.
        if not any(n >= r[1] and e >= r[2] and s <= r[3] and w <= r[4] for r in regions):
            return {"covered": False, "ways": []}
        rows = db.execute(
            "SELECT w.tags, w.lat, w.lon FROM ways_idx i JOIN ways w ON w.id = i.id "
            "WHERE i.maxlat >= ? AND i.minlat <= ? AND i.maxlon >= ? AND i.minlon <= ?",
            (s, n, w, e)).fetchall()
    finally:
        db.close()
    span_km = max(n - s, (e - w) * math.cos(math.radians((s + n) / 2))) * 111.2
    kx = math.cos(math.radians((s + n) / 2))
    tol = max(n - s, (e - w) * kx) * 1e5 / 1500   # about a pixel at the widest the route is drawn
    top = 2 if span_km <= 8 else 1 if span_km <= 20 else 0
    ways = []
    for tags, la, lo in rows:
        cls = classify(json.loads(tags))
        if cls is None or cls > top:
            continue
        enc = _encode(cls, np.frombuffer(la, dtype=np.int32) / 1e7, np.frombuffer(lo, dtype=np.int32) / 1e7, tol, kx)
        if enc:
            ways.append(enc)
    return {"covered": True, "ways": ways}
