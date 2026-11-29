"""Training metrics for the Stats tab: grade-adjusted pace, heart-rate load, pace at a fixed heart
rate, and a check on long-run spikes. Computed from the run copy, served at GET /training.

- **Grade-adjusted pace (GAP):** Minetti et al. 2002's energy cost of running on a slope
  (J/kg/m, grades within ±45%). Each stretch counts as the flat distance that costs the same
  energy, so a climb counts for more and a descent for less. Elevation is smoothed over ~100 m
  first, because a few metres of noise on a 10 m step is a steep grade.
- **Load (TRIMP):** Banister's training impulse: minutes × heart-rate reserve × a·e^(b·reserve),
  with Banister's published weightings (a=0.64, b=1.92, or a=0.86, b=1.67). Needs max and resting
  heart rate. Runs without heart rate get an estimate: their minutes × the median load per minute
  of the 10 nearest runs that have it.
- **Fitness and fatigue:** exponentially weighted averages of daily load over 42 and 7 days
  (Banister's impulse-response model, as in TrainingPeaks and Runalyze). Form = fitness − fatigue.
  A picture of your training, not a forecast: the generic time constants don't fit any one person.
- **Pace at a fixed heart rate:** from each run's steady part (after the first 10 minutes, which
  are warm-up and heart-rate lag), grade-adjusted speed per beat above resting. Scaled to a
  reference heart rate (your typical easy one), it reads as "pace at 145 bpm". Heat raises heart
  rate at the same effort, so warm runs are marked rather than corrected: no correction is well
  enough established to apply per degree.
- **Efficiency factor:** the same steady part's grade-adjusted speed in metres a minute over its
  average heart rate (Friel's EF, as TrainingPeaks shows it). Higher is fitter; unlike pace at a
  fixed heart rate it needs no resting heart rate or reference, so it compares across apps.
- **Aerobic decoupling:** how much speed per beat drops from the first half of the steady part to
  the second (runs with 40+ steady minutes). Under ~5% is the usual sign of being fit for that
  duration (Friel); heat inflates it.
- **Long-run spikes:** Frandsen et al. 2025 (BJSM, 5,205 runners): a run more than 10% longer than
  your longest run in the 30 days before raised overuse injury risk (small spike 10–30%: HR 1.64;
  moderate 30–100%: 1.52; large >100%: 2.28). Week-to-week change in distance didn't.
"""
import json
import math
import os
from datetime import date, datetime, timedelta, timezone

import numpy as np

from smoothrun import mirror, weather

MM_DATA = os.environ.get("MM_DATA", "/data/mile_marker")
RUN_VERSION = 3       # per-run cache format (training_runs.json)
VERSION = 3           # GET /training format
WARMUP_S = 600        # left out of the steady part
STEADY_MIN_S = 900    # steady time needed for pace at heart rate
DECOUPLE_MIN_S = 2400
FORMULAS = {"men": (0.64, 1.92), "women": (0.86, 1.67)}
SPIKE_LEVELS = [(1.0, "large"), (0.3, "moderate"), (0.1, "small")]


# ---------------------------------------------------------------- grade-adjusted pace

def minetti_cost(i):
    """Energy cost of running at grade i (rise/run), J/kg/m (Minetti et al. 2002)."""
    i = np.clip(i, -0.45, 0.45)
    return 155.4 * i**5 - 30.4 * i**4 - 43.3 * i**3 + 46.3 * i**2 + 19.5 * i + 3.6


FLAT_COST = 3.6


def _series(a):
    """Moving time (s), distance (m, never decreasing), heart rate and elevation, per point."""
    keys = a.get("recordingKeys") or []
    vals = a.get("recordingValues") or []
    get = lambda k: vals[keys.index(k)] if k in keys else None
    clock, dist = get("clock"), get("distance")
    if not clock or not dist or len(clock) < 2:
        return None
    n = len(clock)
    pauses = set(a.get("pauseIndexes") or [])
    c = np.array([v if isinstance(v, (int, float)) else np.nan for v in clock], dtype=float)
    c = np.fmax.accumulate(np.nan_to_num(c, nan=0.0))
    dt = np.diff(c, prepend=c[0])
    dt[0] = 0.0
    dt[[i for i in pauses if 0 <= i < n]] = 0.0
    t = np.cumsum(np.maximum(dt, 0.0))
    d = np.array([v if isinstance(v, (int, float)) else 0.0 for v in dist], dtype=float) * 1000.0
    d = np.maximum.accumulate(d)

    def clean(k, lo, hi):
        v = get(k)
        if not v:
            return None
        arr = np.array([x if isinstance(x, (int, float)) and lo < x < hi else np.nan for x in v], dtype=float)
        return arr if np.isfinite(arr).any() else None

    hr = None if a.get("isBadHR") else clean("heartRate", 30, 240)
    elev = None if a.get("isBadElevation") else clean("elevation", -500, 9000)
    lat, lon = clean("latitude", -90, 90), clean("longitude", -180, 180)
    if lat is not None and lon is not None:
        nofix = ((lat == -1) & (lon == -1)) | ((lat == 0) & (lon == 0))
        lat, lon = np.where(nofix, np.nan, lat), np.where(nofix, np.nan, lon)
    return {"t": t, "dt": dt, "d": d, "hr": hr, "elev": elev, "lat": lat, "lon": lon}


# ---------------------------------------------------------------- Central Park climbs
# Fixed stretches timed whenever a run goes through them. Gates were taken from the 2026-11-21
# full loop (counterclockwise, the park's usual direction): the foot and top of each climb. Going
# clockwise the same stretch is a descent, timed separately ("<key>_down"). A pass counts when the
# track comes within GATE_M of both gates, in order, and the distance between them is within 25%
# of the reference.
SEGMENTS = {
    "harlem_hill": {"name": "Harlem Hill", "a": (40.79898, -73.95522), "b": (40.79711, -73.95700), "ref_m": 595, "climb_m": 24},
    "cat_hill": {"name": "Cat Hill", "a": (40.77524, -73.96779), "b": (40.77918, -73.96540), "ref_m": 500, "climb_m": 16},
}
GATE_M = 50.0     # phone GPS under the trees can be 40 m off


def _passes(dist):
    """Index of the closest point in each stretch within GATE_M of a gate."""
    near = dist <= GATE_M
    out, i, n = [], 0, len(dist)
    while i < n:
        if not near[i]:
            i += 1
            continue
        j = i
        while j < n and near[j]:
            j += 1
        out.append(i + int(np.argmin(dist[i:j])))
        i = j
    return out


def segment_efforts(s):
    if s["lat"] is None:
        return []
    ok = np.isfinite(s["lat"]) & np.isfinite(s["lon"])
    if ok.sum() < 2:
        return []
    du, iu = np.unique(s["d"][ok], return_index=True)
    if len(du) < 2:
        return []
    grid = np.arange(0.0, du[-1], 5.0)
    la = np.interp(grid, du, s["lat"][ok][iu])
    lo = np.interp(grid, du, s["lon"][ok][iu])
    kx = 111320.0 * math.cos(math.radians(40.78))
    gap = lambda g: np.hypot((lo - g[1]) * kx, (la - g[0]) * 110574.0)
    tg = np.interp(grid, s["d"], s["t"])
    out = []
    for key, seg, rev in [(k, v, r) for k, v in SEGMENTS.items() for r in (False, True)]:
        pa, pb = _passes(gap(seg["a"])), _passes(gap(seg["b"]))
        if rev:
            key, pa, pb = key + "_down", pb, pa
        for ia in pa:
            ib = next((b for b in pb if b > ia), None)
            if ib is None:
                continue
            length = grid[ib] - grid[ia]
            if not 0.75 * seg["ref_m"] <= length <= 1.25 * seg["ref_m"]:
                continue
            t0, t1 = float(tg[ia]), float(tg[ib])
            if t1 - t0 <= 0:
                continue
            e = {"seg": key, "at_m": round(float(grid[ia])), "secs": round(t1 - t0, 1)}
            if s["hr"] is not None:
                m = (s["t"] >= t0) & (s["t"] <= t1) & np.isfinite(s["hr"])
                end = (s["t"] >= t1 - 15) & (s["t"] <= t1 + 15) & np.isfinite(s["hr"])
                if m.sum() >= 2:
                    e["hr_avg"] = round(float(s["hr"][m].mean()), 1)
                if end.any():
                    e["hr_top"] = round(float(s["hr"][end].mean()), 1)
            out.append(e)
    return out


def flat_distance(s, step=10.0, smooth_m=100.0):
    """Cumulative grade-adjusted distance at each point (m): the flat distance costing the same."""
    d = s["d"]
    if s["elev"] is None or d[-1] < 2 * step:
        return d.copy()
    ok = np.isfinite(s["elev"])
    if ok.sum() < 2:
        return d.copy()
    du, iu = np.unique(d[ok], return_index=True)
    eu = s["elev"][ok][iu]
    if len(du) < 2:
        return d.copy()
    grid = np.arange(0.0, d[-1] + step, step)
    e = np.interp(grid, du, eu)
    w = max(1, int(round(smooth_m / step)))
    kernel = np.ones(w) / w
    pad = np.pad(e, (w // 2, w - 1 - w // 2), mode="edge")
    e = np.convolve(pad, kernel, mode="valid")
    grade = np.diff(e) / step
    factor = minetti_cost(grade) / FLAT_COST
    cum = np.concatenate([[0.0], np.cumsum(step * factor)])
    return np.interp(d, grid, cum)


# ---------------------------------------------------------------- one run

def run_facts(a):
    """What a run contributes, independent of your heart-rate settings (cached per run)."""
    s = _series(a)
    place = ", ".join(x for x in (a.get("city"), a.get("state")) if x) or None
    out = {"v": RUN_VERSION, "updated": a.get("dateUpdatedUTC"), "place": place, "humidity": mirror._num(a.get("humidity")), "moving_s": None, "gap_s_per_km": None,
           "hr_hist": None, "hr_s": 0.0, "steady": None, "halves": None, "segments": [], "cp_loop": None}
    if not s:
        return out
    t, d, dt = s["t"], s["d"], s["dt"]
    moving = float(t[-1])
    out["moving_s"] = moving
    fd = flat_distance(s)
    if fd[-1] > 0 and moving > 0:
        out["gap_s_per_km"] = round(float(moving / (fd[-1] / 1000.0)), 1)
    out["segments"] = segment_efforts(s)
    hr = s["hr"]
    if hr is None:
        return out
    good = np.isfinite(hr) & (dt > 0) & (dt < 60)   # a long gap between points is a dropout
    if not good.any():
        return out
    # Seconds at each whole bpm: enough to work out load for any max/resting heart rate later.
    bpm = np.round(hr[good]).astype(int)
    hist = {}
    for b, w in zip(bpm, dt[good]):
        hist[int(b)] = hist.get(int(b), 0.0) + float(w)
    out["hr_hist"] = {str(k): round(v, 1) for k, v in sorted(hist.items())}
    out["hr_s"] = float(dt[good].sum())

    def part(t0, t1):
        m = good & (t > t0) & (t <= t1)
        secs = float(dt[m].sum())
        if secs <= 0:
            return None
        i0, i1 = np.searchsorted(t, t0), min(len(t) - 1, np.searchsorted(t, t1))
        flat = float(fd[i1] - fd[i0])
        time = float(t[i1] - t[i0])
        if time <= 0 or flat <= 0:
            return None
        return {"s": time, "flat_m": flat, "hr": float(np.average(hr[m], weights=dt[m]))}

    if moving - WARMUP_S >= STEADY_MIN_S:
        out["steady"] = part(WARMUP_S, moving)
        if moving - WARMUP_S >= DECOUPLE_MIN_S:
            mid = (WARMUP_S + moving) / 2
            out["halves"] = [part(WARMUP_S, mid), part(mid, moving)]
    return out


def load_run_facts(rows, root=None):
    path = os.path.join(root or mirror.MIRROR_DIR, "training_runs.json")
    try:
        with open(path) as fh:
            cache = json.load(fh)
    except (FileNotFoundError, ValueError):
        cache = {}
    if cache.get("version") != RUN_VERSION:
        cache = {"version": RUN_VERSION, "runs": {}}
    out, changed = {}, False
    for row in rows:
        key = str(row["id"])
        hit = cache["runs"].get(key)
        if not hit or hit.get("updated") != row.get("updated"):
            try:
                with open(os.path.join(root or mirror.MIRROR_DIR, "activities", "%d.json" % row["id"])) as fh:
                    hit = run_facts(json.load(fh))
            except (OSError, ValueError, KeyError) as e:
                print("  training: skipping run %s: %s" % (key, e), flush=True)
                continue
            cache["runs"][key] = hit
            changed = True
        out[row["id"]] = hit
    if changed:
        mirror._write_atomic(path, cache)
    return out


# ---------------------------------------------------------------- settings

def read_settings():
    try:
        with open(os.path.join(MM_DATA, "settings.json")) as fh:
            st = json.load(fh)
    except (OSError, ValueError):
        st = {}
    num = lambda v, lo, hi: int(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and lo <= v <= hi else None
    mx, rest = num(st.get("hr_max"), 120, 230), num(st.get("hr_rest"), 30, 100)
    if mx and rest and rest >= mx - 40:
        rest = None
    formula = st.get("trimp_formula") if st.get("trimp_formula") in FORMULAS else None
    needs = [k for k, v in (("hr_max", mx), ("hr_rest", rest), ("trimp_formula", formula)) if v is None]
    # Zones: easy below the ceiling (your setting, or 80% of max: about the first ventilatory
    # threshold, the top of Seiler's zone 1); hard from 90% of max (about the second).
    easy = num(st.get("hr_easy_max"), 100, 220)
    if mx and easy and easy >= mx:
        easy = None
    return {"hr_max": mx, "hr_rest": rest, "trimp_formula": formula, "needs": needs, "hr_easy_max": easy,
            "easy_max": easy or (round(0.8 * mx) if mx else None), "hard_min": round(0.9 * mx) if mx else None}


def zones(hist, st):
    """Seconds easy, moderate and hard."""
    z = [0.0, 0.0, 0.0]
    for bpm, secs in hist.items():
        b = int(bpm)
        z[0 if b < st["easy_max"] else 2 if b >= st["hard_min"] else 1] += secs
    return [round(v) for v in z]


# ---------------------------------------------------------------- notables
# For each run and measure: how far back you have to go to find a run that beat it. "Longest
# run since October 2020", or "ever" if none did. The more runs it beat, the more notable, so
# that count is the score; a notable needs to beat NOTABLE_MIN runs. A tie doesn't beat.
NOTABLE_MIN = 5


def hr_peak(hist, secs=15):
    """Max heart rate, ignoring spikes: the highest bpm held (at or above) for `secs` in all."""
    acc = 0.0
    for bpm in sorted((int(b) for b in hist), reverse=True):
        acc += hist[str(bpm)]
        if acc >= secs:
            return bpm
    return None


def notables(rows, per, facts):
    """{run id: [{"m": measure, "since": date or None for ever, "n": runs beaten}], best first}."""
    def tod(r):
        return int(r["start"][11:13]) * 60 + int(r["start"][14:16]) if len(r["start"] or "") >= 16 else None

    def pace(r):
        return r["duration_s"] / r["distance_m"] if r["distance_m"] >= 1000 and r["duration_s"] else None

    def hr(r, key):
        return per[r["id"]].get(key)

    def cad(r):
        c = r.get("cadence_avg")
        return c if c and 60 < c < 120 else None

    # measure: (value of a run or None, larger is better?)
    measures = {
        "longest": (lambda r: r["distance_m"], True),
        "duration": (lambda r: r["duration_s"] or None, True),
        "fastest": (pace, False),
        "climb": (lambda r: r.get("elevation_gain_m") or None, True),
        "earliest": (tod, False),
        "latest": (tod, True),
        "warmest": (lambda r: per[r["id"]].get("temp_f"), True),
        "coldest": (lambda r: per[r["id"]].get("temp_f"), False),
        "hr_avg_high": (lambda r: hr(r, "hr_avg"), True),
        "hr_avg_low": (lambda r: hr(r, "hr_avg"), False),
        "hr_max_high": (lambda r: hr(r, "hr_peak"), True),
        "hr_max_low": (lambda r: hr(r, "hr_peak"), False),
        "cadence_high": (cad, True),
        "cadence_low": (cad, False),
    }
    out = {r["id"]: [] for r in rows}
    for m, (val, bigger) in measures.items():
        seen = []   # (start, date, value) of earlier runs with this measure
        for r in rows:
            v = val(r)
            if v is None:
                continue
            n, since = 0, None
            for start, d, pv in reversed(seen):
                if (pv >= v) if bigger else (pv <= v):
                    since = d
                    break
                n += 1
            if n >= NOTABLE_MIN:
                out[r["id"]].append({"m": m, "since": since, "n": n})
            seen.append((r["start"], r["date"], v))
    # Places: the first run somewhere, or the first there in a long while.
    last_at = {}
    for k, r in enumerate(rows):
        place = (facts.get(r["id"]) or {}).get("place")
        if not place:
            continue
        if k and place not in last_at:
            out[r["id"]].append({"m": "place", "place": place, "since": None, "n": 10 ** 6})
        elif place in last_at:
            j, d = last_at[place]
            if k - j - 1 >= NOTABLE_MIN and _day(r["date"]) - _day(d) >= timedelta(days=365):
                out[r["id"]].append({"m": "place", "place": place, "since": d, "n": k - j - 1})
        last_at[place] = (k, r["date"])
    for v in out.values():
        v.sort(key=lambda x: -x["n"])
    return out


# ---------------------------------------------------------------- race predictor
# Daniels and Gilbert's equations (Oxygen Power, 1979), behind Daniels' VDOT tables: the oxygen
# cost of running at a speed, and the share of VO2max you can hold for a given time. A race gives
# a VDOT; the same VDOT gives the equivalent time at other distances. They assume an all-out
# effort and training for the distance, so they run optimistic for distances you haven't built to.

def vdot(dist_m, secs):
    t = secs / 60.0
    v = dist_m / t
    vo2 = -4.60 + 0.182258 * v + 0.000104 * v * v
    share = 0.8 + 0.1894393 * math.exp(-0.012778 * t) + 0.2989558 * math.exp(-0.1932605 * t)
    return vo2 / share


def race_time(vd, dist_m):
    lo, hi = dist_m / 500.0 * 60, dist_m / 50.0 * 60     # 500 down to 50 m/min
    for _ in range(80):
        mid = (lo + hi) / 2
        if vdot(dist_m, mid) > vd:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


PREDICT = [("5k", "5K", 5000.0), ("10k", "10K", 10000.0), ("half", "Half marathon", 21097.5)]
RACE_HR_SHARE = 0.85    # average heart rate below this share of max: not an all-out race
RECENT_DAYS = 120


def trimp(hist, st):
    a, b = FORMULAS[st["trimp_formula"]]
    mx, rest = st["hr_max"], st["hr_rest"]
    total = 0.0
    for bpm, secs in hist.items():
        x = min(1.0, max(0.0, (int(bpm) - rest) / (mx - rest)))
        total += secs / 60.0 * x * a * math.exp(b * x)
    return total


# ---------------------------------------------------------------- weather

def dew_point_f(temp_f, rh):
    """Magnus formula."""
    if temp_f is None or rh is None or rh <= 0:
        return None
    tc = (temp_f - 32) * 5 / 9
    g = math.log(rh / 100.0) + 17.62 * tc / (243.12 + tc)
    return (243.12 * g / (17.62 - g)) * 9 / 5 + 32


def run_weather(row, wx, act_hum):
    tf = row["temperature_c"] * 9 / 5 + 32 if row.get("temperature_c") is not None else (wx or {}).get("temp_f")
    rh = act_hum if act_hum is not None else (wx or {}).get("humidity")
    dp = dew_point_f(tf, rh)
    warm = (tf is not None and tf >= 75) or (dp is not None and dp >= 60)
    return {"temp_f": None if tf is None else round(tf, 1), "dew_f": None if dp is None else round(dp, 1), "warm": warm}


# ---------------------------------------------------------------- everything

def _day(iso):
    return date.fromisoformat(iso[:10])


def spike_level(ratio):
    if ratio is None:
        return None
    for edge, name in SPIKE_LEVELS:
        if ratio - 1 > edge:
            return name
    return None


def spikes(rows):
    """Each run against the longest run in the 30 days before it started."""
    rows = sorted(rows, key=lambda r: r["start"])
    starts = [datetime.fromisoformat(r["start"]) for r in rows]
    out = {}
    for k, r in enumerate(rows):
        lo = starts[k] - timedelta(days=30)
        prior = [rows[j] for j in range(k) if lo <= starts[j] < starts[k]]
        if not prior:
            out[r["id"]] = {"prior_longest_m": None, "prior_longest_id": None, "ratio": None, "level": None}
            continue
        best = max(prior, key=lambda x: x["distance_m"])
        ratio = r["distance_m"] / best["distance_m"] if best["distance_m"] > 0 else None
        out[r["id"]] = {"prior_longest_m": best["distance_m"], "prior_longest_id": best["id"],
                        "ratio": None if ratio is None else round(ratio, 3), "level": spike_level(ratio)}
    return out


def long_run_cap(rows, today):
    """The longest run in the last 30 days, and 10% over it: the next run's ceiling."""
    t0 = today - timedelta(days=29)
    recent = [r for r in rows if t0 <= _day(r["date"]) <= today]
    if not recent:
        return None
    best = max(recent, key=lambda r: r["distance_m"])
    # Once it drops out of the window, the next longest in the window takes over.
    return {"id": best["id"], "date": best["date"], "longest_m": best["distance_m"], "cap_m": best["distance_m"] * 1.1,
            "until": (_day(best["date"]) + timedelta(days=30)).isoformat()}


def _ewma(loads, days):
    k = 1 - math.exp(-1 / days)
    out, v = [], 0.0
    for x in loads:
        v += (x - v) * k
        out.append(v)
    return out


def compute(root=None, today=None):
    index = mirror.load(root)
    rows = [r for r in index["runs"] if not r.get("removed") and r.get("distance_m", 0) > 0
            and (r.get("type") or "running") == "running"]
    rows.sort(key=lambda r: r["start"])
    facts = load_run_facts(rows, root)
    st = read_settings()
    wx = weather.saved(root)
    # Full Central Park loops, as the achievements found them (mirror/facts.json, filled after each sync).
    try:
        with open(os.path.join(root or mirror.MIRROR_DIR, "facts.json")) as fh:
            ach = json.load(fh).get("runs", {})
    except (OSError, ValueError):
        ach = {}
    today = today or date.today()
    hr_ok = not st["needs"]

    per = {}
    for r in rows:
        f = facts.get(r["id"]) or {}
        moving = f.get("moving_s") or r.get("duration_s") or 0
        has_hr = bool(f.get("hr_hist")) and f.get("hr_s", 0) >= 0.5 * moving
        p = {"date": r["date"], "gap_s_per_km": f.get("gap_s_per_km"), "has_hr": has_hr, "moving_s": moving}
        if has_hr:
            hist = f["hr_hist"]
            secs = sum(hist.values())
            p["hr_avg"] = round(sum(int(b) * s for b, s in hist.items()) / secs, 1)
            p["hr_peak"] = hr_peak(hist)
        p["segments"] = f.get("segments") or []
        p["cp_loop"] = bool(((ach.get(str(r["id"])) or {}).get("places") or {}).get("cp_loop"))
        if st["easy_max"] and has_hr:
            p["zones_s"] = zones(f["hr_hist"], st)
        if hr_ok and has_hr:
            # Load from the recorded minutes, scaled up to the whole run if some minutes are missing.
            p["trimp"] = round(trimp(f["hr_hist"], st) * moving / max(f["hr_s"], 1.0), 1)
            sd = f.get("steady")
            if sd and sd["hr"] > st["hr_rest"] + 10:
                p["steady_hr"] = round(sd["hr"], 1)
                p["ef"] = (sd["flat_m"] / sd["s"]) / (sd["hr"] - st["hr_rest"])   # m/s per beat above resting
        # Efficiency factor (Friel): hill-adjusted speed in m/min over heart rate, after warming up.
        # Needs no heart-rate settings, so it shows before they're filled in.
        sd = f.get("steady")
        if has_hr and sd and sd["hr"] > 60:
            p["efficiency"] = round(sd["flat_m"] / sd["s"] * 60 / sd["hr"], 3)
            p["steady_hr"] = round(sd["hr"], 1)
            p["steady_gap_s_per_km"] = round(sd["s"] / (sd["flat_m"] / 1000), 1)
        hv = f.get("halves")
        if has_hr and hv and all(hv):
            r1, r2 = hv[0]["flat_m"] / hv[0]["s"] / hv[0]["hr"], hv[1]["flat_m"] / hv[1]["s"] / hv[1]["hr"]
            p["decoupling_pct"] = round((r1 - r2) / r1 * 100, 1)
        p.update(run_weather(r, wx.get(str(r["id"])), f.get("humidity")))
        per[r["id"]] = p

    # Estimated load for runs without heart rate: minutes × the median load per minute of the
    # 10 runs nearest in time that have it.
    if hr_ok:
        measured = [(r["id"], _day(r["date"])) for r in rows if "trimp" in per[r["id"]] and per[r["id"]]["moving_s"]]
        for r in rows:
            p = per[r["id"]]
            if "trimp" in p or not measured or not p["moving_s"]:
                continue
            d0 = _day(r["date"])
            near = sorted(measured, key=lambda x: abs((x[1] - d0).days))[:10]
            rate = float(np.median([per[i]["trimp"] / (per[i]["moving_s"] / 60) for i, _ in near]))
            p["trimp"] = round(rate * p["moving_s"] / 60, 1)
            p["trimp_est"] = True

    # Reference heart rate: your typical steady heart rate on easy runs lately, to the nearest 5.
    def ref_from(since):
        hrs = [per[r["id"]]["steady_hr"] for r in rows if "steady_hr" in per[r["id"]] and not r.get("is_race") and _day(r["date"]) >= since]
        return int(5 * round(float(np.median(hrs)) / 5)) if hrs else None
    ref_hr = ref_from(today - timedelta(days=90)) or ref_from(date.min) if hr_ok else None
    for p in per.values():
        ef = p.pop("ef", None)
        if ef and ref_hr:
            p["pace_at_ref_s_per_km"] = round(1000 / (ef * (ref_hr - st["hr_rest"])), 1)

    for rid, sp in spikes(rows).items():
        per[rid]["spike"] = sp

    for rid, notes in notables(rows, per, facts).items():
        per[rid]["notables"] = notes

    races = []
    for r in rows:
        if not r.get("is_race") or not r.get("duration_s") or r["distance_m"] < 1500:
            continue
        p = per[r["id"]]
        hr_eff = p.get("steady_hr") or p.get("hr_avg")
        share = hr_eff / st["hr_max"] if hr_eff and st["hr_max"] else None
        races.append({"id": r["id"], "date": r["date"], "distance_m": r["distance_m"], "secs": r["duration_s"],
                      "vdot": round(vdot(r["distance_m"], r["duration_s"]), 1), "hr_share": None if share is None else round(share, 3),
                      "effort": "unknown" if share is None else "race" if share >= RACE_HR_SHARE else "below"})
    recent = [x for x in races if _day(x["date"]) >= today - timedelta(days=RECENT_DAYS)]
    predict = None
    if recent:
        best = max(recent, key=lambda x: x["vdot"])
        predict = {"from": best["id"], "date": best["date"], "vdot": best["vdot"], "effort": best["effort"],
                   "times": [{"key": k, "name": n, "distance_m": d, "secs": round(race_time(best["vdot"], d))} for k, n, d in PREDICT]}
        # The better of the two: if you've actually run a distance faster in the last 120 days (the
        # fastest stretch inside any run, as the achievements found it), show that instead.
        for x in predict["times"]:
            ran = [((ach.get(str(r["id"])) or {}).get("best") or {}).get(x["key"]) for r in rows]
            ran = [(t, r) for t, r in zip(ran, rows) if t and _day(r["date"]) >= today - timedelta(days=RECENT_DAYS)]
            if ran:
                t, r = min(ran, key=lambda tr: tr[0])
                if t < x["secs"]:
                    x.update(secs=round(t), ran={"run": r["id"], "date": r["date"]})

    daily = []
    if hr_ok and rows:
        first = _day(rows[0]["date"])
        loads = {}
        for r in rows:
            loads[r["date"]] = loads.get(r["date"], 0.0) + per[r["id"]].get("trimp", 0.0)
        days = [(first + timedelta(days=k)).isoformat() for k in range((today - first).days + 1)]
        series = [loads.get(d, 0.0) for d in days]
        fit, fat = _ewma(series, 42), _ewma(series, 7)
        daily = [[d, round(x, 1), round(a, 2), round(b, 2)] for d, x, a, b in zip(days, series, fit, fat)]

    return {"version": VERSION, "computed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "today": today.isoformat(), "settings": st, "ref_hr": ref_hr,
            "long_run": long_run_cap(rows, today), "runs": {str(k): v for k, v in per.items()},
            "segments": {**{k: {"name": v["name"], "dir": "up", "ref_m": v["ref_m"], "climb_m": v["climb_m"]} for k, v in SEGMENTS.items()},
                         **{k + "_down": {"name": v["name"], "dir": "down", "ref_m": v["ref_m"], "climb_m": -v["climb_m"]} for k, v in SEGMENTS.items()}},
            "races": races, "predict": predict,
            "daily": daily}
