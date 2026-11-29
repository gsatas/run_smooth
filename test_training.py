"""Checks for smoothrun/training.py on synthetic runs: python test_training.py"""
import json, os, tempfile
from datetime import date
import numpy as np
from smoothrun import training as T, mirror


def act(aid, start, km, secs, hr=None, climb=0.0, n=600):
    t = np.linspace(0, secs, n)
    d = np.linspace(0, km, n)
    e = 10 + climb * np.sin(np.linspace(0, np.pi, n))     # up then back down
    keys, vals = ["clock", "distance", "elevation"], [t.tolist(), d.tolist(), e.tolist()]
    if hr is not None:
        keys.append("heartRate"); vals.append([hr] * n)
    return {"activityId": aid, "startDateTimeLocal": start, "activityType": "running", "distance": km,
            "duration": secs, "recordingKeys": keys, "recordingValues": vals, "dateUpdatedUTC": "u"}


# Minetti: flat is 3.6 J/kg/m; uphill costs more, a gentle downhill less.
assert abs(T.minetti_cost(0.0) - 3.6) < 1e-9
assert T.minetti_cost(0.05) > 3.6 > T.minetti_cost(-0.05)

# A flat run's GAP is its pace; an out-and-back hill comes out a little faster than its pace.
flat = T.run_facts(act(1, "2026-11-01T08:00:00-05:00", 5.0, 1800))
assert abs(flat["gap_s_per_km"] - 360) < 0.5, flat["gap_s_per_km"]
hill = T.run_facts(act(2, "2026-11-01T08:00:00-05:00", 5.0, 1800, climb=40))
assert 330 < hill["gap_s_per_km"] < 360, hill["gap_s_per_km"]

# TRIMP: 60 minutes at half of heart-rate reserve.
st = {"hr_max": 200, "hr_rest": 60, "trimp_formula": "men"}
assert abs(T.trimp({"130": 3600}, st) - 60 * 0.5 * 0.64 * np.exp(0.96)) < 1e-6

# Spike levels against the longest run in the 30 days before.
assert T.spike_level(1.05) is None and T.spike_level(1.2) == "small"
assert T.spike_level(1.5) == "moderate" and T.spike_level(2.5) == "large"

# End to end on a little run copy.
with tempfile.TemporaryDirectory() as root:
    os.makedirs(os.path.join(root, "activities"))
    os.makedirs(os.path.join(root, "mm"))
    runs = [act(10, "2026-10-01T08:00:00-04:00", 5.0, 1800, hr=150),
            act(11, "2026-10-10T08:00:00-04:00", 8.0, 2900, hr=150),
            act(12, "2026-10-25T08:00:00-04:00", 4.0, 1500),               # no heart rate
            act(13, "2026-11-20T08:00:00-05:00", 6.0, 2200, hr=145)]       # Oct 1 and 10 are out of its window
    for a in runs:
        with open(os.path.join(root, "activities", "%d.json" % a["activityId"]), "w") as f:
            json.dump(a, f)
    T.MM_DATA = os.path.join(root, "mm")
    out = T.compute(root=root, today=date(2026, 11, 23))
    assert out["settings"]["needs"] == ["hr_max", "hr_rest", "trimp_formula"] and not out["daily"]
    assert out["runs"]["11"]["spike"]["level"] == "moderate"            # 8 km after a 5 km longest
    assert out["runs"]["12"]["spike"]["level"] is None
    assert out["runs"]["13"]["spike"]["prior_longest_id"] == 12            # only Oct 25 is in the 30 days
    assert out["long_run"]["id"] == 13 and out["long_run"]["until"] == "2026-12-20"
    assert abs(out["runs"]["13"]["efficiency"] - 6000 / 2200 * 60 / 145) < 0.03   # needs no HR settings
    assert "efficiency" not in out["runs"]["12"]
    x = out["runs"]["13"]
    assert abs(1000 / x["steady_gap_s_per_km"] * 60 / x["steady_hr"] - x["efficiency"]) < 0.005   # the dot sits on its EF
    with open(os.path.join(root, "mm", "settings.json"), "w") as f:
        json.dump({"hr_max": 195, "hr_rest": 55, "trimp_formula": "women"}, f)
    out = T.compute(root=root, today=date(2026, 11, 23))
    r = out["runs"]
    assert r["12"]["trimp_est"] and r["12"]["trimp"] > 0 and "trimp_est" not in r["10"]
    assert out["ref_hr"] == 150 and r["13"]["pace_at_ref_s_per_km"] > 0
    assert out["daily"][0][0] == "2026-10-01" and out["daily"][-1][0] == "2026-11-23"
# VDOT matches Daniels' table: 30:40 for 5K is 30.0; VDOT 30 runs a 10K in about 63:46.
assert abs(T.vdot(5000, 1840) - 30.0) < 0.1
assert abs(T.race_time(30.0, 10000) - 3826) < 10

# Zones: under 80% of max is easy, 90% and over hard.
zs = {"hr_max": 200, "hr_rest": 60, "trimp_formula": "men", "easy_max": 160, "hard_min": 180}
assert T.zones({"150": 600, "170": 300, "185": 60}, zs) == [600, 300, 60]

# Harlem Hill: a straight track from the foot to the top is a climb; the other way, a descent.
def through(gates, start, aid):
    (la0, lo0), (la1, lo1) = gates
    n = 200
    a = act(aid, start, 0.6, 290, hr=150, n=n)
    keys = a["recordingKeys"] + ["latitude", "longitude"]
    a["recordingKeys"] = keys
    a["recordingValues"] += [np.linspace(la0, la1, n).tolist(), np.linspace(lo0, lo1, n).tolist()]
    return T.run_facts(a)["segments"]
hh = T.SEGMENTS["harlem_hill"]
up = through((hh["a"], hh["b"]), "2026-11-01T08:00:00-05:00", 20)
down = through((hh["b"], hh["a"]), "2026-11-01T08:00:00-05:00", 21)
assert [e["seg"] for e in up] == ["harlem_hill"] and [e["seg"] for e in down] == ["harlem_hill_down"], (up, down)
assert abs(up[0]["secs"] - 290) < 30 and up[0]["hr_avg"] == 150
# Notables: the 8th run is the longest since the 1st (beating 6), and the first run somewhere new.
rows, per, facts = [], {}, {}
for k, km in enumerate([9, 5, 5, 5, 5, 5, 5, 8, 3]):
    rid = 100 + k
    rows.append({"id": rid, "start": "2026-10-%02dT07:00:00" % (k + 1), "date": "2026-10-%02d" % (k + 1), "distance_m": km * 1000.0,
                 "duration_s": km * 360.0, "elevation_gain_m": None})
    per[rid], facts[rid] = {}, {"place": "Bradenton, Florida" if k == 7 else "New York, New York"}
got = T.notables(rows, per, facts)
longest = [x for x in got[107] if x["m"] == "longest"][0]
assert longest == {"m": "longest", "since": "2026-10-01", "n": 6}, longest
assert any(x["m"] == "place" and x["place"] == "Bradenton, Florida" for x in got[107])
assert not [x for x in got[102] if x["m"] == "longest"]          # ties don't beat
assert T.hr_peak({"150": 600, "190": 5, "170": 20}) == 170          # a 5 s spike isn't the max
print("all training tests passed")
