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
    with open(os.path.join(root, "mm", "settings.json"), "w") as f:
        json.dump({"hr_max": 195, "hr_rest": 55, "trimp_formula": "women"}, f)
    out = T.compute(root=root, today=date(2026, 11, 23))
    r = out["runs"]
    assert r["12"]["trimp_est"] and r["12"]["trimp"] > 0 and "trimp_est" not in r["10"]
    assert out["ref_hr"] == 150 and r["13"]["pace_at_ref_s_per_km"] > 0
    assert out["daily"][0][0] == "2026-10-01" and out["daily"][-1][0] == "2026-11-23"
print("all training tests passed")
