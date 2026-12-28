"""Known answers for ionis_eval.strata.

Run from pipeline/:  uv run python tests/test_eval_strata.py
"""

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ionis_eval import strata as X  # noqa: E402

failures = []


def check(name, got, want, tol=None):
    ok = (abs(got - want) <= tol) if tol is not None else got == want
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {got!r} (want {want!r})")
    if not ok:
        failures.append(name)


def refuses(name, fn):
    try:
        fn()
    except ValueError:
        print(f"PASS  {name}: refused")
        return
    print(f"FAIL  {name}: accepted")
    failures.append(name)


# Distance bins (DC3): 10 m edges 150/1,000/2,000/4,000/8,000; 80 m 100/500/1,500/3,500
for band, km, want in [(10, 0, 0), (10, 149.9, 0), (10, 150, 1), (10, 1500, 2), (10, 9000, 5),
                       (20, 1500, 2), (80, 99, 0), (80, 100, 1), (80, 4000, 4), (160, 600, 2), (60, 600, 2)]:
    check(f"distance bin {band} m {km} km", X.distance_bin(band, km), want)
refuses("a negative distance", lambda: X.distance_bin(10, -1))

# Illumination: short paths by the midpoint; long paths by both ends and the midpoint
check("short, sun up", X.illumination(2000, 10), "daylight")
check("short, sun down", X.illumination(2000, -3), "dark")
check("long, all up", X.illumination(9000, 5, 20, 30), "daylight")
check("long, all down", X.illumination(9000, -5, -20, -30), "dark")
check("long, mixed", X.illumination(9000, 5, -20, 30), "terminator")
refuses("a long path without its ends", lambda: X.illumination(9000, 5))

# Geomagnetic activity, including storm recovery
check("Kp 2", X.geomagnetic(2, 2), "quiet")
check("Kp 4", X.geomagnetic(4, 2), "active")
check("Kp 5", X.geomagnetic(5, 2), "storm")
check("Kp 3 after a Kp 6 yesterday", X.geomagnetic(3, 6), "storm recovery")
check("Kp 4.3 after a storm is active, not recovery", X.geomagnetic(4.3, 7), "active")
refuses("Kp 10", lambda: X.geomagnetic(10, 0))

# Magnetic latitude: exact identities (the pole, its antipode, 90° from it) and one known place
check("at the pole", X.magnetic_latitude(80.8, -72.8), 90.0, tol=1e-9)
check("at the antipode", X.magnetic_latitude(-80.8, 107.2), -90.0, tol=1e-9)
check("90° from the pole along its meridian is the magnetic equator", X.magnetic_latitude(-9.2, -72.8), 0.0, tol=1e-9)
check("Boston (42.4 N, 71.1 W) is ~52° magnetic", X.magnetic_latitude(42.4, -71.1), 51.6, tol=1.0)

# Zones by the largest |magnetic latitude| over control points
check("equatorial", X.magnetic_zone([(-9.2, -72.8)]), "equatorial")
check("Boston (~52° magnetic) is sub-auroral", X.magnetic_zone([(42.4, -71.1)]), "sub-auroral")
check("one auroral control point decides", X.magnetic_zone([(-9.2, -72.8), (70.0, -72.8)]), "auroral")
check("Madrid ~43° magnetic is mid", X.magnetic_zone([(40.4, -3.7)]), "mid")
refuses("no control points", lambda: X.magnetic_zone([]))

# Sporadic-E
check("10 m, 1,200 km, summer", X.sporadic_e(10, 1200, "summer"), True)
check("10 m, 1,200 km, winter", X.sporadic_e(10, 1200, "winter"), False)
check("20 m is not counted", X.sporadic_e(20, 1200, "summer"), False)
check("3,000 km is beyond single-hop Es", X.sporadic_e(10, 3000, "summer"), False)

# Equatorial labels. (-9.2, -72.8) is on the magnetic equator; its local solar time is UTC − 4.85 h.
eq = X.equatorial([(-9.2, -72.8)], (5.0, -72.8), (-25.0, -72.8), 1.0)       # local ≈ 20:09
check("anomaly", eq["anomaly"], True)
check("transequatorial (ends either side of the magnetic equator)", eq["transequatorial"], True)
check("post-sunset at the equatorial point (local ≈ 20:09)", eq["post_sunset"], True)
check("not post-sunset at local ≈ 12:09", X.equatorial([(-9.2, -72.8)], (5.0, -72.8), (-25.0, -72.8), 17.0)["post_sunset"], False)
check("not equatorial at Madrid", X.equatorial([(40.4, -3.7)], (40.4, -3.7), (48.0, 2.0), 20.0)["anomaly"], False)
# Codex: only the equatorial control point's own local time counts. Points: (−10, −75) equatorial, (39, 32) not.
pts = [(-10.0, -75.0), (39.0, 32.0)]
# UTC 22:00 → equatorial point ≈ 17:00 (daylight), the other point ≈ 00:08: spread-F must be False
check("daylight at the equatorial point → not post-sunset", X.equatorial(pts, pts[0], pts[1], 22.0)["post_sunset"], False)
# UTC 04:00 → equatorial point ≈ 23:00 (spread-F hours), the other ≈ 06:08: True
check("night at the equatorial point → post-sunset", X.equatorial(pts, pts[0], pts[1], 4.0)["post_sunset"], True)
refuses("a UTC hour of 24", lambda: X.equatorial([(0, 0)], (0, 0), (0, 0), 24.0))

# Skill within strata, then aggregated: two strata where pooling would mislead (Hamill and Juras)
# Stratum A: model 0.1 vs reference 0.2 (skill 0.5), 100 rows; stratum B: 0.4 vs 0.4 (skill 0), 100 rows.
rows = pd.DataFrame({"s": ["A"] * 100 + ["B"] * 100, "m": [0.1] * 100 + [0.4] * 100, "r": [0.2] * 100 + [0.4] * 100})
k = X.skill_by_stratum(rows, "m", "r", "s")
check("stratum A skill", float(k["strata"].set_index("s").loc["A", "skill"]), 0.5, tol=1e-12)
check("stratum B skill", float(k["strata"].set_index("s").loc["B", "skill"]), 0.0, tol=1e-12)
check("aggregate is the mean of within-stratum skill, 0.25", k["skill"], 0.25, tol=1e-12)
check("not the pooled skill 1 − 0.25/0.30", abs(k["skill"] - (1 - 0.25 / 0.30)) > 0.01, True)
small = pd.concat([rows, pd.DataFrame({"s": ["C"] * 5, "m": [0.0] * 5, "r": [1.0] * 5})])
ks = X.skill_by_stratum(small, "m", "r", "s")
check("a 5-row stratum reports no skill", math.isnan(float(ks["strata"].set_index("s").loc["C", "skill"])), True)
check("and is counted as excluded", ks["excluded_rows"], 5)
check("and does not move the aggregate", ks["skill"], 0.25, tol=1e-12)
refuses("a missing column", lambda: X.skill_by_stratum(rows, "m", "nope", "s"))
refuses("no rows", lambda: X.skill_by_stratum(rows.iloc[:0], "m", "r", "s"))
# Codex round 2: nullable columns with disjoint missing values must not score perfect skill on no pairs
dis = pd.DataFrame({"s": ["A"] * 30,
                    "m": pd.array([0.0] * 15 + [None] * 15, dtype="Float64"),
                    "r": pd.array([None] * 15 + [1.0] * 15, dtype="Float64")})
refuses("disjoint missing losses (nullable)", lambda: X.skill_by_stratum(dis, "m", "r", "s"))

print(f"\n{len(failures)} failures" if failures else "\nall pass")
sys.exit(1 if failures else 0)
