"""Scores by regime (workflow §11.9): the labels every scored row gets, and skill within each stratum.

Skill is computed **within each stratum first**, then aggregated, so a climatology that varies across strata
cannot inflate it (Hamill and Juras 2006, QJRMS 132). The labels take the per-row features E2 computes (distance,
solar elevations at the ends and the midpoint, the midpoint's local solar time, hop control points, Kp); nothing
here reads data.

Not here yet: land and ocean control points, which need a land mask (a new data input); added with the report.
"""

import math

import numpy as np
import pandas as pd

# DC3's band-specific distance edges (km); groundwave is the first bin. Bands DC3 does not list use the ladder
# of the nearest listed band: 10 m's for 40 m and up, 80 m's for 60, 80 and 160 m.
EDGES_10M = (150, 1000, 2000, 4000, 8000)
EDGES_80M = (100, 500, 1500, 3500)
LOW_BANDS = (60, 80, 160)

# The geomagnetic (dipole) north pole, IGRF-14 for epoch 2025.0: 80.8° N, 72.8° W. A dipole is enough to place a
# control point in a 20°-wide zone; the drift over the evaluation period is a fraction of a degree.
POLE_LAT, POLE_LON = 80.8, -72.8


def distance_bin(band_m, km):
    """The DC3 bin of a path: 0 is groundwave, then each edge in turn."""
    if not math.isfinite(km) or km < 0:
        raise ValueError(f"not a distance: {km!r}")
    edges = EDGES_80M if band_m in LOW_BANDS else EDGES_10M
    return sum(km >= e for e in edges)


def illumination(km, elev_mid, elev_tx=None, elev_rx=None):
    """'daylight', 'dark' or 'terminator' (§11.9). Single-hop paths up to ~4,000 km use the midpoint alone
    (daylight or dark); longer paths use both ends and the midpoint, and are 'terminator' when they disagree.
    The sun is up at elevation 0° or more."""
    if km <= 4000:
        return "daylight" if elev_mid >= 0 else "dark"
    if elev_tx is None or elev_rx is None:
        raise ValueError("a path over 4,000 km needs the solar elevation at both ends")
    up = [e >= 0 for e in (elev_tx, elev_mid, elev_rx)]
    return "daylight" if all(up) else "dark" if not any(up) else "terminator"


def geomagnetic(kp_now, kp_max_prev_24_48):
    """'quiet', 'active', 'storm' or 'storm recovery' (§11.9): storm at Kp ≥ 5, active at 4 ≤ Kp < 5, and
    recovery when Kp is now below 4 but reached 5 in the previous 24–48 hours, so post-storm depletion is not
    counted as quiet."""
    for k in (kp_now, kp_max_prev_24_48):
        if not math.isfinite(k) or not 0 <= k <= 9:
            raise ValueError(f"not a Kp value: {k!r}")
    if kp_now >= 5:
        return "storm"
    if kp_now >= 4:
        return "active"
    return "storm recovery" if kp_max_prev_24_48 >= 5 else "quiet"


def magnetic_latitude(lat, lon):
    """Dipole geomagnetic latitude (degrees) of a point."""
    p, pp = math.radians(lat), math.radians(POLE_LAT)
    dl = math.radians(lon - POLE_LON)
    s = math.sin(p) * math.sin(pp) + math.cos(p) * math.cos(pp) * math.cos(dl)
    return math.degrees(math.asin(max(-1.0, min(1.0, s))))


def magnetic_zone(control_points):
    """The zone of the largest |magnetic latitude| over a path's hop control points (§11.9): 'equatorial' below
    20°, 'mid' 20–50°, 'sub-auroral' 50–60°, 'auroral' 60° and above."""
    if not control_points:
        raise ValueError("a path needs at least one control point")
    m = max(abs(magnetic_latitude(la, lo)) for la, lo in control_points)
    return "equatorial" if m < 20 else "mid" if m < 50 else "sub-auroral" if m < 60 else "auroral"


def sporadic_e(band_m, km, season):
    """Summer sporadic-E short skip (§11.9): 10, 12 or 15 m, 500–2,300 km, local summer."""
    return band_m in (10, 12, 15) and 500 <= km <= 2300 and season == "summer"


def equatorial(control_points, tx, rx, utc_hour):
    """The equatorial labels (§11.9): `anomaly` when any control point is within ±20° magnetic latitude;
    `transequatorial` when the two ends are in opposite magnetic hemispheres; `post_sunset` (the spread-F hours,
    19:00–01:00 local mean solar time) when **one and the same** control point is in the anomaly zone and in those
    hours. Each point's local solar time is the UTC hour plus its longitude / 15, since spread-F follows sunset at
    the equatorial point itself, not at the path's midpoint."""
    if not 0 <= utc_hour < 24:
        raise ValueError(f"not a UTC hour: {utc_hour!r}")
    near = [(la, lo) for la, lo in control_points if abs(magnetic_latitude(la, lo)) <= 20]
    trans = (magnetic_latitude(*tx) >= 0) != (magnetic_latitude(*rx) >= 0)
    post = any(((utc_hour + lo / 15) % 24 >= 19) or ((utc_hour + lo / 15) % 24 < 1) for _, lo in near)
    return {"anomaly": bool(near), "transequatorial": trans, "post_sunset": post}


def skill_by_stratum(rows, loss, reference, by, min_n=30):
    """Skill 1 − mean(loss)/mean(reference) within each stratum, and the count-weighted average over strata.

    `rows`: a DataFrame with the `loss` and `reference` columns (per-row losses of the model and the reference on
    the same rows) and the stratum columns `by`. A stratum with fewer than `min_n` rows, or a reference loss of
    zero, reports its count but no skill, and is left out of the average (counted in `excluded_rows`)."""
    by = [by] if isinstance(by, str) else list(by)
    missing = [c for c in [loss, reference] + by if c not in rows.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    if rows.empty:
        raise ValueError("no rows")
    for c in (loss, reference):                   # missing values first: nullable columns skip NA in .all()
        if rows[c].isna().any() or not np.isfinite(rows[c].to_numpy(dtype=float)).all():
            raise ValueError(f"{c}: every row needs a finite loss for both the model and the reference")
    g = rows.groupby(by, dropna=False).agg(n=(loss, "size"), loss=(loss, "mean"), reference=(reference, "mean"))
    ok = (g["n"] >= min_n) & (g["reference"] > 0)
    g["skill"] = np.where(ok, 1 - g["loss"] / g["reference"].where(g["reference"] > 0), np.nan)
    used = g[ok]
    overall = float(np.average(used["skill"], weights=used["n"])) if len(used) else float("nan")
    return {"strata": g.reset_index(), "skill": overall, "rows": int(used["n"].sum()),
            "excluded_rows": int(g.loc[~ok, "n"].sum())}
