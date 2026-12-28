"""Known answers for ionis_eval.baselines.

Run from pipeline/:  uv run python tests/test_eval_baselines.py
"""

import datetime as dt
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ionis_eval import baselines as B  # noqa: E402

failures = []


def check(name, got, want, tol=1e-9):
    if isinstance(want, float) and isinstance(got, (float, np.floating)):
        ok = (math.isnan(want) and math.isnan(got)) or abs(got - want) <= tol
    else:
        ok = got == want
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


# SFI bands at their edges
for sfi, want in [(70.0, 0), (89.99, 0), (90.0, 1), (129.9, 1), (130.0, 2), (170.0, 2), (170.01, 3), (250.0, 3)]:
    check(f"sfi band {sfi}", B.sfi_band(sfi), want)
refuses("missing SFI", lambda: B.sfi_band(float("nan")))

# Seasons: by the midpoint's hemisphere; transequatorial when the ends straddle the equator
check("July, north", B.season(7, 45, 50, 47), "summer")
check("July, south", B.season(7, -35, -30, -32), "winter")
check("January, south", B.season(1, -35, -30, -32), "summer")
check("April, either", B.season(4, 45, 50, 47), "equinox")
check("transequatorial", B.season(7, 40, -30, 5), "transequatorial")
refuses("month 13", lambda: B.season(13, 1, 1, 1))

# Climatology: path A has 40 trials in its cell (30 heard → 0.75); path B has 5 (too few) → falls to the band level
rows = pd.DataFrame({
    "path": ["A"] * 40 + ["B"] * 5 + ["C"] * 35,
    "band": [20] * 80,
    "heard": [1] * 30 + [0] * 10 + [1] * 5 + [0] * 35,
    "path_loss": [150.0 + i % 10 for i in range(30)] + [np.nan] * 10 + [160.0] * 5 + [np.nan] * 35,
})
rows.loc[len(rows)] = {"path": "A", "band": 20, "heard": np.nan, "path_loss": np.nan}   # unknown: excluded
c = B.Climatology([["path", "band"], ["band"]], min_n=30).fit(rows)
pr = c.predict_heard(pd.DataFrame({"path": ["A", "B", "Z"], "band": [20, 20, 20]}))
check("path A: its own cell, 30/40", pr.loc[0, "p"], 0.75)
check("path A answered at level 0", pr.loc[0, "level"], 0.0)
check("path B (5 rows) falls to the band: 35/80", pr.loc[1, "p"], 35 / 80)
check("path B answered at level 1", pr.loc[1, "level"], 1.0)
check("unseen path Z uses the band", pr.loc[2, "p"], 35 / 80)
pl = c.predict_loss(pd.DataFrame({"path": ["A", "B"], "band": [20, 20]}))
check("path A mean path loss (150..159 three times)", pl.loc[0, "mean"], 154.5)
check("path B's 5 decodes are too few: the band's 35 decodes", pl.loc[1, "level"], 1.0)
check("band mean over 35 decodes", pl.loc[1, "mean"], (sum(150.0 + i % 10 for i in range(30)) + 5 * 160.0) / 35)
check("20 quantiles per row", len([c_ for c_ in pl.columns if c_ not in ("mean", "level")]), 20)
check("quantiles are non-decreasing", bool(np.all(np.diff(pl.loc[0, list(B.QUANTILE_LEVELS)].to_numpy(dtype=float)) >= 0)), True)
none = B.Climatology([["path", "band"]], min_n=30).fit(rows).predict_heard(pd.DataFrame({"path": ["B"], "band": [20]}))
check("no qualifying level: p is NaN, never invented", none.loc[0, "p"], float("nan"))
refuses("heard of 2", lambda: B.Climatology([["band"]]).fit(pd.DataFrame({"band": [1], "heard": [2], "path_loss": [1.0]})))
refuses("a missing key column", lambda: B.Climatology([["path", "dist_bin"]]).fit(rows))
refuses("predict before fit", lambda: B.Climatology([["band"]]).predict_heard(rows))

# Persistence: yesterday's hourly decode rate on the same path, band and hour; matched subset only
d1, d2 = dt.date(2025, 6, 1), dt.date(2025, 6, 2)
hist = pd.DataFrame({
    "path": ["A"] * 4 + ["A"] * 2,
    "band": [20] * 6,
    "hour": [12] * 4 + [13] * 2,
    "day": [d1] * 6,
    "heard": [1, 1, 0, np.nan, 0, 0],
    "path_loss": [150.0, 154.0, np.nan, np.nan, np.nan, np.nan],
})
tg = pd.DataFrame({"path": ["A", "A", "A", "B"], "band": [20] * 4, "hour": [12, 13, 14, 12], "day": [d2] * 4})
ps = B.persistence(hist, tg)
check("12:00 yesterday: 2 of 3 known", ps.loc[0, "rate"], 2 / 3)
check("12:00 yesterday: 3 known trials (the unknown excluded)", ps.loc[0, "n"], 3.0)
check("12:00 yesterday: median decoded path loss", ps.loc[0, "median_loss"], 152.0)
check("13:00 yesterday: none heard", ps.loc[1, "rate"], 0.0)
check("13:00: the median is the whole previous day's (Codex): still 152", ps.loc[1, "median_loss"], 152.0)
check("14:00: no trials yesterday, outside the matched subset", ps.loc[2, "rate"], float("nan"))
check("path B: never seen", ps.loc[3, "rate"], float("nan"))
refuses("persistence without a day column", lambda: B.persistence(hist.drop(columns="day"), tg))
# Codex: whole-day median across hours: 150 at 12:00, 160 and 170 at 13:00 → 160 for today's 12:00
h2 = pd.DataFrame({"path": ["A"] * 3, "band": [20] * 3, "hour": [12, 13, 13], "day": [d1] * 3, "heard": [1, 1, 1],
                   "path_loss": [150.0, 160.0, 170.0]})
check("whole-day median", B.persistence(h2, tg.iloc[:1])["median_loss"].iloc[0], 160.0)
# Codex: UTC-aware timestamps on both sides line up
h3 = h2.assign(day=pd.Timestamp("2025-06-01 00:00", tz="UTC"))
t3 = tg.iloc[:1].assign(day=pd.Timestamp("2025-06-02 00:00", tz="UTC"))
check("timestamps with a zone: the rate", B.persistence(h3, t3)["rate"].iloc[0], 1.0)
# Codex: repeated index labels can't leak a prediction to an unseen path
cm = B.Climatology([["path", "band"]], min_n=1).fit(pd.DataFrame({"path": ["A"], "band": [20], "heard": [1], "path_loss": [150.0]}))
rep = cm.predict_heard(pd.DataFrame({"path": ["A", "B"], "band": [20, 20]}, index=[0, 0]))
check("repeated labels: A gets its rate", rep["p"].iloc[0], 1.0)
check("repeated labels: unseen B gets nothing", rep["p"].iloc[1], float("nan"))

print(f"\n{len(failures)} failures" if failures else "\nall pass")
sys.exit(1 if failures else 0)
