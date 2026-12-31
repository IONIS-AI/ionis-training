"""M2, receivers: does SNR fall 1 dB for 1 dB of measured noise? Asked on short, steady paths, where path loss should hardly change.

    python -m ionis_m2.noise_slope OUT --extract DIR --extract-sha256 HEX

Reads the kept noise file and places in OUT, and October 2025 of the extract. No server, no sealed list. Writes OUT/noise_slope.json.

**Decided before any query for it** (V28-M2-RECEIVERS-PLAN.md, section 4):

- `rms_level` only, main segment, WSPR-2, 80 and 40 m, each with its own answer. Receivers with a known station group. Cycles with `ov` above 0 are left out.
- A path is one transmitter, its square and its stated power at one receiver. Used if: square centres 100 km or less apart; 300 trials or more on 10 days or more, 95 % of
  them decoded; median SNR -15 to 0 dB; noise in its cycles spanning 6 dB or more (5th to 95th percentile); and steady.
- Steady: the median absolute SNR change between successive decodes 30 minutes or less apart whose noise differs by 1 dB or less is 1 dB or less, by local solar day
  (06-18) and by night, from 50 such pairs or more in each. Matched on noise, because SNR contains it: a path that follows the noise mustn't be thrown out for it.
- Slope: least squares of SNR on the same cycle's noise around the path's means. Median over a receiver's paths, a station's receivers, then stations; 95 % interval from
  resampling stations. Near -1: the interval wholly within -1.2 to -0.8. Not near -1: wholly outside. Too few: under 8 stations. Unclear: anything else.
- Shown, deciding nothing: the previous cycle's noise as an instrument; the slope around daily means and around means by local solar hour; each station's slope.
"""
import json
from pathlib import Path

import numpy as np

from ionis_extract import manifest

from . import receivers as R

BANDS = {b: R.BANDS[b] for b in R.DECIDING}
KM, TRIALS, DAYS, SHARE, SNR, SPAN = 100, 300, 10, 0.95, (-15, 0), 6.0
APART, SAME_NOISE, STEADY, PAIRS = 1800, 1.0, 1.0, 50
NEAR = (-1.2, -0.8)
CONDITIONS = ("within 100 km", "300 trials on 10 days", "95 % decoded", "median SNR -15 to 0 dB", "steady by day and by night", "noise spans 6 dB")
KINDS = ("plain", "previous_cycle_as_instrument", "around_daily_means", "around_solar_hour_means")


def trials(db, devices):
    """One row for each path and cycle: device, band, path, time, SNR (nan when not decoded)."""
    got = db.execute(f"""SELECT rx_device AS device, band, epoch(cycle)::BIGINT AS time, dense_rank() OVER (ORDER BY rx_device, band, tx_code, tx_grid, tx_power_dbm) AS path, max(snr)::DOUBLE AS snr
        FROM x WHERE state IN ('decoded', 'not_decoded') AND mode = 'WSPR-2' AND band IN ({', '.join(map(str, BANDS))}) AND rx_device IN ({', '.join(map(str, sorted(devices)))})
          AND distance_km <= {KM} AND tx_code IS NOT NULL AND tx_grid IS NOT NULL AND tx_power_dbm IS NOT NULL
        GROUP BY rx_device, band, cycle, tx_code, tx_grid, tx_power_dbm ORDER BY path, time""").fetchnumpy()
    return {k: np.ma.filled(v, np.nan) if k == "snr" else np.asarray(v).astype("i8") for k, v in got.items()}


def levels(noise):
    """(times, levels, overloaded times) of one receiver and band: main segment, on the 2-minute grid, two rows of a cycle averaged. A cycle with an overload
    counted in any of its rows has no level."""
    n = noise[(noise["eu"] == 0) & (noise["off"] == 0)]
    over = np.unique(n["time"][n["ov"] > 0]).astype("i8")
    n = n[np.isfinite(n["rms"]) & ~np.isin(n["time"], over)]
    t, i = np.unique(n["time"].astype("i8"), return_inverse=True)
    return t, np.bincount(i, n["rms"].astype(float)) / np.bincount(i) if len(t) else np.zeros(0), over


def at(times, t, v):
    """The level at each of `times`, nan where there is none."""
    if not len(t):
        return np.full(len(times), np.nan)
    i = np.minimum(np.searchsorted(t, times), len(t) - 1)
    return np.where(t[i] == times, v[i], np.nan)


def steady(time, snr, noise, hour):
    """Whether SNR holds still from one decode to the next at equal noise, by day and by night. `noise` is nan where unknown: no pair then, and none across it."""
    day = (hour >= 6) & (hour < 18)
    pair = (np.diff(time) <= APART) & (np.abs(np.diff(noise)) <= SAME_NOISE) & (day[1:] == day[:-1])
    change = np.abs(np.diff(snr))
    return all((m := pair & (day[1:] == w)).sum() >= PAIRS and np.median(change[m]) <= STEADY for w in (True, False))


def ratio(z, x, y, groups=None):
    """cov(z, y) / cov(z, x), around the means or around each group's. With z = x it is the least-squares slope."""
    g = np.zeros(len(x), "i8") if groups is None else np.unique(groups, return_inverse=True)[1]
    if not len(x):
        return float("nan")
    z = z - (np.bincount(g, z) / np.bincount(g))[g]
    d = float((z * x).sum())
    return float((z * y).sum()) / d if abs(d) > 1e-9 else float("nan")


def slopes(time, snr, noise, before, day, hour):
    k = np.isfinite(before)
    return dict(zip(KINDS, (ratio(noise, noise, snr), ratio(before[k], noise[k], snr[k]), ratio(noise, noise, snr, day), ratio(noise, noise, snr, hour))))


def path(time, snr, t, level, over, lon):
    """(how many of the conditions after the distance it meets, in order; its slopes when it meets all)."""
    all_heard = np.isfinite(snr)
    in_a_row = time[all_heard], snr[all_heard]                              # successive decodes, before anything is left out
    k = ~np.isin(time, over)
    time, snr, heard = time[k], snr[k], all_heard[k]
    if len(time) < TRIALS or len(np.unique(time // 86400)) < DAYS:
        return 0, None
    if heard.mean() < SHARE:
        return 1, None
    if not SNR[0] <= np.median(snr[heard]) <= SNR[1]:
        return 2, None
    if not steady(*in_a_row, at(in_a_row[0], t, level), R.solar(in_a_row[0], lon)[1]):
        return 3, None
    now = at(time, t, level)                                                # the noise of every trial's cycle, decoded or not
    if np.subtract(*np.quantile(now[np.isfinite(now)], (0.95, 0.05))) < SPAN:
        return 4, None
    use = heard & np.isfinite(now)
    time, snr, now = time[use], snr[use], now[use]
    return 5, slopes(time, snr, now, at(time - 120, t, level), *R.solar(time, lon))


def judge(interval):
    if interval is None:
        return "too few"
    _, lo, hi = interval
    return "near -1" if NEAR[0] <= lo and hi <= NEAR[1] else "not near -1" if hi < NEAR[0] or lo > NEAR[1] else "unclear"


def by_station(found, group, kind):
    """{station: the median over its receivers of the median over their paths}."""
    rx = {d: np.median(v) for d, s in found.items() if (v := [x[kind] for x in s if np.isfinite(x[kind])])}
    out = {}
    for d, v in rx.items():
        out.setdefault(group[d], []).append(v)
    return {g: float(np.median(v)) for g, v in sorted(out.items())}


def shown(stations):
    """A median for whatever there is; an interval only from 8 stations."""
    v, i = list(stations.values()), R.median_interval(stations.values())
    return {"stations": len(v), "median": round(float(np.median(v)), 4) if v else None, "interval": i[1:] if i else None}


def band(rows, noise, b, group, longitude, ka9q):
    left = [[0, set()] for _ in CONDITIONS]
    found = {}
    for d in sorted(set(rows["device"][rows["band"] == b].tolist())):
        t, level, over = levels(noise[(noise["device"] == d) & (noise["band"] == b)])
        k = np.flatnonzero((rows["device"] == d) & (rows["band"] == b))
        for i in np.split(k, np.flatnonzero(np.diff(rows["path"][k])) + 1):
            met, s = path(rows["time"][i], rows["snr"][i], t, level, over, longitude[d])
            for c in left[:met + 1]:
                c[0] += 1
                c[1].add(group[d])
            if s:
                found.setdefault(d, []).append(s)
    stations = {k: by_station(found, group, k) for k in KINDS}
    main = R.median_interval(stations["plain"].values())
    apart = {n: by_station({d: s for d, s in found.items() if (d in ka9q) == w}, group, "plain") for n, w in (("rx888", True), ("other", False))}
    v = sorted(stations["plain"].values())
    return {"verdict": judge(main), "slope_median_and_interval": main, "stations": len(v), "receivers": len(found), "paths": sum(map(len, found.values())),
            "left_after": {n: {"paths": c[0], "stations": len(c[1])} for n, c in zip(CONDITIONS, left)},
            "station_slopes": [round(x, 4) for x in v], "stations_within_-1.2_to_-0.8": sum(NEAR[0] <= x <= NEAR[1] for x in v),
            "shown_only": {**{k: shown(stations[k]) for k in KINDS[1:]},
                           **{f"plain_{n}": shown(s) for n, s in apart.items()}}}


def overload_known(noise, ka9q):
    """How many RX888 receivers have an overload count that says something in October, by the 7-day rule, from October's three bands alone."""
    out = {"receivers": 0, "every_cycle_unknown": 0, "some_unknown": 0, "none_unknown": 0}
    for d in sorted(ka9q):
        n = noise[noise["device"] == d]
        if not len(n):
            continue
        day = n["time"].astype("i8") // 86400
        u = R.ov_unknown(n["ov"], np.ones(len(n), bool), day, np.unique(day[n["ov"] > 0]))
        out["receivers"] += 1
        out["every_cycle_unknown" if u.all() else "some_unknown" if u.any() else "none_unknown"] += 1
    return out


def measure(out, db):
    out = Path(out)
    noise, p = np.load(out / "noise.npy"), json.loads((out / "places.json").read_text())
    group, longitude = ({int(d): v for d, v in p[k].items()} for k in ("group", "longitude"))
    rows = trials(db, group)
    result = {"decided": __doc__.split("section 4):")[1].strip(), "month": str(R.FIRST)[:7], "receivers_with_a_station_group": len(group),
              "bands": {n: band(rows, noise, b, group, longitude, set(p["ka9q"])) for b, n in BANDS.items()}, "rx888_overload": overload_known(noise, p["ka9q"])}
    (out / "noise_slope.json").write_text(json.dumps(result, indent=1))
    for n, r in result["bands"].items():
        print(n, json.dumps(r), flush=True)
    print("RX888 overload", result["rx888_overload"], flush=True)
    return result


def main(argv=None):
    import argparse
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("out", type=Path)
    a.add_argument("--extract", required=True)
    a.add_argument("--extract-sha256", required=True)
    a = a.parse_args(argv)
    try:
        if (a.out / "noise_slope.json").exists():
            raise R.Refused("measured already")
        if manifest.sha256_file(a.out / "noise.npy") != R.NOISE_SHA256:
            raise R.Refused("not the noise file of the first run")
        if a.extract_sha256 != json.loads((a.out / "reads.json").read_text())["extract"]["sha256"]:
            raise R.Refused("not the extract the first run proved holds nothing sealed")
        measure(a.out, R.extract_db(R.month_files(a.extract, a.extract_sha256)))
    except Exception as e:
        raise SystemExit(R.told(e)) from None


if __name__ == "__main__":
    main()
