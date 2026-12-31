"""The slope of SNR on measured noise on short, steady paths (ionis_m2/noise_slope.py), on made-up data only. Run: uv run python tests/test_m2_noise_slope.py"""
import json
import sys
import tempfile
from pathlib import Path

import duckdb
import numpy as np
import pandas

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ionis_m2 import noise_slope as N, receivers as R  # noqa: E402

bad = 0


def check(name, got, want):
    global bad
    ok = got == want
    bad += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {got}" + ("" if ok else f" (want {want})"))


T0, rng = 1759276800, np.random.default_rng(1)                       # 2025-10-01
t = T0 + 120 * np.arange(31 * 720)


def air(short=1.0, swing=5.0):
    """A month of true noise: a daily cycle, slow weather and `short` dB of change from one cycle to the next."""
    return -140 + swing * np.cos(2 * np.pi * (t % 86400) / 86400) + np.repeat(rng.normal(0, 1.5, 31), 720) + rng.normal(0, short, len(t))


def send(n, k=-1.0, every=5, fade=0.0, level=-7.0):
    """(times, SNR) of a transmitter heard on every fifth cycle, with SNR a whole number."""
    i = np.arange(2, len(t), every)
    return t[i], np.round(level + k * (n[i] + 140) + rng.normal(0, fade, len(i)))


def one(n, s, read=None):
    return N.path(*s, t, n if read is None else read, NONE, 0.0)


NONE = np.zeros(0, 'i8')
near = lambda x, v, by=.05: abs(x - v) <= by
quiet = air()
met, s = one(quiet, send(quiet))
check("a true -1 path gives -1 by every slope", (met, [near(s[k], -1) for k in N.KINDS]), (5, [True] * 4))
n = air(short=3)
met, s = one(n, send(n))
check("3 dB of short-term noise doesn't make a true -1 path unsteady", (met, near(s["plain"], -1)), (5, True))
met, s = one(n, send(n, k=-.2))
check("nor does it favour one that hardly follows the noise", (met, near(s["plain"], -.2)), (5, True))
check("a fading path is unsteady", one(quiet, send(quiet, fade=4))[0], 3)
T, y = send(quiet)
night = (T % 86400 < 21600) | (T % 86400 >= 64800)
check("fading by night alone is enough", one(quiet, (T, np.where(night, np.round(y + rng.normal(0, 4, len(y))), y)))[0], 3)
check("too few pairs by night isn't steady", N.steady(T[~night], y[~night], N.at(T[~night], t, quiet), R.solar(T[~night], 0.0)[1]), False)
n = air(short=1, swing=3)
met, s = one(n, send(n), n + rng.normal(0, 1.5, len(n)))
check("an error in the reading pulls the plain slope up and leaves the instrument", (met, -.9 < s["plain"] < -.6, near(s["previous_cycle_as_instrument"], -1)), (5, True, True))
n = air()
sky = 4 * np.cos(2 * np.pi * (t % 86400) / 86400)
T, y = send(n)
met, s = one(n, (T, np.round(y + N.at(T, t, sky))))
check("a daily cycle of the signal is taken out by solar hour only", (met, s["plain"] > -.6, near(s["around_solar_hour_means"], -1), s["around_daily_means"] > -.6), (5, True, True, True))
drift = np.repeat(np.linspace(-3, 3, 31), 720)
n = air() - drift * .5
T, y = send(n)
met, s = one(n, (T, np.round(y + N.at(T, t, drift))))
check("a transmitter that drifts is taken out by day", (met, s["plain"] < -1.05, near(s["around_daily_means"], -1)), (5, True, True))

T, y = send(quiet)
lost = lambda every: np.where(np.arange(len(y)) % every == 0, np.nan, y)
check("each condition stops at its own place", [one(quiet, x)[0] for x in ((T[:299], y[:299]), (T[:1296], y[:1296]), (T, lost(19)), (T[1:4461], lost(20)[1:4461]), (T, y - 12), (T, y + 12))], [0, 0, 1, 5, 2, 2])
check("a narrow range of noise", one(f := air(short=.5, swing=1), send(f))[0], 4)
check("no noise at all", N.path(T, y, NONE, np.zeros(0), NONE, 0.0)[0], 3)

miss = np.arange(len(T)) % 10 == 0
over = T[miss]
gone = ~np.isin(t, over)
check("an overloaded cycle isn't a trial, heard or not", (one(quiet, (T, np.where(miss, np.nan, y)))[0], N.path(T, np.where(miss, np.nan, y), t[gone], quiet[gone], over, 0.0)[0]), (1, 5))
every2 = t[:720 * 10], np.round(-7 - (quiet[:720 * 10] + 140))
half = np.arange(len(t)) % 2 == 0
check("no pair across a decode whose noise is missing", N.path(*every2, t[half], quiet[half], NONE, 0.0)[0], 3)
lowest = np.sort(rng.uniform(-140, -133.1, len(T)))
worst = np.arange(len(T)) >= .951 * len(T)
lowest[worst] = -130
full = np.interp(t, T, lowest)
check("the noise range is over every trial's cycle, not only those heard", (np.subtract(*np.quantile(lowest, (.95, .05))) >= 6 > np.subtract(*np.quantile(lowest[~worst], (.95, .05))),
      N.path(T, np.where(worst, np.nan, np.round(-7 - (lowest + 137))), t, full, NONE, 0.0)[0]), (True, 5))

m = np.zeros(8, R.NOISE)
m["time"], m["rms"] = [0, 120, 120, 240, 360, 480, 600, 720], [-140, -140, -142, -140, -140, np.nan, -140, -140]
m["ov"], m["eu"], m["off"] = [0, 0, -1, 3, 0, 0, 0, 0], [0, 0, 0, 0, 1, 0, 0, 0], [0, 0, 0, 0, 0, 0, 1, 0]
m = np.append(m, m[:1])
m[-1:]['eu'], m[-1:]['ov'] = 1, 5                                      # an overload in the other segment, same cycle
a, v, o = N.levels(m)
check("overloads, the eu segment, off-grid and missing rows are out; two rows are averaged; an unread overload stays", (a.tolist(), v.tolist(), o.tolist()), ([0, 120, 720], [-140, -141, -140], [240]))
check("a cycle without noise is nan, not its neighbour", np.isnan(N.at(np.array([0, 240, 840]), a, v)).tolist(), [False, True, True])
check("the four verdicts, and the edges are inside", [N.judge(x) for x in ((-1, -1.2, -.8), (-1, -1.21, -.8), (-.5, -.79, 0), (-1.5, -2, -1.21), (-.9, -1, -.7), None)], ["near -1", "unclear", "not near -1", "not near -1", "unclear", "too few"])
f = {1: [{"plain": -1}, {"plain": -.8}, {"plain": float("nan")}], 2: [{"plain": -.2}], 3: [{"plain": -.6}], 4: [{"plain": float("nan")}]}
check("a station is one value, whatever its receivers and paths", {k: round(v, 6) for k, v in N.by_station(f, {1: 7, 2: 7, 3: 8, 4: 9}, "plain").items()}, {7: -.55, 8: -.6})

# ---- the whole of it: 10 receivers at 9 stations on 80 m, 7 on 40 m, from a file as the extract has them ----
with tempfile.TemporaryDirectory() as d:
    D, rows, kept = Path(d), [], []
    for r in range(1, 11):
        for b in (103, 105):
            air_ = air()
            z = np.zeros(len(t), R.NOISE)
            z["device"], z["time"], z["band"], z["rms"] = r, t, b, air_
            z["ov"] = np.where(np.arange(len(t)) < 720, 2, 0) if r == 3 else 0
            kept.append(z)
            if b == 105 and r > 7:
                continue
            T, y = send(air_, k=-1.0 if b == 103 else -.2)
            rows += [(r, b, int(a), 5, "FN31", 23, 40.0, "decoded", "WSPR-2", v) for a, v in zip(T, y)]
            rows += [(r, b, int(a), 5, "FN31", 23, 40.0, "unknown", "WSPR-2", None) for a in T[:600] + 120]          # not trials
            rows += [(r, b, int(a), 6, "FN31", 23, 40.0, "decoded", "FST4W-120", 0) for a in T]                    # another mode
            rows += [(r, b, int(a), 7, "FN33", 23, 180.0, "decoded", "WSPR-2", 0) for a in T]                      # too far
            rows += [(r, b, int(a), 8, "FN31", 23, 40.0, "decoded" if i % 2 else "not_decoded", "WSPR-2", 0 if i % 2 else None) for i, a in enumerate(T)]
            if r == 1 and b == 103:                                                                              # one more path, and it fades
                rows += [(r, b, int(a), 9, "FN31", 23, 40.0, "decoded", "WSPR-2", v) for a, v in zip(T, y + np.round(rng.normal(0, 4, len(y))))]
    rows += [(99, 103, int(a), 5, "FN31", 23, 40.0, "decoded", "WSPR-2", 0) for a in T]                            # no station group
    db = duckdb.connect()
    db.execute("SET TimeZone = 'UTC'")
    df = pandas.DataFrame(rows, columns=["rx_device", "band", "e", "tx_code", "tx_grid", "tx_power_dbm", "distance_km", "state", "mode", "snr"])
    db.execute("CREATE TABLE x AS SELECT * EXCLUDE (e, snr), to_timestamp(e) AS cycle, CASE WHEN state = 'decoded' THEN snr::TINYINT END AS snr FROM df")
    np.save(D / "noise.npy", np.concatenate(kept))
    (D / "places.json").write_text(json.dumps({"where": {}, "group": {r: min(r, 9) for r in range(1, 11)}, "longitude": {r: 0.0 for r in range(1, 11)}, "ka9q": [3, 4]}))
    res = N.measure(D, db)
    b80, b40 = res["bands"]["80 m"], res["bands"]["40 m"]
    check("80 m: near -1, 9 stations from 10 receivers", (b80["verdict"], b80["stations"], b80["receivers"], b80["paths"], b80["stations_within_-1.2_to_-0.8"]), ("near -1", 9, 10, 10, 9))
    check("40 m: 7 stations are too few, whatever they say", (b40["verdict"], b40["stations"], b40["slope_median_and_interval"], len(b40["station_slopes"])), ("too few", 7, None, 7))
    check("what is left after each condition", [(v["paths"], v["stations"]) for v in b80["left_after"].values()], [(21, 9), (21, 9), (11, 9), (11, 9), (10, 9), (10, 9)])
    check("RX888 apart, with no verdict", ([(x["stations"], near(x["median"], -1), x["interval"]) for x in (b80["shown_only"]["plain_rx888"], b80["shown_only"]["plain_other"])], "verdict" in json.dumps(b80["shown_only"])), ([(2, True, None), (7, True, None)], False))
    check("overload: one counts on the 1st, so its first 8 days are known; the other never does", res["rx888_overload"], {"receivers": 2, "every_cycle_unknown": 1, "some_unknown": 1, "none_unknown": 0})
    check("the file is what was returned", json.loads((D / "noise_slope.json").read_text()) == json.loads(json.dumps(res)), True)

print("all pass" if not bad else f"{bad} failures")
sys.exit(bool(bad))
