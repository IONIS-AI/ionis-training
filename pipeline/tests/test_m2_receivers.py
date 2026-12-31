"""Known answers for ionis_m2.receivers: what may be read, who is chosen, the curves, the verdicts, and the rules DC4 will use.

Run from pipeline/:  uv run python tests/test_m2_receivers.py      (IONIS_TEST_CH_PORT: also the reads, against a scratch server)
"""

import contextlib
import datetime as dt
import io
import json
import math
import os
import struct
import sys
import tempfile
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ionis_eval import grouping  # noqa: E402
from ionis_extract import manifest  # noqa: E402
from ionis_m2 import receivers as R  # noqa: E402

failures = []


def check(name, got, want):
    ok = got == want
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {str(got)[:150]}" + ("" if ok else f" (want {str(want)[:150]})"))
    if not ok:
        failures.append(name)


def refused(name, fn, needle):
    try:
        fn()
        check(name, "accepted", "refused")
    except ValueError as e:
        check(name, needle in str(e), True)


def refused_exit(name, argv, needle):
    try:
        R.main(argv)
        check(name, "accepted", "refused")
    except SystemExit as e:
        check(name, needle in str(e), True)


DAY = 86400
T0 = int(dt.datetime(2025, 10, 1, tzinfo=dt.timezone.utc).timestamp())
T1 = T0 + 31 * DAY
day = lambda y, m, d: (dt.date(y, m, d) - dt.date(1970, 1, 1)).days

# ---- the RX888 overload rule ----
f = lambda ov, ka9q, d, pos=(): R.ov_unknown([ov], [ka9q], [d], list(pos)).tolist()[0]
oct10 = day(2025, 10, 10)
check("0 from an RX888 in October says nothing", f(0, True, oct10), True)
check("0 from another receiver is a 0", f(0, False, oct10), False)
check("a count above 0 is known", f(5, True, oct10), False)
check("a missing count is unknown for any receiver", (f(-1, True, oct10), f(-1, False, oct10)), (True, True))
check("0 is known within 7 days of a count, either side; not at 8", [f(0, True, oct10, [oct10 + k]) for k in (-8, -7, 0, 7, 8)], [True, False, False, False, True])
check("the period's first and last day, and the days outside it", [f(0, True, d) for d in (day(2025, 4, 6), day(2025, 4, 7), day(2026, 7, 9), day(2026, 7, 10))], [False, True, True, False])

# ---- the decode schedule ----
S = (T0, T1)
g = lambda t, dec, split=S, active=1: R.scheduled([t], dec, [active], split).tolist()[0]
t = T0 + 10 * DAY
check("a decode before and one after, 14 days apart", g(t, [t - 7 * DAY, t + 7 * DAY]), True)
check("two minutes more than 14 days", g(t, [t - 7 * DAY, t + 7 * DAY + 120]), False)
check("only before, only after, none", [g(t, x) for x in ([t - DAY], [t + DAY], [])], [False] * 3)
check("a decode in the cycle itself admits nothing", (g(t, [t]), g(t, [t - DAY, t]), g(t, [t, t + DAY])), (False, False, False))
check("nor does it change the answer", all(g(t, x) == g(t, x + [t]) for x in ([t - DAY], [t - DAY, t + DAY], [t - 9 * DAY, t + 9 * DAY])), True)
check("a closed day between two open ones is kept", g(t, [t - DAY, t + DAY]), True)
check("a decode past the split's end isn't used", (g(T1 - 120, [T1 - DAY, T1]), g(T1 - 120, [T1 - DAY, T1], (T0, T1 + DAY))), (False, True))
check("nothing heard on any band for a day, or not known", [g(t, [t - DAY, t + DAY], active=a) for a in (0, float("nan"), 3)], [False, False, True])
check("nor one before its start", g(T0, [T0 - 120, T0 + 120]), False)

# ---- a repeated constant ----
v = np.random.default_rng(1).normal(-140, 2, 500).round(1)
bad = v.copy()
bad[200:260] = -181.7
check("a constant for 60 cycles is flagged, and only it", np.flatnonzero(R.repeated(bad, 30)).tolist(), list(range(200, 260)))
check("a normal night isn't", R.repeated(v, 30).any(), False)
gap = np.full(40, -181.7)
gap[20] = np.nan
check("missing values break a run", (R.repeated(gap, 21).any(), R.repeated(gap, 20).sum()), (False, 20))
check("the divergence check catches a stuck measure, and two", [int(R.diverged(x, y, z, 6, 30).sum()) for x, y, z in ((v, v - 1, 1), (v, np.full(500, -181.7), 40), (np.full(500, -140.0), np.full(500, -181.7), 41.7), (v, v - 1, 9))], [0, 500, 500, 500])
check("so does the flat floor", [R.flat_floor(x, 1, 30) for x in (v, bad, np.full(500, -140.0), np.full(9, np.nan))], [False, True, True, False])
check("nothing in, nothing out", len(R.repeated([], 5)), 0)

# ---- the grid ----


def tiff(path, a, tile, x0, y0, step, compression=8):
    h, w = a.shape
    blocks = [zlib.compress(np.pad(a[r:r + tile, c:c + tile], ((0, max(0, r + tile - h)), (0, max(0, c + tile - w)))).astype("<i2").tobytes())
              for r in range(0, h, tile) for c in range(0, w, tile)]
    tags = [(256, 3, [w]), (257, 3, [h]), (258, 3, [16]), (259, 3, [compression]), (277, 3, [1]), (317, 3, [1]), (322, 3, [tile]), (323, 3, [tile]),
            (324, 4, None), (325, 4, [len(b) for b in blocks]), (339, 3, [2]), (33550, 12, [step, step, 0]), (33922, 12, [0, 0, 0, x0, y0, 0])]
    at = 8 + 2 + 12 * len(tags) + 4
    code = {3: "H", 4: "I", 12: "d"}
    big = sum(struct.calcsize(f"<{len(v) if v else len(blocks)}{code[k]}") for _, k, v in tags if (len(v) if v else len(blocks)) * struct.calcsize("<" + code[k]) > 4)
    offs, o = [], at + big
    for b in blocks:
        offs.append(o)
        o += len(b)
    head, extra = b"II*\0" + struct.pack("<IH", 8, len(tags)), b""
    for tag, k, v in tags:
        v = offs if v is None else v
        raw = struct.pack(f"<{len(v)}{code[k]}", *v)
        if len(raw) > 4:
            head += struct.pack("<HHII", tag, k, len(v), at + len(extra))
            extra += raw
        else:
            head += struct.pack("<HHI", tag, k, len(v)) + raw.ljust(4, b"\0")
    Path(path).write_bytes(head + b"\0" * 4 + extra + b"".join(blocks))


tmp = tempfile.TemporaryDirectory()
D = Path(tmp.name)
a = np.arange(30 * 40).reshape(30, 40)
tiff(D / "g.tif", a, 16, -10.0, 50.0, 0.5)
got = R.Grid(D / "g.tif").cells(-3.0, 0.0, 41.0, 43.0)
check("cells by their centres, across tiles", got, [int(a[r, c]) for r in range(14, 18) for c in range(14, 20)])
check("the corner of the map", R.Grid(D / "g.tif").cells(-11, -9.5, 49.5, 51), [0])
tiff(D / "lzw.tif", a, 16, -10.0, 50.0, 0.5, compression=5)
refused("another compression", lambda: R.Grid(D / "lzw.tif"), "tag 259")
check("a locator's box is centred on it", [round(x, 6) for x in R.locator_box("FN30as")], [-74.0, round(-74 + 5 / 60, 6), 40.75, round(40.75 + 2.5 / 60, 6)])
check("places", [R.place(x) for x in ([11] * 9 + [21], [11] * 89 + [21] * 11, [21] * 5 + [12] * 5, [30] * 5 + [21] * 5, [30] * 4 + [21] * 6, [10] * 40 + [13] * 10, [10, -200], [21] * 4 + [11] * 6)],
      ["rural", "mixed", "suburban", "city", "suburban", "rural", "no land", "mixed"])

# ---- what may be read ----
refused("a month in the sealed period", lambda: (setattr(R, "LAST", dt.date(2026, 7, 1)), R._month("time")), "sealed period")
R.LAST = dt.date(2025, 11, 1)


def rows(items):
    r = np.zeros(len(items), R.ROW)
    for i, (t, sign, rx, sq, *v) in enumerate(items):
        r[i] = (T0 + t, sign, rx, sq, *(v or (103, 0, -140, -141, 0, 0)))
    return r


device = {("K1AB", "KIWI_0", "FN42"): 1, ("K1AB", "KA9Q_0", "FN42"): 2, ("S1SS", "KIWI_0", "FN42"): 3, ("K1AB", "KIWI_0", "FN43"): 4}
r = rows([(0, "K1AB", "KIWI_0", "FN42"), (120, "K1AB", "KA9Q_0", "FN42"), (0, "S1SS", "KIWI_0", "FN42"), (0, "K1AB", "KIWI_0", "FN43"), (0, "K1AB", "KIWI_0", ""), (0, "N0NE", "KIWI_0", "FN42")])
k, n = R.keep(r, device, {1, 2, 4}, T0, T1)
check("a planted sealed receiver goes; a square makes a device", (k["device"].tolist(), n), ([1, 2, 4], {"read": 6, "kept": 3, "receiver_not_used": 1, "no_device_for_square": 1, "unknown_receiver": 1}))
check("a name too long to carry is nobody's, even if the registry has its stand-in", R.keep(rows([(0, "K1AB", "\x01", "FN42"), (0, "\x01", "KIWI_0", "FN42")]), {("K1AB", "\x01", "FN42"): 7, ("\x01", "KIWI_0", "FN42"): 8}, {7, 8}, T0, T1)[1]["kept"], 0)
check("the values stay with their receiver", (k["time"].tolist(), k["c2"].tolist()), ([T0, T0 + 120, T0], [-141.0] * 3))
refused("a row outside the month", lambda: R.keep(rows([(31 * DAY, "K1AB", "KIWI_0", "FN42")]), device, {1}, T0, T1), "outside the days")
check("one locator all month, of 6 characters", R.one_locator([("A", "1", "FN42aa"), ("A", "1", "fn42AA"), ("A", "1", ""), ("B", "1", "FN42aa"), ("B", "1", "FN42ab"), ("C", "1", "FN42"), ("A", "1", None), ("F", "1", None), ("D", "1", "FN42aa"), ("D", "1", "FN42"), ("E", "1", "FN42zz")]),
      {("A", "1"): "FN42AA"})


class Client:
    def __init__(self, data, n): self.data, self.n = data, n
    def before(self, *_): pass
    def query(self, sql): return type("Q", (), {"result_rows": [(self.n,)]})
    def raw_stream(self, sql, fmt): return io.BytesIO(self.data)


asked = []
R_clear, R.clear = R.clear, lambda now=None: asked.append("clear")


class Order(Client):
    def query(self, sql): asked.append("query"); return super().query(sql)
    def raw_stream(self, sql, fmt): asked.append("stream"); return super().raw_stream(sql, fmt)


R.fetch(Order(r.tobytes(), 6), device, {1}, D)
check("the hour is looked at before the stream too", asked, ["clear", "query", "clear", "stream"])
R.clear = lambda now=None: None
check("a whole read", R.fetch(Client(r.tobytes(), 6), device, {1, 2, 4}, D)[1]["kept"], 3)
refused("a read cut short", lambda: R.fetch(Client(r.tobytes()[:-R.ROW.itemsize], 6), device, {1}, D), "expected")
refused("an error text at its end", lambda: R.fetch(Client(r.tobytes() + b"Code: 241", 6), device, {1}, D), "expected")

R.clear = R_clear

# ---- who is chosen ----


def month(d, days=31, cycles=720, bands=(103, 105, 107), **over):
    t = (np.arange(days)[:, None] * 720 + np.arange(cycles)[None]).ravel() * 120 + T0
    out = np.zeros(len(t) * len(bands), R.NOISE)
    for i, b in enumerate(bands):
        s = out[i * len(t):(i + 1) * len(t)]
        s["device"], s["time"], s["band"], s["rms"], s["c2"] = d, t, b, -140, -141
        for c, v in over.items():
            s[c] = v
    return out


dec = lambda d, days=31, bands=(103, 105, 107): [(d, b, T0 // DAY + i) for b in bands for i in range(days)]
noise = np.concatenate([month(1), month(2, days=24), month(3, cycles=647), month(4, c2=np.nan), month(5), month(6, bands=(103, 105)), month(7), month(8, days=25, cycles=648), month(9, eu=1)])
decodes = set(sum((dec(d) for d in (1, 2, 3, 4, 6, 8, 9)), []) + dec(5, days=24) + dec(7))
FIRST = (list(R.BANDS), 25, 648)
n = R.day_counts(noise)
check("only receivers with the days, the cycles, both levels, all bands, decodes and a locator", sorted(R.eligible(n, decodes, {1, 2, 3, 4, 5, 6, 8, 9}, *FIRST)), [1, 8])
check("a band on its own keeps the one that lacks 20 m", [sorted(R.eligible(n, decodes, {1, 6}, [b], 25, 648)) for b in R.BANDS], [[1, 6], [1, 6], [1]])
check("20 days, and then 80 % of a day", [sorted(R.eligible(n, decodes, {1, 2, 3, 5, 8}, [103], *x)) for x in ((25, 648), (20, 648), (20, 576))], [[1, 8], [1, 2, 5, 8], [1, 2, 3, 5, 8]])
twice = month(1, cycles=400)
check("two rows in a cycle count once", R.eligible(R.day_counts(np.concatenate([twice, twice])), set(dec(1)), {1}, *FIRST), set())
where = {d: "rural" if d % 2 else "suburban" for d in range(1, 61)}
where[61] = "city"
c = R.choose(where, where, {d: (d - 1) // 2 for d in where})
order = sorted(where, key=lambda d: __import__("hashlib").sha256(str(d).encode()).hexdigest())
check("one per group, whatever the class", len({(d - 1) // 2 for v in c.values() for d in v}), sum(map(len, c.values())))
check("the hash decides, not the order given", (R.choose(list(reversed(list(where))), where, {d: d for d in where}), R.choose(where, where, {d: d for d in where})["rural"]),
      (R.choose(where, where, {d: d for d in where}), [d for d in order if where[d] == "rural"][:10]))
first, second = sorted((1, 2), key=lambda d: __import__("hashlib").sha256(str(d).encode()).hexdigest())
check("a station with both kinds counts once, for its first receiver's", R.choose([1, 2], {first: "suburban", second: "rural"}, {1: 5, 2: 5}), {"rural": [], "suburban": [first]})

# ---- the ladder: from the kept files alone, for each rung it can end on ----
import duckdb  # noqa: E402


def kept(folder, per_band, group=lambda d: d):
    """What `run` or `places` leaves, for 20 receivers, 1-10 rural and 11-20 suburban, a station each unless `group` says otherwise. `per_band` gives (days, cycles) by receiver and band."""
    folder.mkdir()
    np.save(folder / "noise.npy", np.concatenate([month(d, *per_band(d, b), bands=(b,)) for d in range(1, 21) for b in R.BANDS]))
    (folder / "places.json").write_text(json.dumps({"where": {d: "rural" if d <= 10 else "suburban" for d in range(1, 21)}, "group": {d: group(d) for d in range(1, 21)},
                                                    "longitude": {d: 0.0 for d in range(1, 21)}, "ka9q": [3]}))
    db = duckdb.connect()
    db.execute("SET TimeZone = 'UTC'")
    db.execute(f"CREATE TABLE x AS SELECT d::UINTEGER AS rx_device, b AS band, to_timestamp({T0} + 7200 * n) AS cycle, 'decoded' AS state, 'WSPR-2' AS mode, (7 + t)::UINTEGER AS tx_code, 'FN31' AS tx_grid,"
               " (-10 - (n + t) % 7)::TINYINT AS snr, 23::TINYINT AS tx_power_dbm, 0.1::DOUBLE AS dt_recent_median"
               " FROM range(1, 21) r(d), range(372) q(n), range(6) u(t), (SELECT unnest([103, 105, 107]) AS b)")
    return db


def end(name, *how):
    db = kept(D / name, *how)
    try:
        R.select(D / name, db)
        return R.analyse(D / name)
    except R.Refused as e:
        return str(e)[:6], sorted(p.name for p in (D / name).iterdir())
    finally:
        db.close()


whole, none = (31, 720), (3, 720)
stopped = lambda x: (f"rung {x}", ["ladder.json", "noise.npy", "places.json"])
check("ends at A: 80 and 40 m each have 8 of each, all three bands together don't", end("la", lambda d, b: whole if b == 103 or (b == 105 and d % 10 != 1) or d == 1 else none), stopped("A"))
check("ends at B", end("lb", lambda d, b: whole if b == 103 else (20, 648)), stopped("B"))
check("ends at C", end("lc", lambda d, b: (22, 576)), stopped("C"))
rungs = lambda n: json.loads((D / n / "ladder.json").read_text())
check("every rule is reported, those not used too", (rungs("la")["used"], {k: v["chosen"]["40 m"]["suburban"] for k, v in rungs("la")["rungs"].items()}), ("A", {"first": 0, "A": 9, "B": 9, "C": 9}))
# as October was: rural enough at once, two suburban stations by the first rule, a third with 20 days, and one more only by rung C
real = lambda d, b: whole if d <= 12 else (20, 648) if d == 13 else (20, 576) if d == 14 else none
res = end("ld", real)
check("ends at D, and is judged as decided", (res["ladder"]["used"], [(sum(r["class"] == "rural" for r in b["receivers"]), sorted(r["device"] for r in b["receivers"] if r["class"] == "suburban")) for b in res["bands"].values()]), (None, [(10, [11, 12, 13])] * 3))
check("no figure for a suburban station", {k for b in res["bands"].values() for r in b["receivers"] if r["class"] == "suburban" for m in ("rms", "c2", "snr") for k in r[m]}, {"curve_db"})
check("nor any left over a class", [k for b in res["bands"].values() for m in ("rms", "c2") for k in b[m] if "suburban" in k or "class" in k or "label" in k], [])
check("the judgement counts the rural ones only", res["bands"]["80 m"]["rms"]["rural_receivers"], 10)
check("a station already judged as rural isn't shown again", sorted(r["device"] for r in end("le", real, lambda d: 1 if d == 13 else d)["bands"]["80 m"]["receivers"] if r["class"] == "suburban"), [11, 12])
check("too few rural stations stops it", end("lf", lambda d, b: whole if d <= 7 else none), ("fewer ", ["ladder.json", "noise.npy", "places.json"]))
check("the RX888 flag comes through", json.loads((D / "ld/chosen.json").read_text())["ka9q"], [3])

# ---- the clock ----
d, h = R.solar([T0 + 12 * 3600 - 60], 0.0)
check("noon UTC at Greenwich on 1 October: the sun is 10 minutes fast", (int(h[0]), int(R.solar([T0 + 12 * 3600 - 60 - 11 * 60], 0.0)[1][0])), (12, 11))
check("the solar day turns at local midnight", [tuple(int(x[0]) for x in R.solar([T0 + s], lon)) for s, lon in ((0, -90.0), (0, 90.0), (23 * 3600, 90.0))],
      [(T0 // DAY - 1, 18), (T0 // DAY, 6), (T0 // DAY + 1, 5)])

# ---- the curves ----
t = np.arange(T0, T1, 120)
_, h = R.solar(t, -75.0)
rng = np.random.default_rng(2)
wave = 7 * np.cos(2 * np.pi * (h - 2) / 24)
level = (-140 + wave + rng.normal(0, 0.5, len(t))).astype("f4")
curve = R.noise_curve(t, level, -75.0)
check("a 14 dB daily cycle at local solar time", (round(R.swing(curve)), int(np.argmax(curve))), (14, 2))
check("missing levels don't matter", round(R.swing(R.noise_curve(t, np.where(rng.random(len(t)) < .3, np.nan, level), -75.0))), 14)
check("a missing hour could hold the peak: no swing", (math.isnan(R.swing(np.where(np.arange(24) < 23, 1.0, np.nan))), R.swing(np.where(np.arange(24) < 18, 1.0, np.nan), 18)), (True, 0.0))
check("an hour with 99 values has no median", int(np.isfinite(R.noise_curve(t[:720 * 3], level[:720 * 3], -75.0)).sum()), 0)

per_day = rng.normal(0, 3, 40)                                                      # each day's noise above or below its usual
nd, _ = R.solar(t, -75.0)
noisy = level + per_day[nd - nd.min()]
paths, times, snr = [], [], []
for p in range(12):
    at = np.sort(rng.choice(len(t), 3000, replace=False))
    dh, di = R.solar(t[at], -75.0)[1], nd[at] - nd.min()
    loss = 5 * np.sin(2 * np.pi * dh / 24)                                          # the path's own daily cycle
    paths.append(np.full(3000, p))
    times.append(t[at])
    snr.append(-60 - 3 * p + loss - 0.8 * per_day[di] + rng.normal(0, 1, 3000))
paths, times, snr = map(np.concatenate, (paths, times, snr))
k, cells = R.slope(times, paths, snr, t, noisy, -75.0)
check("the day-to-day slope, with both daily cycles present", (round(k, 2), cells > 5000), (-0.8, True))
flat = snr + 0.8 * per_day[R.solar(times, -75.0)[0] - nd.min()]
check("no effect gives no slope", abs(R.slope(times, paths, flat, t, noisy, -75.0)[0]) < 0.03, True)
few = R.solar(times, -75.0)[0] < nd.min() + 4
check("under 5 days gives none", R.slope(times[few], paths[few], snr[few], t, noisy, -75.0)[1], 0)
x, used = R.snr_curve(times, paths, snr, -75.0)
check("the SNR curve takes each path's level out", (used, abs(R.swing(x) - 10) < 1, 5 <= int(np.argmax(x)) <= 7), (12, True, True))
loud = np.concatenate([paths, np.full(20000, 0)]), np.concatenate([times, rng.choice(t, 20000)]), np.concatenate([snr, rng.normal(-60, 1, 20000)])
check("one busy path can't carry the curve", abs(R.swing(R.snr_curve(loud[1], loud[0], loud[2], -75.0)[0]) - R.swing(x)) < 1.5, True)
check("an hour with 4 paths has no value", np.isfinite(R.snr_curve(times[paths < 4], paths[paths < 4], snr[paths < 4], -75.0)[0]).any(), False)
check("a path with 19 decodes isn't used", R.snr_curve(times[:19], paths[:19], snr[:19], -75.0)[1], 0)

# ---- the verdicts ----
check("where the interval lies", [R.verdict((0, lo, hi), 10, True) for lo, hi in ((10, 14), (9.9, 14), (6, 10), (6, 9.9))], ["confirmed", "unclear", "unclear", "contradicted"])
check("and for the slope", [R.verdict((0, lo, hi), 0, False) for lo, hi in ((-1, -0.1), (-1, 0), (-1, 0.1), (0, 1), (0.1, 1))], ["confirmed", "unclear", "unclear", "unclear", "contradicted"])
check("a value just under the limit isn't rounded up to it", R.verdict(R.median_interval([9.99996] * 10), 10, True), "contradicted")
check("no read starts where it would meet the hour's other work", [(lambda f: f is None)(R.clear(dt.datetime(2026, 1, 1, 0, m))) for m in (0, 9, 26, 59)], [True] * 4)
for m in (10, 20, 25):
    refused(f"minute {m}", lambda: R.clear(dt.datetime(2026, 1, 1, 0, m)), "no read starts")
try:
    raise ValueError("K1ABC in FN42aa. Code: 241")
except ValueError as e:
    check("another failure's text isn't told", (R.told(e).startswith("FAILED: ValueError, server error 241, at test_m2"), "K1ABC" in R.told(e) or "FN42" in R.told(e)), (True, False))
check("7 receivers with a value are too few", (R.median_interval([12.0] * 7 + [float("nan")] * 3), R.verdict(None, 10, True)), (None, "too few receivers"))
mid, lo, hi = R.median_interval(list(range(8, 18)))
check("an interval round the median", (mid, lo < mid < hi), (12.5, True))

# ---- October's distributions see what they are for ----
good, stuck = month(1, bands=(103,)), month(2, bands=(103,))
for m in (good, stuck):
    m["rms"], m["c2"] = level[:len(m)], level[:len(m)] - 1 + rng.normal(0, .3, len(m))
stuck["c2"] = -181.7
stuck["ov"] = 0
q = R.distributions(np.concatenate([good, stuck]), {2})["80 m"]
check("a stuck c2 shows as a month-long run, one value and a wide gap", (q["longest_run_of_one_value"]["c2"][-1], q["share_of_the_commonest_value"]["c2"][-1], q["longest_run_of_one_value"]["rms"][-1] < 10), (31 * 720.0, 1.0, True))
over = month(1, bands=(103,)), month(2, bands=(103,))
for m in over:
    m["rms"], m["c2"] = (x + rng.normal(0, .3, len(m)) for x in (-140, -141))
over[0]["c2"][705:735] = -181.7                                    # 23:30 to 00:28
check("a run across midnight is one run", R.distributions(np.concatenate(over), set())["80 m"]["cycles_in_a_run_of_30_or_more_equal_values"], 30)
over[0]["c2"][705:735] = -141 + rng.normal(0, .3, 30)
over[0]["c2"][-15:] = over[1]["c2"][:15] = -181.7
check("two receivers' runs aren't joined", R.distributions(np.concatenate(over), set())["80 m"]["cycles_in_a_run_of_30_or_more_equal_values"], 0)
check("RX888 receivers are counted apart", (q["ka9q_receivers"], q["overload_ka9q"]["cycles"], q["overload_other_receivers"]["cycles"]), (1, 31 * 720, 31 * 720))

# ---- all of it, against a scratch server and a small extract ----
if os.environ.get("IONIS_TEST_CH_PORT"):
    import clickhouse_connect
    from ionis_eval import splits
    from ionis_extract import guard
    port = int(os.environ["IONIS_TEST_CH_PORT"])
    c = clickhouse_connect.get_client(host="127.0.0.1", port=port)
    for db in ("station", "wspr"):
        if c.query(f"SELECT count() FROM system.tables WHERE database = '{db}'").result_rows[0][0]:
            sys.exit(f"the scratch server already has {db}: not touched")
    try:
        for db in ("station", "wspr"):
            c.command(f"CREATE DATABASE IF NOT EXISTS {db}")
        c.command("CREATE TABLE station.site (registry_version UInt32, site_id UInt32, callsign String, square FixedString(4), locators Array(String), status Enum8('verified' = 1)) ENGINE = Memory")
        c.command("CREATE TABLE station.device (registry_version UInt32, device_id UInt32, site_id UInt32, rx_sign String, rx_id String) ENGINE = Memory")
        c.command("CREATE TABLE wspr.wsprdaemon_noise (time DateTime, site LowCardinality(String), receiver LowCardinality(String), rx_loc LowCardinality(String)) ENGINE = Memory")
        c.command("CREATE TABLE wspr.wsprdaemon_noise_silver (time DateTime('UTC'), rx_sign String, rx_id String, rx_grid Nullable(FixedString(4)), band Int32, segment Enum8('main' = 1, 'eu' = 2),"
                  " rms_level Nullable(Float32), c2_level Nullable(Float32), ov Nullable(UInt32), off_grid Bool) ENGINE = Memory")
        # 24 receivers in 24 squares, 12 in the country (north of 50) and 12 in a suburb; receiver 24 sealed; the transmitters are 101-106
        name = lambda i: f"K{i % 10}{chr(65 + i)}{chr(66 + i)}"
        sq = lambda i: f"J{'O' if i <= 12 else 'N'}{(i - 1) % 12 // 10}{(i - 1) % 12 % 10}"
        site = [[2, i, name(i), sq(i), [], "verified"] for i in range(1, 25)] + [[2, 100 + i, f"T{i}TX", "FN31", [], "verified"] for i in range(1, 7)]
        c.insert("station.site", site, column_names=["registry_version", "site_id", "callsign", "square", "locators", "status"])
        c.insert("station.device", [[2, 500 + i, i, name(i), "KA9Q_0" if i % 3 == 0 else "KIWI_0"] for i in range(1, 25)] + [[2, 600, 1, name(1), ""], [2, 601, 1, name(1), "Y" * 70]], column_names=["registry_version", "device_id", "site_id", "rx_sign", "rx_id"])
        c.command("INSERT INTO wspr.wsprdaemon_noise SELECT toDateTime('2025-10-05 00:00:00', 'UTC'), rx_sign, rx_id, concat(toString(s.square), 'ma') FROM station.device d JOIN station.site s USING (site_id)")
        c.command(f"INSERT INTO wspr.wsprdaemon_noise_silver SELECT toDateTime({T0} + 120 * n.number), rx_sign, rx_id, s.square, b, 'main',"
                  f" -140 + if(d.site_id <= 12, 8, 2) * cos(2 * pi() * ((n.number % 720) / 30 - 2) / 24) + (rand(1) % 100) / 100, if(n.number % 50 = 0, NULL, -141 + (rand(2) % 100) / 100),"
                  " if(n.number % 100 = 0, NULL, 0), false FROM (SELECT * FROM station.device WHERE device_id < 600) d JOIN station.site s USING (site_id) CROSS JOIN numbers(31 * 720) n CROSS JOIN (SELECT arrayJoin([103, 105, 107]) AS b) bb")
        c.command(f"INSERT INTO wspr.wsprdaemon_noise_silver SELECT toDateTime({T0}), repeat('X', 70), 'KIWI_0', NULL, 103, 'main', -140, -141, 0, false")
        c.command(f"INSERT INTO wspr.wsprdaemon_noise_silver SELECT toDateTime({T0}), '{name(1)}', repeat('Y', 70), '{sq(1)}', 103, 'main', -140, -141, 0, false")
        groups = grouping.build_groups([dict(zip(("site_id", "callsign", "square", "locators", "status"), r[1:])) for r in site])["group"]
        R.clear = lambda now=None: None                 # the hour's window is tested above

        def seal(stations=(), paths=()):
            for p in D.glob("sealed.json*"):
                p.unlink()
            splits.write_spec(str(spec), {"name": "sealed", "stations": list(stations), "paths": list(paths), "time": None, "time_blocks": [], "purge": [],
                                          "meta": {"seed": 28, "code_commit": "test", "inputs": {"x": "y"}, "created": "2026-01-01T00:00:00+00:00", "constants": splits.constants_checksum()}})

        far = splits.path_block("RR99", "AA00")
        root, spec = D / "extract", D / "sealed.json"
        con = duckdb.connect()
        con.execute("SET TimeZone = 'UTC'")

        def extract(receivers, tx=range(101, 107), grid="FN31"):
            files = []
            for i in range(31):
                f = root / "tier_a" / f"2025/10/{dt.date(2025, 10, 1) + dt.timedelta(days=i)}.parquet"
                f.parent.mkdir(parents=True, exist_ok=True)
                rx = " UNION ALL ".join(f"SELECT {500 + r} AS rx_device, '{sq(r)}' AS rx_grid" for r in receivers)
                con.execute(f"COPY (SELECT to_timestamp({T0 + i * DAY} + 1200 * n) AS cycle, rx_device::UINTEGER AS rx_device, rx_grid, b::INTEGER AS band, 'main' AS segment, t::UINTEGER AS tx_code, '{grid}' AS tx_grid,"
                            f" 23::TINYINT AS tx_power_dbm, 'WSPR-2' AS mode, CASE WHEN n % 3 = 0 OR (b = 105 AND rx_device >= 516) THEN 'not_decoded' ELSE 'decoded' END AS state, CASE WHEN n % 3 = 0 OR (b = 105 AND rx_device >= 516) THEN NULL ELSE -10 - n % 7 END::TINYINT AS snr, 0.1::DOUBLE AS dt_recent_median"
                            f" FROM range(72) r(n), ({rx}), (SELECT unnest([103, 105, 107]) AS b), (SELECT unnest({list(tx)}) AS t)) TO '{f}' (FORMAT parquet)")
                files.append({"path": f.relative_to(root).as_posix(), "sha256": manifest.sha256_file(f), "rows": 0})
            m = {"files": files}
            (root / manifest.MANIFEST).write_bytes(manifest.canonical(m))
            return __import__("hashlib").sha256(manifest.canonical(m)).hexdigest()

        land = np.full((60, 40), 11)
        land[20:40] = 21                                      # JO is 50-60 N, JN 40-50 N; half-degree cells from 60 N
        tiff(D / "land.tif", np.repeat(np.repeat(land, 12, 0), 12, 1), 64, 0.0, 60.0, 0.5 / 12)

        R.GRID_SHA256 = manifest.sha256_file(D / "land.tif")

        def go(digest, out, stations=(groups[24],), paths=(far,)):
            seal(stations, paths)
            q = guard.Guard(clickhouse_connect.get_client(host="127.0.0.1", port=port), "m2-test", dt.datetime.now(dt.timezone.utc) + dt.timedelta(minutes=10), R.LIMITS, D / "STOP", memory_floor=0)
            try:
                R.run(q, spec, D / "land.tif", root, digest, D / out)
            finally:
                q.close()

        good = extract(range(1, 24))
        go(good, "run")
        rep = json.loads((D / "run/reads.json").read_text())
        select = lambda sha: R.main(["select", str(D / "run"), "--extract", str(root), "--extract-sha256", sha])
        select(good)
        check("the sealed receiver is read, and dropped", (rep["receivers"]["sealed"], rep["noise"]["receiver_not_used"], rep["noise"]["kept"]), (1, 31 * 720 * 3, 23 * 31 * 720 * 3))
        check("a name over 64 characters, of a site or a receiver, is nobody's", (rep["noise"]["unknown_receiver"] + rep["noise"]["no_device_for_square"], {600, 601} & set(np.load(D / "run/noise.npy")["device"].tolist())), (2, set()))
        check("the sealed copy is gone", [p.name for p in D.glob("sealed*")], [])
        check("the extract it proved is recorded", rep["extract"]["sha256"], good)
        refused_exit("select takes only that extract", ["select", str(D / "run"), "--extract", str(root), "--extract-sha256", "0" * 64], "STOPPED: not the extract")
        before = (D / "run/snr.npy").read_bytes()
        select(good)
        check("select gives the same again", (D / "run/snr.npy").read_bytes() == before, True)
        check("no name, and no sealed device, in anything kept", any(name(i).encode() in p.read_bytes() for p in (D / "run").iterdir() for i in range(1, 25)) or 524 in np.load(D / "run/noise.npy")["device"], False)
        kinds = list(json.loads((D / "run/places.json").read_text())["where"].values())
        check("both kinds of place are found", (kinds.count("rural"), kinds.count("suburban")), (12, 11))
        res = R.analyse(D / "run")
        check("three suburban stations with 40 m, so it ends at D", (res["ladder"]["used"], res["ladder"]["rungs"]["B"]["chosen"]["40 m"]), (None, {"rural": 10, "suburban": 3}))

        # the places again, from the first run's noise file: the server still serves the sealed receiver and two the file lacks
        first = (D / "run/places.json").read_bytes()
        def again(sha=None):
            R.NOISE_SHA256 = sha or manifest.sha256_file(D / "run/noise.npy")
            q = guard.Guard(clickhouse_connect.get_client(host="127.0.0.1", port=port), "m2-test", dt.datetime.now(dt.timezone.utc) + dt.timedelta(minutes=10), R.LIMITS, D / "STOP", memory_floor=0)
            try:
                with contextlib.redirect_stdout(io.StringIO()) as said:
                    R.places(q, D / "land.tif", D / "run")
                return said.getvalue()
            finally:
                q.close()

        refused("places already kept aren't replaced", again, "already there")
        (D / "run/places.json").unlink()
        refused("another noise file stops it", lambda: again("0" * 64), "not the noise file")
        said = again()
        now, was = json.loads((D / "run/places.json").read_text()), json.loads(first)
        check("the places come back the same", {k: now[k] == was[k] for k in ("where", "longitude", "group")}, {"where": True, "longitude": True, "group": True})
        check("the sealed receiver is in no count and no file", (said, "524" in json.dumps(now)), ("receivers with a place 23 station groups 23 RX888 7\n", False))
        check("nor any name", any(name(i) in json.dumps(now) + said for i in range(1, 25)), False)
        select(good)
        check("and the same receivers are chosen from them", R.analyse(D / "run") == res, True)
        b80 = res["bands"]["80 m"]
        check("a 16 dB rural cycle is confirmed", (b80["rms"]["swing_10_db"], round(b80["rms"]["swing_median_and_interval_db"][0]), b80["suburban"]), ("confirmed", 16, "10 stations, chosen by rung B: too few to judge"))
        check("levels that are missing on the server arrive missing", int(np.isnan(np.load(D / "run/noise.npy")["c2"]).sum()), 23 * 3 * math.ceil(31 * 720 / 50))
        check("and missing overload counts", int((np.load(D / "run/noise.npy")["ov"] < 0).sum()), 23 * 3 * math.ceil(31 * 720 / 100))
        refused("a sealed transmitter in the extract stops it", lambda: go(good, "run2", (groups[24], groups[103])), "1 sealed")
        refused("a sealed receiver in the extract stops it", lambda: go(extract(range(1, 25)), "run3"), "1 sealed")
        refused("a sealed path in the extract stops it", lambda: go(extract(range(1, 24)), "run4", paths=(splits.path_block("FN31", sq(1)),)), "sealed")
        refused("a transmitter the registry lacks stops it", lambda: go(extract(range(1, 24), [101, 999]), "run5"), "can't be checked")
        refused("and a receiver it lacks", lambda: go(extract([*range(1, 24), 90]), "run5b"), "can't be checked")
        refused("and a transmission without a square", lambda: go(extract(range(1, 24), grid=""), "run5c"), "can't be checked")
        good = extract(range(1, 24))
        with open(root / "tier_a/2025/10/2025-10-09.parquet", "ab") as f:
            f.write(b"x")
        refused("a changed file stops it", lambda: go(good, "run6"), "not the file")
        refused("another extract stops it", lambda: go("0" * 64, "run7"), "not 000")
        (D / "run8").mkdir()
        try:
            go(good, "run8")
        except (FileExistsError, ValueError):
            pass
        check("a run that fails at once leaves no sealed copy", [p.name for p in D.glob("sealed*")], [])
        R.GRID_SHA256 = "0" * 64
        refused("another grid stops it", lambda: go(good, "run9"), "not the settlement grid")
        check("nor does that", [p.name for p in D.glob("sealed*")], [])
    finally:
        for db in ("station", "wspr"):
            c.command(f"DROP DATABASE IF EXISTS {db}")

print(f"\n{len(failures)} failures" if failures else "\nall pass")
sys.exit(1 if failures else 0)
