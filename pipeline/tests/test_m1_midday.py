"""Known answers for ionis_m1.midday: the counts against a plain re-count, the sealed exclusion, and each class of curve.

Run from pipeline/:  uv run python tests/test_m1_midday.py
"""

import datetime as dt
import io
import math
import random
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ionis_eval import grouping, splits, strata  # noqa: E402
from ionis_extract.exclusion import block_code  # noqa: E402
from ionis_m1 import midday as M  # noqa: E402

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


T0 = int(dt.datetime(2025, 1, 1, tzinfo=dt.timezone.utc).timestamp())
T1 = T0 + 31 * 86400


def rows(items):
    """(slot, tx, tx square, rx, rx square, snr, dbm[, wspr2, unknown])"""
    r = np.zeros(len(items), M.ROW)
    for i, (s, tx, a, rx, b, snr, dbm, *f) in enumerate(items):
        r[i] = (T0 + s * 120, T0 + s * 120, tx, rx, a, b, snr, dbm, *(f or (1, 0)), 111)
    return r


SQ = ["JO20", "JN58", "IO91", "KP20", "FN31", "EM12", "DN13", "PM95", "QF56", "GG66", "IM76", "RE78", "BL11", "AA00", "RR99", "JO21"]
code = lambda g: int(M._square(np.array([g.encode()]))[0])
blk = lambda a, b: block_code(*splits.unit_key("path", splits.path_block(a, b)))

# squares, blocks, geometry against the scalar functions everything else uses
check("squares that are none", M._square(np.array([b"JO20", b"jo20", b"", b"JO2", b"SO20", b"J020", b"JOAA"])).tolist(), [code("JO20")] * 2 + [-1] * 5)
pairs = [(a, b) for a in SQ for b in SQ]
A, B = (np.array([code(p[i]) for p in pairs]) for i in (0, 1))
check("path blocks as the extract codes them", M._block(A, B).tolist(), [blk(*p) for p in pairs])
for band in (10, 80):
    ok, bins, cor, mid = M.geometry(A, B, band, np.array([blk("JO20", "FN31")]))
    c = [(grouping.locator_centre(a), grouping.locator_centre(b)) for a, b in pairs]
    check(f"{band} m distance bins", bins.tolist(), [strata.distance_bin(band, grouping.distance_km(*x)) for x in c])
    check(f"{band} m sealed pairs", (~ok).tolist(), [blk(*p) == blk("JO20", "FN31") for p in pairs])
for a, b, lon in (("JO20", "JO20", 5.0), ("FN31", "JO20", None), ("PM95", "BL11", None)):
    (la, lo), (lb, lp) = grouping.locator_centre(a), grouping.locator_centre(b)
    v = [sum(x) for x in zip(*[(math.cos(math.radians(p)) * math.cos(math.radians(q)), math.cos(math.radians(p)) * math.sin(math.radians(q))) for p, q in ((la, lo), (lb, lp))])]
    want = math.degrees(math.atan2(v[1], v[0]))
    got = float(M.geometry(np.array([code(a)]), np.array([code(b)]), 10, np.array([0]))[3][0])
    check(f"midpoint of {a}-{b}", round((got - want + 180) % 360 - 180, 6), 0.0)
check("corridors", [M.CORRIDORS[int(M.geometry(np.array([code(a)]), np.array([code(b)]), 10, np.array([0]))[2][0])]
                    for a, b in (("JO20", "JN58"), ("JO20", "FN31"), ("FN31", "JO20"), ("FN31", "DN13"), ("JO20", "PM95"), ("PM95", "QF56"))],
      ["EU-internal", "EU-NA", "EU-NA", "NA-internal", "other", "other"])
check("equation of time, minutes, on 11 February, 3 November, 1 January",
      [round(60 * M.equation_of_time_h(dt.date(2025, m, d))) for m, d in ((2, 11), (11, 3), (1, 1))], [-14, 16, -3])

# what may be used
blocks = np.array([blk("JO20", "FN31")])
r = rows([(0, "A1AA", "JO20", "B1BB", "JN58", -20, 23), (0, "S1SS", "JO20", "B1BB", "JN58", -20, 23), (0, "A1AA", "JO20", "S1SS/P", "JN58", -20, 23),
          (0, "A1AA", "JO20", "C1CC", "FN31", -20, 23), (0, "A1AA", "FN42", "C1CC", "JO30", -20, 23), (0, "A1AA", "", "B1BB", "JN58", -20, 23), (0, "S1SS", "JO20", "B1BB", "", -20, 23)])
k, n = M.keep(r, lambda c: c.startswith("S1SS"), blocks, T0, T1)
check("sealed ends, sealed paths and rows without a square go", (len(k), n), (1, {"read": 7, "sealed_station": 3, "unreadable_callsign": 0, "sealed_path_only": 2, "no_square_only": 1, "kept": 1}))
seal = lambda c: "K1ABC" in grouping.identities(c)
odd = ["<K1ABC>", "K1ABC 1", "", "K1ABC\xe9".encode("latin-1"), "K1ABC/P", "K1ABC-2", "W1OK", "W1OK_KIWI", "DP0GVN.1"]
r2 = rows([(0, c, "JO20", "B1BB", "JN58", -20, 23) for c in odd] + [(0, "B1BB", "JO20", c, "JN58", -20, 23) for c in odd])
k, n = M.keep(r2, seal, blocks, T0, T1)
check("callsigns that can't be checked go, at either end", (n["sealed_station"], n["unreadable_callsign"], n["kept"], sorted({x.decode() for x in k["tx"]} - {"B1BB"})), (4, 8, 6, ["DP0GVN.1", "W1OK", "W1OK_KIWI"]))
refused("a row outside the days", lambda: M.keep(rows([(31 * 720, "A", "JO20", "B", "JN58", 0, 23)]), lambda c: False, blocks, T0, T1), "outside the days")
refused("a read into the sealed period", lambda: M.where("silver", "2026-05-01", "2026-07-01", (10,)), "sealed period")
check("every planned read stops before it", all(M.where(*v) for v in M.READS.values()), True)


# reading: a stand-in for the server
class Stream(io.BytesIO):
    pass


class Client:
    def __init__(self, data, n):
        self.data, self.n = data, n

    def before(self, *_): pass
    def query(self, sql): return type("R", (), {"result_rows": [(self.n,)]})
    def raw_stream(self, sql, fmt): return Stream(self.data)


with tempfile.TemporaryDirectory() as d:
    many = np.concatenate([r] * 3)
    many["band"][:7] = 103
    got = M.fetch(Client(many.tobytes(), 21), "silver-2025-01", lambda c: c.startswith("S1SS"), blocks, Path(d))
    saved = [np.load(Path(d) / f"silver-2025-01-{b}m.npy") for b in (10, 80)]
    check("a read keeps and splits by band", (got["read"], got["kept"], [len(s) for s in saved]), (21, 3, [2, 1]))
    check("nothing sealed on disk", any(b"S1SS" in p.read_bytes() for p in Path(d).iterdir()), False)
    refused("a read cut short", lambda: M.fetch(Client(many.tobytes()[:-M.ROW.itemsize], 21), "silver-2025-01", lambda c: False, blocks, Path(d)), "expected")
    refused("a read with an error text at its end", lambda: M.fetch(Client(many.tobytes() + b"Code: 241", 21), "silver-2025-01", lambda c: False, blocks, Path(d)), "expected")


# the counts, against a plain re-count
def plain(items, band, sealed_blocks, wspr2=False):
    bad = {i[0] for i in items if len(i) > 7 and i[8]}
    it = [i for i in items if i[0] not in bad and (not wspr2 or len(i) < 8 or i[7])]
    n, low = Counter(i[3] for i in it), defaultdict(lambda: 99)
    for i in it:
        low[i[3]] = min(low[i[3]], i[5])
    chosen = {x for x in n if n[x] >= 300 and low[x] <= -30}
    cand, heard = Counter(), Counter()
    by = defaultdict(list)
    for i in it:
        if i[6] == 23 and i[3] in chosen:
            by[i[0]].append(i)
    for s, v in by.items():
        sq = {}
        for c, g in ((1, 2), (3, 4)):
            for x in {i[c] for i in v}:
                m = Counter(i[g] for i in v if i[c] == x)
                sq[c, x] = min(m, key=lambda q: (-m[q], q))
        got = {(i[1], i[3]) for i in v}
        for t in {i[1] for i in v}:
            for q in {i[3] for i in v}:
                a, b = sq[1, t], sq[3, q]
                if blk(a, b) in sealed_blocks:
                    continue
                mid = float(M.geometry(np.array([code(a)]), np.array([code(b)]), band, np.array([0]))[3][0])
                day = dt.date(2025, 1, 1) + dt.timedelta(days=s // 720)
                solar = int((s % 720 / 30 + 1 / 60 + mid / 15 + M.equation_of_time_h(day) + 48) % 24)
                km = grouping.distance_km(grouping.locator_centre(a), grouping.locator_centre(b))
                key = (s // 720, s % 720 // 30, solar, strata.distance_bin(band, km), int(M.geometry(np.array([code(a)]), np.array([code(b)]), band, np.array([0]))[2][0]))
                cand[key] += 1
                heard[key] += (t, q) in got
    return cand, +heard


rnd = random.Random(1)
items = []
for _ in range(9000):
    t, q = rnd.randrange(12), rnd.randrange(8)
    items.append((rnd.randrange(3 * 720 // 12) * 12, f"T{t}TT", SQ[t] if rnd.random() < .8 else SQ[(t + 1) % 12], f"R{q}RR", SQ[q + 4] if rnd.random() < .9 else SQ[q],
                  rnd.randrange(-33 if q else -29, 5), rnd.choice([23, 23, 23, 30]), int(rnd.random() < .9), int(rnd.random() < .0005)))
items += [(3 * 720 - 1, "T1TT", "JO20", "FEW", "JN58", -31, 23, 1, 0)]
for band in (10, 80):
    for only in (False, True):
        c, h, info = M.count(rows(items), band, blocks, only)
        pc, ph = plain(items, band, set(blocks.tolist()), only)
        as_counter = lambda x: Counter({tuple(int(v) for v in k): int(x[tuple(k)]) for k in np.argwhere(x)})
        check(f"{band} m, WSPR-2 only {only}: candidates and heard equal a plain count", (as_counter(c) == pc, as_counter(h) == ph, info["slots_left_out_unknown"] > 0, info["receivers"]), (True, True, True, 7))

# a pair on a sealed path is neither heard nor a candidate
base = [(s, "T1TT", "JO20", "R1RR", "JN58", -31 if s % 2 else -10, 23) for s in range(400)] + [(s, "T2TT", "JN58", "R2RR", "FN31", -31, 23) for s in range(400)]
c0, h0, _ = M.count(rows(base), 10, np.array([-1]))
c1, h1, _ = M.count(rows(base), 10, blocks)
check("a sealed-path pair changes neither count's rest", (int(c0.sum()), int(c1.sum()), int(h0.sum()), int(h1.sum())), (1600, 1200, 800, 800))
check("the only cells it changes are that pair's", bool((c0 - c1)[..., 1].sum() == 400 and (c0 - c1).sum() == 400), True)


# judging
def month(rate, days=31, per=4000, noise=0.02, seed=3):
    """[day, 24] candidates and heard for an hourly rate."""
    g = np.random.default_rng(seed)
    c = np.full((days, 24), per)
    return c, g.binomial(per, np.clip(np.array([rate(h) for h in range(24)]) * g.normal(1, noise, (days, 1)), 0, 1))


check("a flat curve has none", M.trough(*month(lambda h: .1), M.SOLAR)["class"], "none")
check("a midday dip is a trough", M.trough(*month(lambda h: .07 if 11 <= h < 13 else .1), M.SOLAR)["class"], "trough")
check("a steady rise is none", M.trough(*month(lambda h: .05 + .004 * h), M.SOLAR)["class"], "none")
check("a dip of 5 % is unclear", M.trough(*month(lambda h: .095 if 11 <= h < 13 else .1, per=400), M.SOLAR)["class"], "unclear")
check("a few candidates are too few", M.trough(*month(lambda h: .1, per=2), M.SOLAR)["class"], "too few")


def cube(share, rate, band=10):
    """Two cells (150-1,000 and 2,000-4,000 km, EU-internal) at solar hour = UTC hour."""
    g, c, h = np.random.default_rng(5), np.zeros((31, 24, 24, len(M.LABELS[band]), 4), "i8"), np.zeros((31, 24, 24, len(M.LABELS[band]), 4), "i8")
    for u in range(24):
        for i, b in enumerate((1, 3, 4)):
            c[:, u, u, b, 0] = int(20000 * share(u)[i])
            h[:, u, u, b, 0] = g.binomial(c[:, u, u, b, 0], rate(u)[i])
    return c, h


noonish = lambda u: 11 <= u <= 14
mix = lambda u: (.8, .1, .1) if noonish(u) else (.3, .35, .35)
check("a trough that is only a change of mix is removed", M.judge(*cube(mix, lambda u: (.02, .12, .12)), 10)["verdict"], "removed by distance and corridor mix")
check("a trough within the long bins is not", M.judge(*cube(mix, lambda u: (.02, .08, .08) if noonish(u) else (.02, .12, .12)), 10)["verdict"], "not removed by distance and corridor mix")
check("no trough to begin with", M.judge(*cube(lambda u: (.3, .35, .35), lambda u: (.02, .12, .12)), 10)["verdict"], "no trough to begin with")
check("a trough and no 4,000-8,000 km paths is not settled", M.judge(*cube(lambda u: (.8, .2, 0) if noonish(u) else (.3, .7, 0), lambda u: (.02, .12, .12)), 10)["verdict"], "not settled")

# the fixed mix: cells missing outside the windows still count, cells missing inside them settle nothing, small samples neither
long_dip = lambda u: (.02, .08, .08) if 12 <= u < 14 else (.02, .12, .12)
c, h = cube(lambda u: (.02, .49, .49), long_dip)
for x in (c, h):
    x[:, 0, 0, 3:, :] = 0                                # no long-path candidates at 00 UTC
got = M.judge(c, h, 10)
check("cells empty at midnight only are kept", (got["fixed_mix"]["candidates_covered"], got["fixed_mix"]["class"], got["verdict"]), (1.0, "trough", "not removed by distance and corridor mix"))
for x in (c, h):
    x[:, 9:11, :, 3:, :] = 0                             # and none in the morning window
got = M.judge(c, h, 10)
check("cells empty in a window: not settled, never removed", (got["fixed_mix"]["candidates_covered"] < .95, got["fixed_mix"]["class"], got["verdict"] == "removed by distance and corridor mix"), (True, "too few", False))
c, h = (np.zeros((31, 24, 24, 6, 4), "i8") for _ in range(2))
for u in range(24):
    c[:, u, u, 1, 0], h[:, u, u, 1, 0] = 94996, 9500
    c[:, u, u, 3, 0] = 0 if u == 12 or u == 13 else 5004 * 24 // 22
check("94.996 % covered isn't rounded up to enough", (M.fixed_mix(c, h)["candidates_covered"], M.fixed_mix(c, h)["class"]), (0.95, "too few"))
c, h = cube(lambda u: (.3, .35, .35), lambda u: (.02, .12, .12))
check("a small sample is too few for the fixed mix too", M.fixed_mix(c // 3000, h // 3000)["class"], "too few")
c, h = cube(mix, lambda u: (.02, .08, .12) if 11 <= u < 13 else (.02, .12, .12))
c[..., 4, :], h[..., 4, :] = c[..., 4, :] // 2000, 0
check("a proven trough at 2,000-4,000 km is not removed, whatever 4,000-8,000 km lacks",
      (M.judge(c, h, 10)["by_solar"]["4,000-8,000 km, all"]["class"], M.judge(c, h, 10)["verdict"]), ("too few", "not removed by distance and corridor mix"))

print(f"\n{len(failures)} failures" if failures else "\nall pass")
sys.exit(1 if failures else 0)
