"""The DC4 checks over the extract (ionis_m2/health.py), on made-up data only. Run: uv run python tests/test_m2_health.py"""
import datetime as dt
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import duckdb
import numpy as np
import pandas

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ionis_extract import manifest  # noqa: E402
from ionis_m2 import health as H, receivers as R  # noqa: E402
from ionis_m2 import quiet as Q

bad = 0


def check(name, got, want):
    global bad
    ok = got == want
    bad += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {got}" + ("" if ok else f" (want {want})"))


def refused(name, f, why):
    try:
        f()
        check(name, "went through", why)
    except R.Refused as e:
        check(name, why in str(e), True)


P, F, U = H.PASS, H.FAIL, H.UNKNOWN
rng = np.random.default_rng(3)

# ---- repeated constant ----
v = rng.normal(-140, 1, 100)
v[10:40], v[50:79], v[90] = -150, -150, np.nan
check("30 equal values fail, 29 don't, a missing one is unknown", [np.bincount(H.constant(v), minlength=3).tolist(), int(H.constant(v)[90])], [[69, 30, 1], 2])


# ---- flat floor: whole days as (spread, median) ----
def fl(*days, n=720, at=None):
    s, m = (np.array(x, float) for x in zip(*days))
    return H.floor(np.arange(len(days)) if at is None else np.array(at), s, m, np.full(len(days), n) if np.isscalar(n) else np.array(n)).tolist()


ok, dead = (9, -140), (2.5, -170)
check("a drop of 30 dB with 2.5 dB of spread fails, and the day before with it", fl(*[ok] * 10, (43, -141), dead, dead, dead), [P] * 10 + [F] * 4)
check("a floor of 30 days never becomes normal, and the day after it is out", fl(*[ok] * 10, *[dead] * 30, (30, -141), ok, ok), [P] * 9 + [F] * 32 + [P, P])
check("a steady noisy site passes once it can be judged", fl(*[(1, -120)] * 20), [U] * 7 + [P] * 13)
check("a drop under 6 dB passes, one of 6 fails", (fl(*[ok] * 8, (1, -145.9))[-1], fl(*[ok] * 8, (1, -146))[-1]), (P, F))
check("3 dB of spread can't fail, even with no history", (fl((3, -170)), fl(*[ok] * 8, (3, -170))[-1]), ([P], P))
check("6 earlier days are too few to judge by", fl(*[ok] * 6, dead)[-1], U)
check("a gap in the record: the day before isn't the day before", fl(*[ok] * 8, dead, at=[*range(8), 20]), [P] * 8 + [F])
check("few readings are unknown, whatever the spread, and never in the baseline", (fl(*[ok] * 8, (1, -170), (5, -140), n=[720] * 8 + [359] * 2)[-2:], fl(*[ok] * 9, dead, n=[359] * 9 + [720])[-1]), ([U, U], U))
check("a short day before a failed one stays unknown", fl(*[ok] * 8, (9, -140), dead, n=[720] * 8 + [100, 720])[-3:], [P, U, F])
check("dead for 90 days stays failed, though its baseline is over 60 days old", fl(*[ok] * 10, *[dead] * 90, (30, -141), ok), [P] * 9 + [F] * 92 + [P])
check("dead for 90 days with short days in it", fl(*[ok] * 10, *[dead] * 90, ok, n=[720] * 10 + [720] * 40 + [100] + [720] * 49 + [720]), [P] * 9 + [F] * 41 + [U] + [F] * 50)
check("a spell can't start against days over 60 days old", (fl(*[ok] * 8, dead, at=[*range(8), 61])[-1], fl(*[ok] * 8, dead, at=[*range(8), 62])[-1]), (F, U))
check("six days left after a spell are too few to judge the next even day", fl(*[ok] * 7, (1, -170), ok, (1, -140)), [P] * 6 + [F] * 3 + [U])
check("spells a day apart don't use up the baseline", fl(*[ok] * 8, *[dead, ok] * 3), [P] * 7 + [F] * 7)
check("a second spell is judged afresh", fl(*[ok] * 9, dead, ok, ok, dead, ok, ok), [P] * 8 + [F] * 3 + [F, F, F, P])
check("no reading at all is unknown", fl(ok, (np.nan, np.nan), n=[720, 0]), [P, U])
check("7 days, then dead: taking out the edge day doesn't end the spell", fl(*[ok] * 7, *[(1, -170)] * 3, ok), [P] * 6 + [F] * 5)
check("a gap after a failed day: the next day isn't its neighbour", fl(*[ok] * 8, dead, (9, -140), at=[*range(9), 20]), [P] * 7 + [F, F, P])
check("a short day at the old level doesn't end the spell; the full day after it does", fl(*[ok] * 8, dead, (1, -140), ok, n=[720] * 9 + [100, 720]), [P] * 7 + [F] * 2 + [U, P])
check("a short day still down, or one without a reading, doesn't end it", fl(*[ok] * 8, dead, (1, -170), (np.nan, np.nan), dead, ok, ok, n=[720] * 9 + [100, 0] + [720] * 3), [P] * 7 + [F, F, U, U, F, F, P])
t = np.arange(12 * 720) * 120
x = rng.normal(-140, 3, len(t))
x[10 * 720 + 360:] = rng.normal(-172, .6, len(t) - 10 * 720 - 360)
check("from readings: dead from noon of the 11th day", H.floor(*H.daily(t, x)).tolist(), [P] * 10 + [F, F])

# ---- steps that keep their spread ----
s = lambda *m: H.steps(np.arange(len(m)), np.full(len(m), 9.), np.array(m, float), np.full(len(m), 720), np.zeros(len(m), int))
check("a change of gain is one step, on its day", s(*[-140] * 10, *[-162] * 10), [(10, -22.0)])
check("up counts too, 9 dB doesn't, and one odd day isn't a step", (s(*[-140] * 10, *[-128] * 10), s(*[-140] * 10, *[-131] * 10), s(*[-140] * 10, -170, *[-140] * 10)), ([(10, 12.0)], [], []))

check("a floor that is even isn't a normal spread", H.steps(np.arange(20), np.ones(20), np.array([-140.] * 10 + [-120] * 10), np.full(20, 720), np.zeros(20, int)), [])

# ---- clock ----
h = 3600
T = np.array([0, 10 * h, 40 * h, 50 * h, 100 * h])
off = np.array([.1, .2, 1.5, np.nan, .1])
c = np.array([10 * h, 5 * h, 40 * h, 20 * h, 50 * h, 70 * h, 100 * h, 110 * h])
got, far = H.clock(c, T, off)
check("own value; between two good; own bad; the next is bad but 20 h off; after a bad one; nothing near after; own; nothing after", got.tolist(), [P, P, F, F, F, U, P, U])
check("where the 24-hour rule was needed", far.tolist(), [False, True, False, True, True, True, False, True])
check("the edges: 1 s passes, 24 h counts, a second more doesn't", (H.clock(np.array([0]), np.array([0]), np.array([-1.]))[0].tolist(), H.clock(np.array([H.DAY]), np.array([0, 2 * H.DAY]), np.array([0., 0]))[0].tolist(),
      H.clock(np.array([H.DAY + 1]), np.array([0, 2 * H.DAY]), np.array([0., 0]))[0].tolist()), ([P], [P], [U]))
check("the later value begins its hour after the cycle: at 1 h it could hold the cycle's own decode", [H.clock(np.array([1000]), np.array([0, 1000 + x]), np.array([0., 0]))[0].tolist() for x in (120, 3600, 3601)], [[U], [U], [P]])
e_ = H.epoch(H.END)
check("nothing from after the training end is used", [H.clock(np.array([e_ - 7200]), np.array([e_ - 9000, e_ + x]), np.array([0., 0]))[0].tolist() for x in (-120, 0)], [[P], [U]])
check("6 hours in place of 24", H.clock(np.array([10 * h]), np.array([3 * h, 12 * h]), np.array([0., 0]), 6 * h)[0].tolist(), [U])
check("a receiver with no value at all", H.clock(c, T, off * np.nan)[0].tolist(), [U] * 8)

# ---- overload ----
oct1 = (dt.date(2025, 10, 1) - dt.date(1970, 1, 1)).days
o = lambda ov, rx, day=oct1, pos=(): H.overload(np.array([ov]), rx, np.array([day]), pos).tolist()[0]
check("above 0; 0 elsewhere; 0 at an RX888; the same with a count within 7 days; before the fault; missing", (o(1, True), o(0, False), o(0, True), o(0, True, pos=[oct1 + 7]), o(0, True, oct1 - 300), o(-1, False)), (F, P, U, P, P, U))

# ---- all of it, from daily files as the extract has them ----
with tempfile.TemporaryDirectory() as d:
    D = Path(d)
    root = D / "e"
    first, n = dt.date(2025, 10, 17), 30
    H.START = first
    rows = {}
    for dev, kind in ((1, "good"), (2, "dead"), (3, "stuck count"), (4, "quiet"), (5, "never decodes 10 m"), (6, "unlisted")):
        for b in (103, 111) if dev == 5 else (103,):
            t = H.epoch(first) + 120 * np.arange(n * 720)
            z = pandas.DataFrame({"e": t, "rx_device": dev, "band": b, "segment": "main", "rx_grid": "JO00", "mode": "WSPR-2", "state": "decoded", "rms_level": rng.normal(-140, 3, len(t)), "ov": 0, "decodes_24h": 9, "dt_recent_median": .1, "distance_km": 900})
            if dev == 1:
                z.loc[z.index % 720 == 5, "ov"] = 4
            if dev == 2:
                z.loc[z.index >= 20 * 720, "rms_level"] = rng.normal(-170, .5, 10 * 720)
            if dev == 4:
                z.loc[(z.index % 720 >= 100) & (z.index % 720 < 200), ["dt_recent_median", "state"]] = [np.nan, "not_decoded"]
            if b == 111:
                z["state"] = "not_decoded"
            if dev == 6:                                                       # what the day after the training part would say, if it were read
                extra = z[-720:].assign(e=z.e[-720:] + 86400, ov=9, dt_recent_median=5.)
                z = pandas.concat([z, extra])
            if dev == 5 and b == 103:
                z.loc[z.index == 7000, "dt_recent_median"] = np.nan
            if dev == 5 and b == 111:
                z.loc[z.index == 7000, "dt_recent_median"] = 2.
                z.loc[z.index != 7000, "dt_recent_median"] = np.nan
            rows[dev, b] = z
    allr = pandas.concat(rows.values())
    allr = pandas.concat([allr, allr.assign(state="not_decoded", decodes_24h=8)])              # two trials in each cycle
    db = duckdb.connect()
    db.execute("SET TimeZone = 'UTC'")
    files = []
    for i in range(n + 1):
        day = first + dt.timedelta(days=i)
        f = root / "tier_a" / f"{day:%Y/%m}" / f"{day}.parquet"
        f.parent.mkdir(parents=True, exist_ok=True)
        lo = H.epoch(day)
        db.execute(f"COPY (SELECT * EXCLUDE (e), to_timestamp(e) AS cycle FROM allr WHERE e >= {lo} AND e < {lo + 86400}) TO '{f}' (FORMAT PARQUET)")
        files.append({"path": str(f.relative_to(root)), "sha256": manifest.sha256_file(f), "rows": db.execute("SELECT count(*) FROM read_parquet(?)", [str(f)]).fetchone()[0]})
    m = {"files": files}
    (root / manifest.MANIFEST).write_text(json.dumps(m))
    sha = hashlib.sha256(manifest.canonical(m)).hexdigest()
    refused("another extract", lambda: H.collect(D / "o", root, "0" * 64), "not the extract")
    H.collect(D / "o", root, sha, "2025-10")
    check("one month on its own", sorted(p.name for p in (D / "o").iterdir()), ["2025-10.parquet", "2025-10.parquet.json"])
    refused("judged on part of it", lambda: H.judge(D / "o", D / "k"), "not exactly the months")
    before = (D / "o/2025-10.parquet").stat().st_mtime_ns
    H.collect(D / "o", root, sha)
    check("a month that is there isn't made again", (D / "o/2025-10.parquet").stat().st_mtime_ns == before, True)
    check("one row a cycle, and November stops at the 15th", db.execute("SELECT count(*), max(time) FROM read_parquet(?)", [str(D / "o/*.parquet")]).fetchone(), (7 * n * 720, H.epoch(dt.date(2025, 11, 16)) - 120))
    (D / "k").mkdir()
    k = np.zeros(5, R.NOISE)
    k["device"] = range(1, 6)
    np.save(D / "k/noise.npy", k)
    (D / "k/places.json").write_text(json.dumps({"ka9q": [3], "longitude": {"1": 90.0, "3": 90.0}}))
    res = H.judge(D / "o", D / "k")
    c, nov = res["by_band_segment_month"], json.loads((D / "o/passing.json").read_text())["103 main 202511"]
    x = c["103 main 202511"]
    full = 15 * 720
    # the first and last cycle of a record have no decode on one side of them
    check("each receiver's passing cycles in November", nov, {"1": [full - 15 - 1, full], "2": nov.get("2"), "4": [full - 1, full], "5": [full - 1, full]})
    check("the dead one passes to the day before it died: 1 to 4 November", nov["2"], [4 * 720, full])
    check("RX888 stuck at 0, and a receiver not known to be one or not, are unknown", (x["overload_unknown"], x["receivers"], x["receivers_passing"], x["receivers_passing_with_unknown_overload"]), (2 * full, 6, 4, 6))
    check("without the overload rule the 15 cycles come back, and the two receivers", x["pass_without_overload_rule"] - x["pass"], 15 + 2 * (full - 1))
    check("quiet hours aren't lost", (x["clock_fail"], x["clock_unknown"], x["clock_stand_in"], x["clock_stand_in_passed"]), (0, 0, 15 * 100, 15 * 100))
    ten = c["111 main 202511"]
    check("a band never decoded is unknown on schedule, and only that", (ten["schedule_unknown"], ten["schedule_alone"], ten["pass"]), (full, full, 0))
    check("overload while stuck, by kind", {k: v["every_cycle_unknown"] for k, v in res["overload_while_the_count_was_stuck"].items()}, {"rx888": 1, "other": 0, "not_known": 1})
    check("one band's bad clock counts on the other, where it has none", (c["103 main 202510"]["clock_fail"], c["111 main 202510"]["clock_fail"]), (1, 1))
    check("by solar hour adds up", {k: int(np.sum(v)) for k, v in res["overload_by_solar_hour_pass_fail_unknown"].items()}, {"103 not_known": n * 720, "103 other": 4 * n * 720, "103 rx888": n * 720, "111 other": n * 720})
    g = dict(zip(res["by_solar_hour_rows"], res["by_solar_hour"]["103 main 202511"]))
    check("the losses add up by solar hour and by combination", (sum(g["cycles"]), sum(g["pass"]), sum(g["overload_unknown"]), sum(x["lost_by_combination"].values())), (x["cycles"], x["pass"], x["overload_unknown"], x["cycles"] - x["pass"]))
    check("floor days under three limits", res["floor_days_failed_by_spread_limit"]["103 main"], {"2 dB": 11, "3 dB": 11, "4 dB": 11, "days": 6 * n})
    fails = np.array(res["overload_by_solar_hour_pass_fail_unknown"]["103 other"])[:, 1]
    check("the known longitude is used, the square's middle otherwise", (res["receivers_with_longitude_from_the_square"], np.flatnonzero(fails).tolist()), (4, [6]))
    who = res["overload_by_receiver"]
    q = Q.run(D / "o", D / "quiet.json", root)
    lost = sum(v["schedule_alone"] for k, v in c.items() if k.startswith(f"{Q.BAND} "))
    w = {"rule_1": {Q.UNSURE: lost}, "rule_2": {Q.UNSURE: lost}}
    check("the 10 m check finds step 9's loss: never a decode, so no limit could save it", (q["band"], q["lost_to_the_schedule_rule_alone"], q["by_cause"], q["decision"]), ("10 m", lost, {"a decode on one side only, or none": w}, "the limit stays"))
    text = H.table(c)
    check("the table names its bands", (f"  10 m {c[f'{Q.BAND} main 202511']['receivers']}/" in text, "15 m" in text), (True, False))
    check("overload by receiver: known, and all unknown isn't none", (who[1]["share_of_the_known"], who[3]["share_of_the_known"], who[3]["pass_fail_unknown"]), (round(1 / 720, 4), None, [0, 0, n * 720]))
    check("part months are named", res["part_months"], {"2025-10": "2025-10-17 to 2025-10-31", "2025-11": "2025-11-01 to 2025-11-15"})
    note = json.loads((D / "o/2025-10.parquet.json").read_text())
    (D / "o/2025-10.parquet.json").write_text(json.dumps({**note, "extract": "0" * 64}))
    refused("resumed over a month of another extract", lambda: H.collect(D / "o", root, sha), "another extract")
    refused("judged over two extracts", lambda: H.judge(D / "o", D / "k"), "two extracts")
    (D / "o/2025-10.parquet.json").write_text(json.dumps(note))
    H.END = dt.date(2025, 11, 17)
    H.collect(D / "late", root, sha)
    H.END = dt.date(2025, 11, 16)
    refused("a month that runs past the end", lambda: H.judge(D / "late", D / "k"), "lack a day")
    check("no day is without data", (res["months_without_data"], res["days_without_data"]), ([], []))

    # a whole month lost, and one day beside it, between two that aren't
    def lose(days, rows=0):
        r2 = D / f"gap{len(list(D.glob('gap*')))}"
        lost = []
        for i in range(75):
            day = dt.date(2025, 9, 2) + dt.timedelta(days=i)
            f = r2 / "tier_a" / f"{day:%Y/%m}" / f"{day}.parquet"
            f.parent.mkdir(parents=True, exist_ok=True)
            gone = days[0] <= day <= days[1]
            shift = (day - first).days
            db.execute(f"COPY (SELECT * EXCLUDE (e), to_timestamp(e + {(shift % n - shift) * -86400}) AS cycle FROM allr WHERE rx_device = 1 AND e >= {H.epoch(first) + shift % n * 86400}"
                       f" AND e < {H.epoch(first) + (shift % n + 1) * 86400} AND {not gone}) TO '{f}' (FORMAT PARQUET)")
            lost.append({"path": str(f.relative_to(r2)), "sha256": manifest.sha256_file(f), "rows": rows if gone else 1440})
        (r2 / manifest.MANIFEST).write_text(json.dumps({"files": lost}))
        return r2, hashlib.sha256(manifest.canonical({"files": lost})).hexdigest()

    H.START = dt.date(2025, 9, 2)
    r2, s2 = lose((dt.date(2025, 9, 30), dt.date(2025, 10, 31)))
    H.collect(D / "g", r2, s2)
    gap = H.judge(D / "g", D / "k")
    check("a month without data is named, and isn't one where nobody passed", (gap["months_without_data"], len(gap["days_without_data"]), gap["days_without_data"][0], [k for k in gap["by_band_segment_month"] if k.endswith("202510")]), (["2025-10"], 32, "2025-09-30", []))
    x = gap["by_band_segment_month"]
    check("the schedule isn't proved across it, on the last cycle before and the first after", (x["103 main 202509"]["schedule_unknown"], x["103 main 202511"]["schedule_unknown"]), (2, 2))
    refused("a month with rows by the manifest that arrives empty", lambda: H.collect(D / "h", *lose((dt.date(2025, 10, 1), dt.date(2025, 10, 31)), 1440)), "1,440 trials by the manifest, 0")
    refused("and one day of it", lambda: H.collect(D / "i", *lose((dt.date(2025, 10, 5), dt.date(2025, 10, 5)), 1440)), "2025-10-05")
    note = json.loads((D / "g/2025-10.parquet.json").read_text())
    (D / "g/2025-10.parquet.json").write_text(json.dumps({**note, "receiver_cycles": 5}))
    refused("a note that doesn't fit its file", lambda: H.judge(D / "g", D / "k"), "not the rows its note gives")
    (D / "g/2025-10.parquet.json").write_text(json.dumps(note))
    H.MOST = 0
    refused("the memory stop", lambda: H.judge(D / "g", D / "k"), "memory passed")
    H.MOST = 48
    for f in ("health.json", "passing.json"):
        (D / "g" / f).unlink()
    real, calls = H.memory, []
    H.memory = lambda done: (calls.append(done), real(done))[1] if len(calls) < 2 else (_ for _ in ()).throw(R.Refused(f"memory passed after {done}"))
    refused("memory passed by the last receiver's own work", lambda: H.judge(D / "g", D / "k"), "memory passed after 1")
    check("and nothing was written", [f for f in ("health.json", "passing.json") if (D / "g" / f).exists()], [])
    H.memory = real
    H.START = first
    # one cycle whose trials disagree on the receiver's reading
    f = root / files[0]["path"]
    db.execute(f"COPY (SELECT * REPLACE (CASE WHEN state = 'decoded' AND epoch(cycle) = {H.epoch(first)} THEN -99 ELSE rms_level END AS rms_level) FROM read_parquet('{f}')) TO '{f}.new' (FORMAT PARQUET)")
    Path(f"{f}.new").replace(f)
    refused("a changed file", lambda: H.collect(D / "p", root, sha), "not the file the manifest records")
    m["files"][0]["sha256"] = manifest.sha256_file(f)
    (root / manifest.MANIFEST).write_text(json.dumps(m))
    refused("a cycle with two readings stops it, and leaves no month behind", lambda: H.collect(D / "p", root, hashlib.sha256(manifest.canonical(m)).hexdigest()), "more than one value")
    check("no month file", list((D / "p").glob("*.parquet")), [])
    H.START = first - dt.timedelta(days=1)
    refused("a day the extract lacks", lambda: H.collect(D / "q", root, hashlib.sha256(manifest.canonical(m)).hexdigest()), "every day")

print("all pass" if not bad else f"{bad} failures")
sys.exit(bool(bad))
