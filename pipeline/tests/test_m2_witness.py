"""Known answers for ionis_m2.witness: which made-up witnesses pass, which fail and why.

Run from pipeline/:  uv run python tests/test_m2_witness.py      (IONIS_TEST_CH_PORT: also the reads, against a scratch server)
"""

import datetime as dt
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ionis_eval import grouping, splits  # noqa: E402
from ionis_m2 import receivers as R  # noqa: E402
from ionis_m2 import transmitters as T  # noqa: E402
from ionis_m2 import witness as W  # noqa: E402

failures = []


def check(name, got, want):
    ok = got == want
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {str(got)[:150]}" + ("" if ok else f" (want {str(want)[:250]})"))
    if not ok:
        failures.append(name)


# ---- places ----
bits = lambda *d: sum(1 << (x - 1) for x in d)
month = bits(*range(1, 29))
check("one locator on ten days or more", [W.location(n, at) for n, at in (("K1ABC", {"FN31PR": bits(*range(1, 11))}), ("K1ABC", {"FN31PR": bits(*range(1, 10))}), ("K1ABC", {"FN31PR": month, "FN31QR": 1}), ("K1ABC", {}), ("K1ABC", None), ("K1ABC/P", {"FN31PR": month}))],
      [("FN31PR", None), (None, "locator on too few days"), (None, "two or more locators"), (None, "no 6-character locator"), (None, "no 6-character locator"), (None, "portable")])
check("days from several lines add up once; four characters say nothing", W.where([("A", "FN31PR", 3), ("A", "FN31PR", 6), ("A", "FN31", 8), ("B", "JO01", 1)]), {"A": {"FN31PR": 7}})
check("too near, subsquares that touch, right, too far", [W.apart("FN31PR", x) for x in ("FN31PR", "FN31QR", "FN31PT", "FN31RR", "FN31XR")], ["under 5 km", "subsquares under 3 km apart", "under 5 km" if grouping.distance_km(grouping.locator_centre("FN31PR"), grouping.locator_centre("FN31PT")) < 5 else "subsquares under 3 km apart" if W.gap_km("FN31PR", "FN31PT") < 3 else None, None, "over 50 km"])
rng = np.random.default_rng(1)


def corner(loc):
    la, lo = grouping.locator_centre(loc)
    return [(la + i * 1.25 / 60, lo + j * 2.5 / 60) for i in (-1, -.5, 0, .5, 1) for j in (-1, -.5, 0, .5, 1)]


worst = 0
for _ in range(300):
    a = "FN31" + "".join(chr(65 + i) for i in rng.integers(0, 24, 2))
    b = "FN3" + str(rng.integers(0, 3)) + "".join(chr(65 + i) for i in rng.integers(0, 24, 2))
    worst = max(worst, W.gap_km(a, b) - min(grouping.distance_km(p, q) for p in corner(a) for q in corner(b)))
check("the gap is never more than the nearest two points", worst < 1e-3, True)
check("3.004 km apart is enough", (W.apart("KQ01AB", "KQ01CC"), round(W.gap_km("KQ01AB", "KQ01CC"), 2)), (None, 3.0))
# ---- the sun ----
at = dt.datetime(2003, 10, 17, 19, 30, 30, tzinfo=dt.timezone.utc).timestamp()
check("the sun's height, against the published worked example of NREL's SPA (39.872 degrees before refraction)", abs(float(W.elevation(at, 39.742476, -105.1786)) - 39.872) < 0.02, True)
KIND = W.sun_class("FN31PR", "FN31RR")
check("October has day, twilight and night, and noon is day", ((np.bincount(KIND) > 1000).tolist(), int(KIND[17 * 30]), int(KIND[5 * 30])), ([True] * 3, 0, 2))

# ---- the judgement ----
N, PER_DAY = W.SLOTS, W.HOURS * W.MINUTES
minute, day = np.arange(N) % 30, np.arange(N) // PER_DAY
BEACON = np.isin(minute, (1, 11, 21))


def judged(sent=BEACON, snr=None, power=23, noise=-130., recorded=True, kind=KIND, rate=W.RATE, extra=None):
    s = np.flatnonzero(sent)
    full = lambda v: (np.full(N, v, float) if np.isscalar(v) else np.asarray(v, float))[s]
    v, p, n = full(0. if snr is None else snr), full(power), full(noise)
    if extra:
        s, v, p, n = (np.r_[x, y] for x, y in zip((s, v, p, n), extra))
    o = np.random.default_rng(3).permutation(len(s))
    return W.judge(s[o], v[o], p[o], n[o], kind, recorded, rate)


good = judged()
check("a perfect witness passes", (good["why"], good["pattern"], good["level"], {k: v["share"] for k, v in good["classes"].items()}), ([], {"odd_days": [1, 11, 21], "even_days": [1, 11, 21]}, {"0.8": "steady", "1.0": "steady", "1.2": "steady"}, {"day": 1, "twilight": 1, "night": 1}))
check("its slots are all there", (len(good["_due"]), sum(v["slots"] for v in good["classes"].values()), sum(v["slots"] for v in good["halves"].values())), (3 * 744,) * 3)
night = BEACON & ~((KIND == 2) & (np.random.default_rng(5).random(N) < 0.03))
check("misses only at night, over 98 % in both halves", (lambda r: (min(v["share"] for v in r["halves"].values()) >= .98, r["why"]))(judged(night)), (True, ["under the rate in a class"]))
one = minute == 1                                       # one slot an hour: an odd half of 384, so 7 misses are 98.2 % and 8 are 97.9 %
ends = np.where(np.arange(N) // 30 % 2 == 0, 0, 2)     # day and night by turns, so neither class decides
check("7 misses in a half of 384 pass, 8 don't", [judged(one & ~np.isin(np.arange(N), np.flatnonzero(one)[:k]), kind=ends)["why"] for k in (7, 8)], [[], ["under the rate in a half"]])
rand = np.random.default_rng(7).random(N) < 0.2
check("a sender using a random fifth of the slots", judged(rand)["why"], ["no pattern in a half"])
half = np.where(day % 2 == 0, minute == 5, (minute == 5) & (np.arange(N) // 30 % 9 != 0))        # all odd days, 89 % of the even days' hours
check("a minute heard in all odd days and 89 % of even ones", judged(half)["why"], ["no pattern in a half"])
both = judged(half | (minute == 1))
check("beside a good minute, its odd days' pattern judges the even days and fails them", (both["pattern"], both["why"][0], both["halves"]["odd_days"]["share"]), ({"odd_days": [1, 5], "even_days": [1]}, "under the rate in a half", 1.0))
check("a silent week", judged(BEACON & ~((day >= 10) & (day < 17)))["why"][0], "no pattern in a half")
two = judged(BEACON & (day != 9) & (day != 20))
check("two silent days are misses, and days that moved", (two["why"], two["snr"]), (["under the rate in a half", "under the rate in a class"], "steady"))
check("a power change", judged(power=np.where(day < 30, 23, 30))["why"], ["stated power changes"])
fade = np.random.default_rng(9).normal(0, 4, N)
check("a fading path", judged(snr=fade)["why"], ["level not steady"])
check("a small one is fine", judged(snr=fade / 2)["why"], [])
check("a level 4 dB lower at night", judged(snr=np.where(KIND == 2, -4, 0))["why"], ["level not steady"])
check("2 days 5 dB off pass, 3 don't", [judged(snr=np.where(day < k, -5, 0))["why"] for k in (2, 3)], [[], ["level not steady"]])
gone = np.random.default_rng(11).random(N)
check("noise missing for 11 % of decodes", [judged(noise=np.where(gone < x, np.nan, -130))["why"] for x in (0.08, 0.13)], [[], ["level unverified"]])
few = np.where(KIND == 1, np.nan, -130)
check("noise missing for all of twilight, though 90 % of the month could have it", judged(noise=few, kind=np.where((KIND == 1) & (day > 8), 1, np.where(KIND == 1, 2, KIND)))["why"], ["level unverified"])
check("noise missing on 3 whole days", [judged(noise=np.where(day < k, np.nan, -130))["level"]["1.0"] for k in (2, 3)], ["steady", "unverified"])
swing = np.where(KIND == 0, 20., 0.)
check("steady only at b = 1", (lambda r: (r["level"], r["why"]))(judged(snr=-swing, noise=-130 + swing)), ({"0.8": "not steady", "1.0": "steady", "1.2": "not steady"}, ["level unverified"]))
check("noise that moves SNR 10 dB: fails on SNR, passes on level", (lambda r: (r["snr"], r["why"]))(judged(snr=-swing / 2, noise=-130 + swing / 2)), ("not steady", []))
check("signal and noise falling together: caught with a record, not without", (judged(noise=-130 - swing)["why"], judged(noise=np.nan, recorded=False)["why"]), (["level not steady"], []))
check("polar day", judged(kind=np.zeros(N, int))["why"], ["too few day or night slots"])
rare = np.where((KIND == 1) & (day > 0), 2, KIND)
check("a class under 90 slots claims nothing and fails nothing", (lambda r: (r["classes"]["twilight"]["enough"], r["why"]))(judged(BEACON & ~((KIND == 1) & (day == 0) & (minute == 1)), kind=rare)), (False, []))
r = judged(kind=rare)
e = W.slots(r["_due"], r["_heard"], rare, r["classes"])
check("and its slots give no trials, but are counted", (sorted(e["decoded"]), sorted(e["missed"]), len(e["too_few_to_use"]["twilight"]["decoded"]) + sum(map(len, e["decoded"].values()))), (["day", "night"], ["day", "night"], 3 * 744))
s = np.flatnonzero(BEACON)
weak = np.where(KIND == 2, -20., -40.)[s]                # alone, or averaged in, this would be a level that isn't steady
dup = judged(extra=(s, weak, np.full(len(s), 23.), np.full(len(s), np.nan)))
check("duplicates count once, the strongest, with its own noise", (dup["why"], dup["halves"] == good["halves"], W.judge(s, weak, np.full(len(s), 23.), np.full(len(s), -130.), KIND, True)["why"]), ([], True, ["level not steady"]))
check("equally strong with two noise readings: no one reading", judged(extra=(s, np.zeros(len(s)), np.full(len(s), 23.), np.full(len(s), -120.)))["why"], ["level unverified"])
check("a looser rate is only a looser rate", [judged(night, rate=x)["why"] for x in (0.95, 0.9)], [[], []])
slope = judged(snr=np.round(-0.5 * (n := np.random.default_rng(13).normal(0, 2, N)) + np.random.default_rng(14).normal(0, .5, N), 3), noise=-130 + n)["slope"]
check("the slope of SNR on noise", (abs(slope["slope"] + .5) < .03, slope["interval"][0] < -.5 < slope["interval"][1]), (True, True))
# ---- tallies ----
line = lambda tx, why, band=103, src=W.WSPRNET: {"tx_site": tx, "band": band, "source": src, "why": why, "month": "2025-10", "rx_device": 5, "sending": not why, "snr": "steady", "passes_at": {"0.95": True, "0.9": True}}
t = W.tally([line(1, []), line(1, []), line(1, [], 105), line(2, ["a", "b"]), line(3, ["b"])], [line(1, []), line(1, []), line(1, [], 105)])
check("a transmitter counts once a band, and once", (t["result"]["all"], t["judged"]["fail_each_rule"], t["judged"]["fail_only_this_rule"]), ({"transmitters": 1, "transmitter_bands": 2, "pairs": 3}, {"b": 2, "a": 1}, {"b": 1}))
# ---- the look's lines again ----
old = {"tx": "K1AAA", "rx": "K2BBB", "rx2": "", "tx_square": "FN31", "rx_square": "FN31", "band": 103, "minute": 2, "hours": 700}
new = {**old, "tx": "DL/K3CCC"}
check("a line that was wrongly dropped is new; one at 600 hours, or now one station, may go", W.again([old, {**old, "minute": 4, "hours": 600}, {**old, "tx": "VP2E/K2BBB"}], [old, new]), 1)
try:
    W.again([old], [{**old, "hours": 701}])
    check("a line that changed", "accepted", "refused")
except R.Refused:
    check("a line that changed", "refused", "refused")

# ---- the beacons ----
heard = [("B1AAA", "FN31PR", "R1AAA", "FN31RR", month), ("B2BBB", "FN31PR", "R2BBB", "FN31RR", month)]
more = [("B3CCC", "FN31", "B2BBB", "FN31AA", 1)]        # B2BBB gives another locator when it receives
known = W.where([(t, a, d) for t, a, _, _, d in heard + more] + [(r, b, d) for _, _, r, b, d in heard + more])
check("a beacon with a second locator, sending or receiving, isn't placed", W.beacon_report({"B1AAA": "FN31PR", "B2BBB": "FN31PR"}, heard, known, {}), {"listed": 2, "heard": 2, "one_locator": 1, "that_is_the_listed_one": 1, "heard_by_a_receiver_at_5_to_50_km": 1, "among_the_placed_pairs": 0})

if os.environ.get("IONIS_TEST_CH_PORT"):
    import clickhouse_connect
    from ionis_extract import guard
    port = int(os.environ["IONIS_TEST_CH_PORT"])
    c = clickhouse_connect.get_client(host="127.0.0.1", port=port)
    for db in ("station", "wspr"):
        if c.query(f"SELECT count() FROM system.tables WHERE database = '{db}'").result_rows[0][0]:
            sys.exit(f"the scratch server already has {db}: not touched")
    D = Path(tempfile.mkdtemp())
    mode = "Enum8('WSPR-2' = 1, 'FST4W-120' = 2)"
    try:
        for db in ("station", "wspr"):
            c.command(f"CREATE DATABASE {db}")
        c.command("CREATE TABLE station.site (registry_version UInt32, site_id UInt32, callsign String, square FixedString(4), locators Array(String), status Enum8('verified' = 1)) ENGINE = Memory")
        c.command("CREATE TABLE station.device (registry_version UInt32, device_id UInt32, site_id UInt32, rx_sign String, rx_id String) ENGINE = Memory")
        c.command("CREATE TABLE wspr.bronze (timestamp DateTime('UTC'), reporter FixedString(16), reporter_grid FixedString(8), callsign FixedString(16), grid FixedString(8)) ENGINE = Memory")
        c.command("CREATE TABLE wspr.wsprdaemon_noise (time DateTime('UTC'), site LowCardinality(String), receiver LowCardinality(String), rx_loc LowCardinality(String)) ENGINE = Memory")
        c.command(f"CREATE TABLE wspr.silver (timestamp DateTime('UTC'), mode {mode}, tx_call LowCardinality(String), rx_call LowCardinality(String), tx_grid FixedString(4), rx_grid FixedString(4), band Int32, snr Int8, power_dbm Int8, placeholder_receiver Bool, frequency_hz Nullable(UInt64)) ENGINE = Memory")
        c.command(f"CREATE TABLE wspr.wsprdaemon_silver (time DateTime('UTC'), mode {mode}, tx_call LowCardinality(String), rx_sign LowCardinality(String), rx_id LowCardinality(String), tx_grid FixedString(4), rx_grid FixedString(4), band Int32, snr Int8, power_dbm Int8, rms_noise Nullable(Float32), segment Enum8('main' = 1, 'eu' = 2)) ENGINE = Memory")
        calls = {1: ("T1AAA", "FN31"), 2: ("DL/T2BBB", "FN31"), 3: ("R1AAA", "FN31"), 4: ("R2BBB", "FN31"), 5: ("R3CCC", "FN31"), 6: ("S1EAL", "FN31"), 7: ("T4GRP", "FN31"), 8: ("R4GRP", "FN31"), 9: ("W1AAA", "FN31"), 10: ("T5NOL", "FN31"), 11: ("T6PTH", "JO01"), 12: ("R6PTH", "JO01"), 13: ("T7TWO", "FN31")}
        # T4GRP and R4GRP share a locator in the registry: one station group
        site = [[2, i, a, b, ["FN31AA"] if "GRP" in a else [], "verified"] for i, (a, b) in calls.items()]
        c.insert("station.site", site, column_names=["registry_version", "site_id", "callsign", "square", "locators", "status"])
        c.insert("station.device", [[2, 90, 9, "w1aaa", "KIWI_0"], [1, 91, 9, "w1aaa", "KIWI_0"], [2, 92, 9, "w1aaa", "KIWI_1"]], column_names=["registry_version", "device_id", "site_id", "rx_sign", "rx_id"])
        groups = grouping.build_groups([dict(zip(("site_id", "callsign", "square", "locators", "status"), r[1:])) for r in site])["group"]

        def silver(tx, rx, hours=744, minute=2, b="FN31", mode="WSPR-2", start=0, band=103, snr=-5, copies=1, hz=3570100, a="FN31"):
            c.command(f"INSERT INTO wspr.silver SELECT toDateTime({W.T0} + 3600 * ({start} + h.number) + 60 * {minute}, 'UTC'), '{mode}', '{tx}', '{rx}', '{a}', '{b}', {band}, {snr}, 23, false, {hz} FROM numbers({hours}) h CROSS JOIN numbers({copies}) x")

        def spot(tx, a, rx, b, first=1, last=28):
            c.insert("wspr.bronze", [[dt.datetime(2025, 10, d, 3, 2, tzinfo=dt.timezone.utc), *(x.encode().ljust(n, b"\0") for x, n in ((rx, 16), (b, 8), (tx, 16), (a, 8)))] for d in range(first, last + 1)], column_names=["timestamp", "reporter", "reporter_grid", "callsign", "grid"])

        silver("T1AAA", "R1AAA", copies=2)                    # passes
        silver("T1AAA", "R1AAA", 700, minute=22)              # its second minute, silent in the last 44 hours: fails that pair's rate, see below
        silver("DL/T2BBB", "R1AAA")                           # the look had cut this name to DL and dropped it
        silver("DL/T2BBB", "DL/T2BBB-1")                      # really its own receiver
        silver("T1AAA", "R2BBB")                              # witness's locator too near
        silver("T1AAA", "R3CCC", 730)                         # passes: 14 hours missed of 744 would be 98.1 %, in one half more, so it fails there
        silver("T4GRP", "R4GRP")                              # one station group
        silver("T5NOL", "R1AAA")                              # no 6-character locator
        silver("T7TWO", "R1AAA")                              # one locator sending, another receiving
        silver("T6PTH", "R6PTH", a="JO01", b="JO01")          # a sealed path
        silver("T1AAA", "R3CCC", 14, start=730, hz=3592600)   # the hours R3CCC missed, heard on the EU segment: they don't count
        silver("S1EAL", "R1AAA")
        silver("T1AAA", "S1EAL")
        silver("T1AAA", "R1AAA", 50, start=-50)               # outside the month
        silver("T1AAA", "R1AAA", mode="FST4W-120", minute=8)
        c.command(f"INSERT INTO wspr.wsprdaemon_silver SELECT toDateTime({W.T0} + 3600 * number + 120, 'UTC'), 'WSPR-2', 'T1AAA', 'w1aaa', 'KIWI_0', 'FN31', 'FN31', 111, -5, 23, if(number < 40, NULL, -130), 'main' FROM numbers(744)")
        c.command(f"INSERT INTO wspr.wsprdaemon_silver SELECT toDateTime({W.T0} + 3600 * number + 120, 'UTC'), 'WSPR-2', 'T2BBB', 'w1aaa', 'KIWI_0', 'FN31', 'FN31', 103, -5, 23, -130, 'eu' FROM numbers(744)")
        spot("T2BBB", "FN31PR", "R1AAA", "FN31RR")
        spot("T7TWO", "FN31PR", "R1AAA", "FN31RR")
        spot("ZZ9ZZZ", "FN31", "T7TWO", "FN31AA", 1, 2)
        spot("T6PTH", "JO01AA", "R1AAA", "JO01AA")
        spot("T1AAA", "FN31pr", "R1AAA", "FN31RR")
        spot("T1AAA", "FN31PR", "R2BBB", "FN31QR")
        spot("T1AAA", "FN31PR", "R3CCC", "FN31PV")
        spot("T1AAA", "FN31PR", "R1AAA", "FN31PR", 29, 31)    # the days whose subsquare is the transmitter's
        spot("DL/T2BBB", "FN31PR", "R1AAA", "FN31RR")
        spot("T4GRP", "FN31PR", "R4GRP", "FN31RR")
        spot("T5NOL", "FN31", "R1AAA", "FN31RR")
        spot("S1EAL", "FN31KK", "R1AAA", "FN31KK")            # a sealed line that would give R1AAA a second locator
        spot("ZZ9ZZZ", "FN31AA", "R1AAA", "junk")
        c.command(f"INSERT INTO wspr.wsprdaemon_noise SELECT toDateTime({W.T0} + 86400 * number, 'UTC'), 'w1aaa', 'KIWI_0', 'FN31rr' FROM numbers(31)")
        c.command(f"INSERT INTO wspr.wsprdaemon_noise SELECT toDateTime({W.T0} + 86400 * number, 'UTC'), 'w1aaa', 'KIWI_1', 'FN31AA' FROM numbers(31)")
        (D / "b.csv").write_text("ID,Call,Locator\n1,T1AAA,FN31pr\n2,NEVER,JO01aa\n")
        spec = D / "sealed.json"

        def seal():
            splits.write_spec(str(spec), {"name": "sealed", "stations": [groups[6]], "paths": [splits.path_block("JO01", "JO01")], "time": None, "time_blocks": [], "purge": [],
                                          "meta": {"seed": 28, "code_commit": "test", "inputs": {"x": "y"}, "created": "2026-01-01T00:00:00+00:00", "constants": splits.constants_checksum()}})

        look = lambda tx, rx, hours=744, minute=2, rx2="", band=103: {"tx": tx, "rx": rx, "rx2": rx2, "tx_square": "FN31", "rx_square": "FN31", "band": band, "minute": minute, "hours": hours}
        lines = {W.WSPRNET: [look("T1AAA", "R1AAA"), look("T1AAA", "R1AAA", 700, 22), look("T1AAA", "R2BBB"), look("T1AAA", "R3CCC"), look("T7TWO", "R1AAA"), look("T4GRP", "R4GRP"), look("T5NOL", "R1AAA"), look("T1AAA", "R1AAA", 600, 40)],
                 W.DAEMON: [look("T1AAA", "w1aaa", rx2="KIWI_0", band=111), look("T2BBB", "w1aaa", rx2="KIWI_0"), look("S1EAL", "w1aaa", rx2="KIWI_0")]}
        (D / "pairs.json").write_text(json.dumps(lines))
        W.LOOK_SHA256 = hashlib.sha256((D / "pairs.json").read_bytes()).hexdigest()
        from ionis_extract import exclusion

        def counts(decides_by):
            (D / "look.json").write_text(json.dumps({"sealed": {"decides_by_sha256": decides_by}}))
            W.COUNTS_SHA256 = hashlib.sha256((D / "look.json").read_bytes()).hexdigest()

        T.window, T.shut = lambda *a: None, lambda m: False

        def go(name):
            seal()
            q = guard.Guard(clickhouse_connect.get_client(host="127.0.0.1", port=port), "m2w-test", dt.datetime.now(dt.timezone.utc) + dt.timedelta(minutes=10), T.LIMITS, D / "STOP", memory_floor=0)
            try:
                W.run(q, D / "pairs.json", D / "b.csv", spec, D / name)
            finally:
                q.close()

        seal()
        counts("another")
        try:
            go("other")
            check("another sealed list than the look's", "accepted", "refused")
        except R.Refused:
            check("another sealed list than the look's is refused, before any pair is read", [*(D / "other").iterdir(), *D.glob("sealed*")], [])
        seal()
        counts(exclusion.Sealed(str(spec), groups, {i: a for i, (a, _) in calls.items()}, 28).fingerprint())
        go("out")
        rep, found, private = (json.loads((D / "out" / f).read_text()) for f in ("stage1.json", "witness.json", "private.json"))
        check("the look again: one line more, one still its own receiver", (rep["look_again"]["lines"]["own_receiver"], rep["look_again"]["new_lines"], rep["look_again"]["lines"]["sealed_station"]), (1, 1, 2))
        check("who can be placed", (rep["pairs"]["placed"], rep["pairs"]["not_placed"]), (5, {"subsquares under 3 km apart": 1, "one station group": 1, "transmitter: no 6-character locator": 1, "transmitter: two or more locators": 1}))
        check("lines of read 1", rep["locators"]["wspr.bronze"], {"returned": 12, "sealed_station": 1, "unreadable": 1, "sealed_path": 1, "kept": 9})
        check("who passes, by code", sorted((x["source"], x["tx_site"], x.get("rx_site") or x["rx_device"], x["band"]) for x in found), [("wspr.silver", 2, 3, 103), ("wspr.wsprdaemon_silver", 1, 90, 111)])
        check("who doesn't, and why", sorted((x["pair"][1], x["why"]) for x in private["judged"] if x["why"]), [("R1AAA", ["under the rate in a half", "under the rate in a class", "level not steady"][:2]), ("R3CCC", ["under the rate in a half", "under the rate in a class"])])
        check("the slots add up", [sum(len(v) for g in (x["decoded"], x["missed"], *x["too_few_to_use"].values()) for v in g.values()) for x in found], [744, 744])
        check("one slot an hour is too few in twilight", [sorted(x["too_few_to_use"]) for x in found], [["twilight"]] * 2)
        check("a pair heard only on the EU segment isn't judged", rep["judged"]["no_decode_on_the_main_segment"], 1)
        check("the reused WsprDaemon lines are checked against the sealed list", rep["wsprdaemon_lines_reused"]["sealed_station"], 1)
        check("every query is in the ledger, with its cost and no name", ([x["read"] for x in rep["reads"]], all(x["query_id"] and x["peak_mib"] is not None for x in rep["reads"])), (["the registry", "the look's lines again", "the locators", "WsprDaemon's locators", "the devices", *(f"the decodes{c}, {t}" for t in (W.WSPRNET, W.DAEMON) for c in ("' count", ""))], True))
        check("the beacons", rep["beacons"], {"listed": 2, "heard": 1, "one_locator": 1, "that_is_the_listed_one": 1, "heard_by_a_receiver_at_5_to_50_km": 1, "among_the_placed_pairs": 1})
        text = (D / "out" / "stage1.json").read_text() + (D / "out" / "witness.json").read_text()
        check("no name in what may be published", [n for n in [*(n for n, _ in calls.values()), "w1aaa", "KIWI"] if n in text], [])
        check("no sealed name in the private files", "S1EAL" in (D / "out" / "private.json").read_text(), False)
        check("the decodes are kept for the recount", sorted(v.shape[0] for v in np.load(D / "out" / "decodes.npz").values()), [730, 744, 744, 744 * 2 + 700])
        check("the sealed copy is gone, the folder private", (list(D.glob("sealed*")), oct((D / "out").stat().st_mode & 0o777)), ([], "0o700"))
        c.command("DROP TABLE wspr.wsprdaemon_silver")
        try:
            go("failed")
            check("a source that can't be read", "accepted", "failed")
        except Exception:
            check("a source that can't be read leaves no file and no sealed copy", [*(D / "failed").iterdir(), *D.glob("sealed*")], [])
    finally:
        for db in ("station", "wspr"):
            c.command(f"DROP DATABASE IF EXISTS {db}")

print("all pass" if not failures else f"{len(failures)} FAILED: {failures}")
sys.exit(bool(failures))
