"""Known answers for ionis_m2.transmitters: who could have a witness, and who is left out.

Run from pipeline/:  uv run python tests/test_m2_transmitters.py      (IONIS_TEST_CH_PORT: also the reads, against a scratch server)
"""

import datetime as dt
import itertools
import json
import math
import os
import random
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ionis_eval import grouping, splits  # noqa: E402
from ionis_m2 import receivers as R  # noqa: E402
from ionis_m2 import transmitters as T  # noqa: E402

failures = []


def check(name, got, want):
    ok = got == want
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {str(got)[:150]}" + ("" if ok else f" (want {str(want)[:150]})"))
    if not ok:
        failures.append(name)


# ---- the screen can't lose a pair that would pass ----
odd, even = 16 * 24, 15 * 24
check("a passing pair's best minute has 698 hours or more", (min(math.ceil(.98 * a) + math.ceil(.9 * b) for a, b in ((odd, even), (even, odd))) >= 698, T.AT_LEAST), (True, 670))

# ---- squares ----


def km(a, b):
    (x, y), (u, v) = a, b
    p, q = math.radians(y), math.radians(v)
    return 2 * 6371 * math.asin(math.sqrt(math.sin((q - p) / 2) ** 2 + math.cos(p) * math.cos(q) * math.sin(math.radians(u - x) / 2) ** 2))


def points(s, n=5):
    x, y = (ord(s[0]) - 65) * 20 - 180 + int(s[2]) * 2, (ord(s[1]) - 65) * 10 - 90 + int(s[3])
    return [(x + 2 * i / (n - 1), y + j / (n - 1)) for i in range(n) for j in range(n)]


check("one square, and squares that touch, are 0 km apart, across the date line too", [round(T.nearest_km(a, b), 6) for a, b in (("FN31", "FN31"), ("FN31", "FN42"), ("AO00", "RO90"))], [0, 0, 0])
random.seed(1)
sq = lambda: random.choice("ABCDEFGHIJKLMNOPQR") + random.choice("ABCDEFGHIJKLMNOPQR") + str(random.randrange(10)) + str(random.randrange(10))
near = lambda s: (lambda x, y: chr(65 + x % 180 // 10) + chr(65 + y // 10) + str(x % 10) + str(y % 10))((ord(s[0]) - 65) * 10 + int(s[2]) + random.randrange(-3, 4), min(179, max(0, (ord(s[1]) - 65) * 10 + int(s[3]) + random.randrange(-3, 4))))
some = [(a, sq()) for a in (sq() for _ in range(150))] + [(a, near(a)) for a in (sq() for _ in range(300))]
worst = max(T.nearest_km(a, b) - min(km(p, q) for p, q in itertools.product(points(a), points(b))) for a, b in some)
check("never more than the true nearest distance", worst < 1e-6, True)
check("the next square but one is far, except near a pole", (T.nearest_km("FN31", "FN51") > 50, T.nearest_km("FN31", "FN33") > 50, T.nearest_km("FR39", "FR59") > 50), (True, True, False))

# ---- the names ----
check("one station under several names", {T.base(x) for x in ("k1abc", "K1ABC/P", "K1ABC-2", "K1ABC_KIWI")}, {"K1ABC"})

# ---- the feed ----
h0 = int(dt.datetime(2025, 10, 1, tzinfo=dt.timezone.utc).timestamp())
f = T.feed([(h0 + 3600 * i, 100 if i != 5 else 49) for i in range(744) if i != 7])
check("an hour with nothing and an hour under half", (f["none"], f["under_half"], f["rows"]), (["2025-10-01T07"], ["2025-10-01T05"], 742 * 100 + 49))
try:
    T.feed([(h0 - 3600, 1)])
    check("an hour outside the month", "accepted", "refused")
except R.Refused:
    check("an hour outside the month", "refused", "refused")

if os.environ.get("IONIS_TEST_CH_PORT"):
    import clickhouse_connect
    from ionis_extract import guard
    port = int(os.environ["IONIS_TEST_CH_PORT"])
    c = clickhouse_connect.get_client(host="127.0.0.1", port=port)
    for db in ("station", "wspr"):
        if c.query(f"SELECT count() FROM system.tables WHERE database = '{db}'").result_rows[0][0]:
            sys.exit(f"the scratch server already has {db}: not touched")
    D = Path(tempfile.mkdtemp())
    try:
        for db in ("station", "wspr"):
            c.command(f"CREATE DATABASE {db}")
        c.command("CREATE TABLE station.site (registry_version UInt32, site_id UInt32, callsign String, square FixedString(4), locators Array(String), status Enum8('verified' = 1)) ENGINE = Memory")
        c.command("CREATE TABLE wspr.silver (timestamp DateTime('UTC'), mode Enum8('WSPR-2' = 1, 'FST4W-120' = 2), tx_call String, rx_call String, tx_grid FixedString(4), rx_grid FixedString(4), rx_grid_from_tx Bool, band Int32,"
                  " placeholder_receiver Bool, receiver_multi_field Bool) ENGINE = Memory")
        c.command("CREATE TABLE wspr.wsprdaemon_silver (time DateTime('UTC'), mode Enum8('WSPR-2' = 1, 'FST4W-120' = 2), tx_call String, rx_sign String, rx_id String, tx_grid FixedString(4), rx_grid FixedString(4), band Int32) ENGINE = Memory")
        calls = {1: ("T1AAA", "FN31"), 2: ("T2BBB", "FN31"), 3: ("R1AAA", "FN31"), 4: ("R2BBB", "FN42"), 5: ("R3CCC", "FN51"), 6: ("S1EAL", "FN31"), 7: ("R4PTH", "JO01"), 8: ("T4PTH", "JO01")}
        site = [[2, i, a, b, [], "verified"] for i, (a, b) in calls.items()]
        c.insert("station.site", site, column_names=["registry_version", "site_id", "callsign", "square", "locators", "status"])
        groups = grouping.build_groups([dict(zip(("site_id", "callsign", "square", "locators", "status"), r[1:])) for r in site])["group"]

        def silver(tx, rx, a, b, hours, minute=2, band=103, mode="WSPR-2", copies=1, start=0, placeholder="false", multi="false", from_tx="false"):
            c.command(f"INSERT INTO wspr.silver SELECT toDateTime({h0} + 3600 * ({start} + h.number) + 60 * {minute}, 'UTC'), '{mode}', '{tx}', '{rx}', '{a}', '{b}', {from_tx}, {band}, {placeholder}, {multi}"
                      f" FROM numbers({hours}) h CROSS JOIN numbers({copies}) x")

        def daemon(tx, rx, rx2, a, b, hours, minute=2, band=103, start=0):
            c.command(f"INSERT INTO wspr.wsprdaemon_silver SELECT toDateTime({h0} + 3600 * ({start} + number) + 60 * {minute}, 'UTC'), 'WSPR-2', '{tx}', '{rx}', '{rx2}', '{a}', '{b}', {band} FROM numbers({hours})")

        silver("T1AAA", "R1AAA", "FN31", "FN31", 744)                       # kept: the whole month
        silver("T1AAA", "R1AAA", "FN31", "FN31", 670, minute=22, start=74)  # kept: exactly enough, up to the month's last hour
        silver("T1AAA", "R1AAA", "FN31", "FN31", 669, minute=42)            # one short
        silver("T1AAA", "R1AAA", "FN31", "FN31", 400, minute=6, copies=3)   # many rows, few hours
        silver("T1AAA", "R2BBB", "FN31", "FN42", 700)                       # kept: the squares touch
        silver("T1AAA", "R3CCC", "FN31", "FN51", 744)                       # too far
        silver("T1AAA", "T1AAA/K", "FN31", "FN31", 744)                     # its own receiver
        silver("T1AAA", "S1EAL", "FN31", "FN31", 744)                       # sealed receiver
        silver("S1EAL", "R1AAA", "FN31", "FN31", 744)                       # sealed transmitter
        silver("T4PTH", "R4PTH", "JO01", "JO01", 744)                       # sealed path
        silver("T1AAA", "BAD NAME", "FN31", "FN31", 744)                    # a name we can't read
        silver("T1AAA", "PLACE", "FN31", "FN31", 744, placeholder="true")
        silver("T1AAA", "MULTI", "FN31", "FN31", 744, multi="true")
        silver("T2BBB", "R1AAA", "FN31", "FN31", 744, mode="FST4W-120")     # another mode
        silver("T2BBB", "R1AAA", "FN31", "FN31", 744, minute=3)             # no WSPR-2 minute
        silver("T2BBB", "R1AAA", "FN31", "FN31", 372, minute=8)             # half the month each: heard by someone all month, by neither all month
        silver("T2BBB", "R2BBB", "FN31", "FN42", 372, minute=8, start=372)
        silver("T2BBB", "R1AAA", "FN31", "FN31", 669, minute=10)            # one short in October; the hours outside it don't count
        silver("T2BBB", "R1AAA", "FN31", "FN31", 50, minute=10, start=744)
        silver("T2BBB", "R1AAA", "FN31", "FN31", 50, minute=10, start=-50)
        for i in range(9):
            silver("T2BBB", "R1AAA", f"FN3{i}", "FN31", 80, minute=12, start=80 * i)      # nine squares
        silver("T2BBB", "R1AAA", "FN31", "FN31", 72, minute=14, from_tx="true")           # the receiver's square is the transmitter's own on some rows
        silver("T2BBB", "R1AAA", "FN31", "FN51", 672, minute=14, start=72)                # so only the real one is read: too far
        daemon("T1AAA", "r1aaa", "KIWI_0", "FN31", "FN31", 372)             # two receivers of one site aren't one witness
        daemon("T1AAA", "r1aaa", "KIWI_1", "FN31", "FN31", 372, start=372)
        daemon("T2BBB", "R1AAA", "KIWI_0", "FN31", "FN31", 744, band=105)   # kept
        spec = D / "sealed.json"
        splits.write_spec(str(spec), {"name": "sealed", "stations": [groups[6]], "paths": [splits.path_block("JO01", "JO01")], "time": None, "time_blocks": [], "purge": [],
                                      "meta": {"seed": 28, "code_commit": "test", "inputs": {"x": "y"}, "created": "2026-01-01T00:00:00+00:00", "constants": splits.constants_checksum()}})
        R.clear = lambda now=None: None                                     # the hour's window is tested with receivers.py
        q = guard.Guard(clickhouse_connect.get_client(host="127.0.0.1", port=port), "m2tx-test", dt.datetime.now(dt.timezone.utc) + dt.timedelta(minutes=10), T.LIMITS, D / "STOP", memory_floor=0)
        T.look(q, spec, D / "out")
        q.close()
        got = json.loads((D / "out" / "pairs.json").read_text())
        flat = {t: sorted((x["tx"], x["rx"], x["rx2"], x["band"], x["minute"], x["hours"]) for x in v) for t, v in got.items()}
        check("WSPRnet: who could be a witness", flat["wspr.silver"], [("T1AAA", "R1AAA", "", 103, 2, 744), ("T1AAA", "R1AAA", "", 103, 22, 670), ("T1AAA", "R2BBB", "", 103, 2, 700)])
        check("WsprDaemon: one receiver at a time", flat["wspr.wsprdaemon_silver"], [("T2BBB", "R1AAA", "KIWI_0", 105, 2, 744)])
        rep = json.loads((D / "out" / "look.json").read_text())
        check("what went, and why", rep["sources"]["wspr.silver"]["lines"], {"returned": 11, "sealed_station": 2, "unreadable_name": 1, "no_square": 1, "sealed_path": 1, "own_receiver": 1, "over_50_km": 2, "kept": 3})
        check("the bound", (rep["both_sources"]["transmitters"], rep["sources"]["wspr.silver"]["by_band"]["103"]), (2, {"transmitters": 1, "pairs": 2, "pair_minutes": 3, "transmitters_at_698_hours": 1}))
        text = (D / "out" / "look.json").read_text()
        check("no name in the counts", [n for n, _ in calls.values() if n in text], [])
        check("the sealed copy is gone", list(D.glob("sealed*")), [])
        check("the private folder", oct((D / "out").stat().st_mode & 0o777), "0o700")
        # the answer doesn't depend on a sealed row: the same without them
        c.command("ALTER TABLE wspr.silver DELETE WHERE tx_call = 'S1EAL' OR rx_call = 'S1EAL' OR tx_call = 'T4PTH' SETTINGS mutations_sync = 1")
        nothing = type("Nothing", (), {"call": lambda self, x: False, "blocks": set()})()
        after, gone = T.screen(c.query(T.pairs_sql("wspr.silver")).result_rows, nothing)
        order = lambda v: sorted(v, key=str)
        check("without the sealed rows, the other lines are the same", (order(after) == order(got["wspr.silver"]), gone["returned"]), (True, 8))
    finally:
        for db in ("station", "wspr"):
            c.command(f"DROP DATABASE IF EXISTS {db}")

print("all pass" if not failures else f"{len(failures)} FAILED: {failures}")
sys.exit(bool(failures))
