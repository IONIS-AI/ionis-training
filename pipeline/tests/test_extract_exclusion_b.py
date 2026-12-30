"""The deletion test for ionis_extract.exclusion_b, on synthetic days: no production database.

Run from pipeline/:  uv run python tests/test_extract_exclusion_b.py
With IONIS_CORE (an ionis-core checkout) and IONIS_TEST_CH_PORT (the HTTP port of a throwaway ClickHouse on
localhost, never production's: database `wspr` is dropped and created), the deletion test runs: Tier B with the
sealed rows removed must equal, column for column, Tier B from a silver whose raw rows never held them, both built
by silver's own scripts. With only the first, the offline checks run.
"""

import datetime as dt
import os
import random
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import duckdb  # noqa: E402
from ionis_eval import splits  # noqa: E402
from ionis_extract import exclusion_b as X  # noqa: E402
from ionis_extract import manifest, tier_b  # noqa: E402
from ionis_extract.exclusion import _statements, block_code  # noqa: E402

failures = []


def check(name, got, want):
    ok = got == want
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {got!r} (want {want!r})")
    if not ok:
        failures.append(name)


def refused(name, fn, needle, error=ValueError):
    try:
        fn()
    except error as e:
        ok = needle in str(e)
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {e}")
    else:
        ok = False
        print(f"FAIL  {name}: not refused")
    if not ok:
        failures.append(name)


class Sealed:
    checksum, seed = "test", 28
    names = {"K0AAX", "K3ADX", "K7HAX"}
    groups = names
    blocks = {block_code(*splits.path_block("FN42", "QF56"))}

    def call(self, n):
        return n.upper() in self.names


class Effect:
    def check(self, client, sealed, split):
        pass

    def manifest(self):
        return {"test": True}


con = duckdb.connect()
S, tmp = Sealed(), Path(tempfile.mkdtemp())
split = (dt.date(2025, 5, 1), dt.date(2025, 11, 15))
refused("a split reaching the sealed period", lambda: X.extract(
    None, tmp / "x", [dt.date(2026, 5, 31)], (dt.date(2026, 1, 1), dt.date(2026, 6, 1)), "core", "s", split[1], S, {}, None), "sealed period")
refused("a day outside the split", lambda: X.extract(
    None, tmp / "x", [dt.date(2025, 4, 30)], split, "core", "s", split[1], S, {}, None), "inside the split")
f = str(tmp / "t.parquet")
duckdb.sql("SELECT * FROM (VALUES (1, 2, 'FN31', 'IO91'), (9, 2, 'FN31', 'IO91'), (1, 9, 'FN31', 'IO91'), (1, 2, 'QF56', 'FN42'), "
           "(1, NULL, 'FN31', 'IO91'), (1, 77, 'FN31', 'IO91')) t(tx_code, rx_code, tx_grid, rx_grid)").write_parquet(f)
check("the written file is checked by code and path, not by callsign",
      X.check_spots(f, S, {1: "K1ABC", 2: "G4AAA", 9: "K0AAX"}), (1, 1, 1, 2))

core, port = os.environ.get("IONIS_CORE"), os.environ.get("IONIS_TEST_CH_PORT")
if core and port:
    import clickhouse_connect
    c = clickhouse_connect.get_client(host="127.0.0.1", port=int(port))
    if "data_mgmt" in {r[0] for r in c.query("SHOW DATABASES").result_rows} or port == "8123":
        sys.exit("refusing: this looks like production")
    text = lambda rel: (Path(core) / rel).read_text()  # noqa: E731

    def run(rel, **p):
        for s in _statements(text(rel)):
            c.command(s, parameters=p or None)

    for rel in ("src/56-geometry_functions.sql", "src/57-decoder_generation.sql"):
        run(rel)

    rng = random.Random(11)
    D0, DAYS = dt.date(2025, 5, 30), 2
    days = [D0 + dt.timedelta(days=i) for i in range(DAYS)]
    calls = [f"K{i % 10}{chr(65 + i % 26)}{chr(65 + i // 26)}X" for i in range(45)]   # K0AAX, K3ADX and K7HAX among them
    sq = ["FN42", "IO91", "JO62", "QF56", "DM04", "FN31"]
    home = {n: rng.choice(sq) for n in calls}
    MHZ = {103: (3570000, 3590000), 105: (7040000, 7040200), 107: (14097000, 14097200)}
    bronze, wd, sid = [], [], 0

    def spot(t, tx, rx, band, freq, tl=None, code=1, precision="Hz"):
        global sid
        sid += 1
        bronze.append([sid, t, rx, rl_of(rx), rng.randrange(-28, 5), freq if precision == "Hz" else freq // 1000000 * 1000000,
                       precision, tx, (tl or home.get(tx, "FN31")) + "AA", 23, 0, band, "2.6.1", code, "wspr.live daily"])

    def rl_of(rx):
        return home.get(rx, "DM04") + "BB"

    for d in days:
        for _ in range(260):
            t = dt.datetime.combine(d, dt.time(), dt.timezone.utc) + dt.timedelta(minutes=2 * rng.randrange(40))
            tx, band = rng.choice(calls), rng.choice(list(MHZ))
            base = rng.randrange(*MHZ[band])
            for rx in rng.sample([x for x in calls if x != tx] + ["SWL", "N0CALL"], rng.choice([1, 1, 2, 2, 3, 5])):
                code = 0 if rng.random() < .04 else 1
                spot(t, tx, rx, band, base + rng.randrange(3), code=code, precision="MHz" if rng.random() < .05 else "Hz")
                if rng.random() < .1:
                    spot(t, tx, rx, band, base + 60, code=code)                      # a duplicate: a reporting group
                if rx in home and rng.random() < .4:                                 # WsprDaemon's copy, or its own spot
                    wd.append([t, tx, rx, rng.choice(["", "KIWI_1"]), band, home[tx], home[rx], base + rng.randrange(3)])
            if rng.random() < .5:
                rx = rng.choice([x for x in calls if x != tx])
                wd.append([t, tx, rx, "KIWI_2", band, home[tx], home[rx], base])
    wd = list({(r[0], r[2], r[3], r[1], r[4]): r for r in wd}.values())
    # one transmitter whose square differs between duplicates, one of them on a sealed path (FN42 to QF56)
    rx56 = next(n for n in calls if home[n] == "QF56" and n not in S.names)
    odd = dt.datetime.combine(D0, dt.time(3), dt.timezone.utc)
    for g in ("DM04", "FN42"):
        spot(odd, "W9ODD", rx56, 107, 14097100, tl=g)

    # one spot WSPRnet puts on that sealed path and WsprDaemon, linked to it, puts elsewhere: WsprDaemon's stays, and
    # still counts as a second receiver of the transmission for the other receiver's spot
    late = dt.datetime.combine(D0, dt.time(4), dt.timezone.utc)
    other = next(n for n in calls if home[n] == "JO62" and n not in S.names)
    spot(late, "W9TWO", rx56, 107, 14097100, tl="FN42")
    spot(late, "W9TWO", other, 107, 14097100, tl="DM04")
    wd.append([late, "W9TWO", rx56, "", 107, "DM04", "QF56", 14097100])
    twin = sid

    def silver(db, allowed):
        """wspr.silver with its links and singletons as production builds them, from the raw rows `allowed` keeps."""
        w = db + "_w"                           # silver before is_singleton
        for x in (db, w):
            c.command(f"DROP DATABASE IF EXISTS {x}")
            c.command(f"CREATE DATABASE {x}")
        c.command(f"CREATE TABLE {w}.bronze (id UInt64, timestamp DateTime('UTC'), reporter FixedString(16), reporter_grid FixedString(8), "
                  "snr Int8, frequency UInt64, frequency_precision LowCardinality(String), callsign FixedString(16), grid FixedString(8), "
                  "power Int8, drift Int8, band Int32, version String, code Int8, source LowCardinality(String)) ENGINE = MergeTree ORDER BY id")
        c.insert(f"{w}.bronze", [r for r in bronze if allowed(r[7], r[2], r[8], r[3])])
        for x in (db, w):
            for ddl in ("wspr.silver", "wspr.wsprdaemon_silver", "wspr.wsprdaemon_link", "wspr.balloon_list", "wspr.path_geometry"):
                run(f"scripts/silver/{ddl}/ddl.sql", db=x)
        c.command(f"INSERT INTO {w}.balloon_list VALUES (1, '2025-12-31', 'Q0NONE', 'velocity_day', '2025-01-01', 9, 1)")
        span = {"day_from": D0, "day_to": days[-1]}
        # one client session keeps the script's SET
        for s in _statements(text("scripts/silver/wspr.silver/build.sql")):
            if not s.split("\n")[-1].startswith("SET "):
                c.command(s, parameters={"db": w, "src": w, "list_db": w, "list_version": 1, "build_time": "2026-01-01 00:00:00", **span},
                          settings={"allow_suspicious_low_cardinality_types": 1})
        c.insert(f"{db}.wsprdaemon_silver", [
            [i, r[0], r[0], 1, "WSPR-2", r[1], {103: 80, 105: 40, 107: 20}[r[4]], r[1], r[2], r[3], r[5], r[6], r[4], r[7],
             "eu" if r[4] == 103 and r[7] >= 3582000 else "main", -20, 23] for i, r in enumerate(wd) if allowed(r[1], r[2], r[5], r[6])],
            column_names=["spot_id", "time", "cycle", "code", "mode", "tx_sign", "wd_band", "tx_call", "rx_sign", "rx_id", "tx_grid",
                          "rx_grid", "band", "frequency_hz", "segment", "snr", "power_dbm"])
        run("scripts/silver/wspr.wsprdaemon_link/build.sql", db=db, silver_db=w, wd_db=db, **span)
        # the station codes, as codes.sql gives them: none where the receiver is no one station
        code = {n: i for i, n in enumerate(calls + ["W9ODD", "W9TWO"], start=1)}
        c.command(f"CREATE TABLE {w}.codes (call String, code UInt32) ENGINE = MergeTree ORDER BY call")
        c.insert(f"{w}.codes", list(map(list, code.items())))
        c.command(f"CREATE TABLE {w}.coded AS {w}.silver")
        c.command(f"INSERT INTO {w}.coded SELECT s.* REPLACE (nullIf(t.code, 0) AS tx_code, "
                  f"if(s.placeholder_receiver OR s.receiver_multi_field, NULL, nullIf(r.code, 0)) AS rx_code) FROM {w}.silver s "
                  f"ALL LEFT JOIN {w}.codes t ON t.call = toString(s.tx_call) ALL LEFT JOIN {w}.codes r ON r.call = toString(s.rx_call) "
                  "SETTINGS join_use_nulls = 0")
        c.command(f"EXCHANGE TABLES {w}.coded AND {w}.silver")
        run("scripts/silver/wspr.silver/singleton.sql", db=db, silver_db=w, wd_db=db, link_db=db, **span)
        run("scripts/silver/wspr.path_geometry/build.sql", db=db, silver_db=db, wd_db=db)
        return code

    def allowed(tx, rx, tg, rg):
        return not (S.call(tx) or S.call(rx) or block_code(*splits.path_block(tg[:4], rg[:4])) in S.blocks)

    codes = silver("wspr", lambda *_: True)
    site_group = {i: n for n, i in codes.items()}
    silver("t_truth", lambda tx, rx, tg, rg: tx != "W9ODD" and allowed(tx, rx, tg, rg))
    c.command("CREATE DATABASE IF NOT EXISTS station")
    c.command("CREATE TABLE IF NOT EXISTS station.site (registry_version UInt32) ENGINE = Memory")

    got = X.extract(c, tmp / "got", days, split, core, "test", dt.date(2025, 6, 30), S, site_group, Effect())
    m = manifest.verify(tmp / "got", got)
    for x in ("e2_work_b", "e2_work_b_s"):
        c.command(f"DROP DATABASE {x}")
    truth_db = {"silver_db": "t_truth", "wd_db": "t_truth", "link_db": "t_truth"}
    for d in days:
        tier_b.extract_day(c, tmp / "want", d, truth_db, coded=True)
    q = "SELECT * FROM read_parquet('{}/tier_b/**/*.parquet')"
    a, b = (q.format(tmp / x) for x in ("got", "want"))
    n = con.execute(f"SELECT count(*) FROM ({a})").fetchone()[0]
    check("the deletion test: the same rows, every column", con.execute(
        f"SELECT (SELECT count(*) FROM (({a}) EXCEPT ALL ({b}))), (SELECT count(*) FROM (({b}) EXCEPT ALL ({a})))").fetchone(), (0, 0))
    check("  and there are rows to compare", n > 300, True)
    t = m["totals"]
    check("a receiver whose WSPRnet spot was removed still counts by its WsprDaemon one", con.execute(
        f"SELECT is_singleton FROM ({a}) WHERE spot_id = {twin}").fetchone(), (False,))
    check("every silver row is accounted for", t["silver_rows_before"], t["removed"] + t["mode_unknown"] + t["segment_unresolved"]
          + t["no_station_code"] + t["written"])
    check("each kind of exclusion happened", all(t[k] > 0 for k in ("removed", "mode_unknown", "segment_unresolved", "no_station_code")), True)
    check("a group with one sealed duplicate goes whole, and is counted", t["removed_with_a_sealed_duplicate"], 2)

    # copying silver's columns after deleting the rows would have been wrong: the test can tell
    tier_b.extract_day(c, tmp / "naive", D0, coded=True)
    naive = q.format(tmp / "naive")
    stale = con.execute(f"SELECT count(*) FILTER (g.crowding != s.crowding), count(*) FILTER (g.is_singleton != s.is_singleton) "
                       f"FROM ({a}) g JOIN ({naive}) s USING (spot_id)").fetchone()
    print(f"      silver's stored columns would have been wrong for crowding on {stale[0]} rows, is_singleton on {stale[1]}")
    check("silver's own crowding and is_singleton do count sealed stations here", all(stale), True)
    check("an extract that skipped the removal would be caught", all(X.check_spots(
        next((tmp / "naive").rglob("*.parquet")), S, site_group)[:3]), True)
    for x in ("wspr", "wspr_w", "t_truth", "t_truth_w", "station"):
        c.command(f"DROP DATABASE IF EXISTS {x}")
else:
    print("SKIP  the deletion test (set IONIS_CORE and IONIS_TEST_CH_PORT)")

print(f"\n{len(failures)} failures" if failures else "\nall pass")
sys.exit(1 if failures else 0)
