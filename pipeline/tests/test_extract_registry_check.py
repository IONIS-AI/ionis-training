"""ionis_extract.registry_check against the registry's own build, on synthetic days: no production database.

Run from pipeline/:  uv run python tests/test_extract_registry_check.py
With IONIS_CORE (an ionis-core checkout) and IONIS_TEST_CH_PORT (the HTTP port of a throwaway ClickHouse on
localhost, never production's: databases are dropped and created), the full comparison runs too.
"""

import datetime as dt
import os
import random
import sys
import tracemalloc
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ionis_eval import splits  # noqa: E402
from ionis_extract import registry_check as R  # noqa: E402
from ionis_extract.exclusion import block_code  # noqa: E402

failures = []


def check(name, got, want):
    ok = got == want
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {got!r} (want {want!r})")
    if not ok:
        failures.append(name)


def refused(name, fn, needle):
    try:
        fn()
        ok, e = False, "not refused"
    except Exception as ex:
        ok, e = needle in str(ex), str(ex).splitlines()[0][:120]
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {e}")
    if not ok:
        failures.append(name)


check("statements: semicolons in strings and comments don't split",
      R.statements("-- a; b;\nSELECT ';--', 1 - 2; -- served;\nSELECT 'it\\'s;';\n"), ["SELECT ';--', 1 - 2", "SELECT 'it\\'s;'"])
refused("statements: an unterminated last one", lambda: R.statements("SELECT 1;\nSELECT 2"), "no terminating semicolon")
refused("a scratch database outside e2_", lambda: R.Build(None, ".", "wspr"), "must be named e2_")

a = dict(a=1, b=1, c=2, d=2)
check("partitions equal up to relabelling", R.partition_diff(a, dict(a=9, b=9, c=7, d=7), set("abcd")), set())
check("a moved member changes both groups", R.partition_diff(a, dict(a=9, b=7, c=7, d=7), set("abcd")), set("abcd"))
check("a missing member changes its group", R.partition_diff(a, dict(a=9, b=9, c=7), set("abcd")), set("cd"))
one = {i: 0 for i in range(3000)}  # one set per member, as first written, needs hundreds of MB here
tracemalloc.start()
R.partition_diff(one, dict(one), set(one))
check("memory does not grow with the square of group size", tracemalloc.get_traced_memory()[1] < 20_000_000, True)
tracemalloc.stop()

site = {("K1ABC", "FN42"): (("FN42AA",), "verified"), ("W2XYZ", "FN42"): (("FN42AA",), "verified"),
        ("G4AAA", "IO91"): (("IO91",), "verified")}
lost = {**site, ("W2XYZ", "FN42"): (("FN42",), "provisional")}
gone = ("DL1ABC", "0", "JO62", "DL1ABC")
r = R.compare((lost, set()), (site, {("G4AAA", "0", "IO91", "G4AAA"), gone}), seed=7)
check("a lost shared locator is a changed group", r["grouped_differently"], {("K1ABC", "FN42"), ("W2XYZ", "FN42")})
check("a changed status is counted", r["status_changed"], {("provisional", "verified"): 1})
check("a group that only changes its name can change its split", r["reassigned"],
      {k for k in [("W2XYZ", "FN42")] if R._assignment("W2XYZ", 7) != R._assignment("K1ABC", 7)})
check("that example does move", len(r["reassigned"]), 1)
check("a locator learned from excluded data", r["locators_changed"], {("W2XYZ", "FN42")})
check("a receiver whose whole site is excluded data", r["devices_without_site"], {gone})
refused("a database name holding SQL", lambda: R.read_registry(None, "station; DROP", 2), "not a database name")
check("a device known only from excluded data", r["devices_only_published"], {("G4AAA", "0", "IO91", "G4AAA")})

core, port = os.environ.get("IONIS_CORE"), os.environ.get("IONIS_TEST_CH_PORT")
if core and port:
    import clickhouse_connect
    c = clickhouse_connect.get_client(host="127.0.0.1", port=int(port))
    have = {r[0] for r in c.query("SHOW DATABASES").result_rows}
    if "data_mgmt" in have or port == "8123":
        sys.exit("refusing: this looks like production")
    sql = {n: (Path(core) / R.SCRIPTS / f"{n}.sql").read_text() for n in ("ddl", "evidence", "build")}

    def script(name, **p):
        for s in R.statements(sql[name]):
            c.command(s, parameters=p)

    rng = random.Random(7)
    D0, DAYS, CUT = dt.date(2025, 5, 28), 14, 9
    last, cutoff = D0 + dt.timedelta(days=DAYS - 1), D0 + dt.timedelta(days=CUT - 1)
    calls = [f"K{i % 10}{chr(65 + i % 26)}{chr(65 + i // 26)}X" for i in range(60)] + ["K1AAX/P", "K1AAX-2", "k3adx", "N0CALL", "SWL"]
    sq = ["FN42", "IO91", "JO62", "QF56", "DM04", "FN31"]
    home = {n: rng.choice(sq) for n in calls}

    def loc(n):
        q = home[n] if rng.random() < .93 else rng.choice(sq)
        return q + (["AA", "AB"][calls.index(n) % 2] if rng.random() < .5 else "CD" if rng.random() < .02 else "")

    bronze, silver, raw, wd, link = [], [], {}, [], []
    sid = 0
    for d in range(DAYS):
        for _ in range(220):
            sid += 1
            t = dt.datetime.combine(D0, dt.time(), dt.timezone.utc) + dt.timedelta(days=d, minutes=2 * rng.randrange(720))
            active = calls[: 25 + 3 * d] + calls[-5:]
            tx, rx = rng.sample(active, 2)
            tl, rl = loc(tx), loc(rx)
            ph = rx in ("N0CALL", "SWL")
            mf, gt = rng.random() < .03, rng.random() < .03
            bronze.append([sid, t, tl, rl])
            silver.append([sid, t, tx, rx, tl[:4], rl[:4], ph, mf, gt])
            if rng.random() < .6:
                rid, band = rng.choice(["", "KA9Q_0", "KIWI_1"]), rng.choice([20, 40])
                k = (t, rx, rid, tx, band)
                if k not in raw:
                    raw[k] = (tl.lower(), rl)
                    wd.append([t, rx, rid, tx, band, tx, rng.random() < .15, tl[:4], rl[:4]])
                    link.append([t, rx, rid, tx, band, sid if rng.random() < .8 else None])

    def make(db, keep_s=lambda r: True, keep_w=lambda r: True):
        c.command(f"DROP DATABASE IF EXISTS {db}")
        c.command(f"CREATE DATABASE {db}")
        for t, cols in {
            "bronze": "id UInt64, timestamp DateTime('UTC'), grid FixedString(8), reporter_grid FixedString(8)",
            "silver": "spot_id UInt64, timestamp DateTime('UTC'), tx_call LowCardinality(String), rx_call LowCardinality(String), "
                      "tx_grid FixedString(4), rx_grid FixedString(4), placeholder_receiver Bool, receiver_multi_field Bool, rx_grid_from_tx Bool",
            "wsprdaemon_raw": "time DateTime('UTC'), rx_sign LowCardinality(String), rx_id LowCardinality(String), "
                              "tx_sign LowCardinality(String), band Int16, tx_loc FixedString(8), rx_loc FixedString(8)",
            "wsprdaemon_silver": "time DateTime('UTC'), rx_sign LowCardinality(String), rx_id LowCardinality(String), tx_sign LowCardinality(String), "
                                 "wd_band Int16, tx_call LowCardinality(String), tx_hashed Bool, tx_grid FixedString(4), rx_grid FixedString(4)",
            "wsprdaemon_link": "time DateTime('UTC'), rx_sign LowCardinality(String), rx_id LowCardinality(String), tx_sign LowCardinality(String), "
                               "wd_band Int16, spot_id Nullable(UInt64)"}.items():
            c.command(f"CREATE TABLE {db}.{t} ({cols}) ENGINE = MergeTree ORDER BY tuple()")
        for t, rows in (("bronze", bronze), ("silver", [r for r in silver if keep_s(r)]),
                        ("wsprdaemon_raw", [[*k, *v] for k, v in raw.items()]),
                        ("wsprdaemon_silver", [r for r in wd if keep_w(r)]), ("wsprdaemon_link", link)):
            c.insert(f"{db}.{t}", rows)

    def real(src, db, spans):
        """The registry built as production builds it: every evidence row kept, one version per span's end."""
        c.command(f"DROP DATABASE IF EXISTS {db}")
        c.command(f"CREATE DATABASE {db}")
        script("ddl", db=db)
        for v, (lo, hi) in enumerate(spans, start=1):
            script("evidence", db=db, src=src, silver_db=src, wd_db=src, link_db=src, day_from=lo, day_to=hi)
            c.command(f"TRUNCATE TABLE {db}.site_end_code")
            script("build", db=db, version=v, built_at="2026-01-01 00:00:00")

    make("t_src")
    real("t_src", "t_station", [(D0, D0 + dt.timedelta(days=5)), (D0 + dt.timedelta(days=6), last)])
    n_sites, n_dev = (c.query(f"SELECT count() FROM t_station.{t} WHERE registry_version = 2").result_rows[0][0] for t in ("site", "device"))
    seen = {r[0] for r in c.query("SELECT DISTINCT toString(status) FROM t_station.site WHERE registry_version = 2").result_rows}
    check("the synthetic registry has every live status", seen >= {"verified", "provisional", "portable", "ambiguous"}, True)
    same = {"site": dict(built=n_sites, published=n_sites, only_built=0, only_published=0),
            "device": dict(built=n_dev, published=n_dev, only_built=0, only_published=0)}

    all_days = [D0 + dt.timedelta(days=i) for i in range(DAYS)]
    b = R.Build(c, core, "e2_t_control", src="t_src")
    b.drop()
    b.prepare()
    for d in all_days[:4]:
        b.day(d)
    # stopped after a day's rows and before its record: the resumed build must not count them twice
    c.command("ALTER TABLE e2_t_control.days_done DELETE WHERE day = '2025-05-31' SETTINGS mutations_sync = 2")
    b = R.Build(c, core, "e2_t_control", src="t_src")
    b.prepare()
    ran = [b.day(d) is not None for d in all_days]
    check("a resumed build runs only the days not done", ran, [False] * 3 + [True] * 11)
    refused("a build with a day missing", lambda: b.build(last + dt.timedelta(days=1), D0), "holds 14 days")
    c.command("INSERT INTO e2_t_control.site_evidence SELECT * REPLACE (time + INTERVAL 1 YEAR AS time) FROM e2_t_control.site_evidence LIMIT 1")
    refused("a build over an unrecorded day's evidence", lambda: b.build(last, D0), "not recorded as done")
    c.command("ALTER TABLE e2_t_control.site_evidence DELETE WHERE toDate(time) > '2025-12-31' SETTINGS mutations_sync = 2")
    v = b.build(last, D0, seed_version=1, station="t_station")
    check("control: the published registry, ids and all", b.control_diff(v, "t_station"), same)
    check("the interrupted day's rows are held once", c.query(
        "SELECT count() - uniqExact(tuple(*)) FROM e2_t_control.site_evidence").result_rows[0][0], 0)
    kept = c.query("SELECT count() FROM e2_t_control.site_evidence").result_rows[0][0]
    check("the summary is smaller than the evidence", kept < c.query("SELECT count() FROM t_station.site_evidence").result_rows[0][0], True)
    c.command("ALTER TABLE e2_t_control.site_evidence DELETE WHERE callsign = 'K1BAX' SETTINGS mutations_sync = 2")
    v = b.build(last, D0, seed_version=1, station="t_station")
    check("a control missing one station's evidence fails", b.control_diff(v, "t_station") != same, True)

    class Sealed:
        checksum = "test"
        names = {"K0AAX", "K3ADX", "K7HAX"}
        blocks = {block_code(*splits.path_block("FN42", "QF56"))}

        def call(self, n):
            return n.upper() in self.names

    S = Sealed()

    def allowed(tx, rx, tg, rg):
        return not (S.call(tx) or S.call(rx) or block_code(*splits.path_block(tg, rg)) in S.blocks)

    make("t_cut", lambda r: r[1].date() <= cutoff and allowed(r[2], r[3], r[4], r[5]),
         lambda r: r[0].date() <= cutoff and allowed(r[5], r[1], r[7], r[8]))
    real("t_cut", "t_truth", [(D0, cutoff)])
    m = R.Build(c, core, "e2_t_masked", src="t_src")
    m.drop()
    m.prepare(S)
    for d in all_days[:CUT]:
        m.day(d)
    m.build(cutoff, D0)
    d = m.control_diff(1, "t_truth")
    check("masked: the registry built from inputs with the sealed rows deleted", [d[t][k] for t in d for k in ("only_built", "only_published")], [0] * 4)
    check("masked: not empty", d["site"]["built"] > 50 and d["device"]["built"] > 20, True)
    refused("a resume with another sealed set", lambda: R.Build(c, core, "e2_t_masked", src="t_src").prepare(), "another sealed set")
    refused("a resume from another source", lambda: R.Build(c, core, "e2_t_masked", src="t_cut").prepare(S), "other scripts, inputs")
    r = R.compare(R.read_registry(c, "e2_t_masked", 1), R.read_registry(c, "t_station", 2), seed=28)
    check("compare: every training site is in the published registry", r["sites_not_published"], set())
    check("compare: no device only the masked registry has", r["devices_only_masked"], set())
    print(f"      compare found {len(r['grouped_differently'])} regrouped of {r['training_sites']}, status {r['status_changed']}, "
          f"{len(r['devices_only_published'])} devices known only from excluded data")
    check("compare: the exclusions show", bool(r["status_changed"]) and bool(r["devices_only_published"]), True)
    for x in (b, m):
        x.drop()
    for x in ("t_src", "t_cut", "t_station", "t_truth"):
        c.command(f"DROP DATABASE {x}")
else:
    print("SKIP  the comparison with the registry's own build (set IONIS_CORE and IONIS_TEST_CH_PORT)")

print(f"\n{len(failures)} failures" if failures else "\nall pass")
sys.exit(1 if failures else 0)
