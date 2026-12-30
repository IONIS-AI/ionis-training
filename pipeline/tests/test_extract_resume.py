"""Kill and resume: an extract killed part-way must resume to the same rows as one that wasn't, and refuse to resume
on anything changed (V28 first-run plan, step 2).

Run from pipeline/:  uv run python tests/test_extract_resume.py
With IONIS_CORE (an ionis-core checkout) and IONIS_TEST_CH_PORT (the HTTP port of a throwaway ClickHouse on localhost,
never production's: databases `wspr`, `station`, `solar` and `data_mgmt` are created and dropped), real builds of Tier A
and solar are killed with SIGKILL and resumed, and the stop switch is tried on a long query. Without them, the offline
checks run.
"""

import datetime as dt
import json
import os
import random
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import duckdb  # noqa: E402
from ionis_eval import splits  # noqa: E402
from ionis_extract import exclusion as X  # noqa: E402
from ionis_extract import guard, manifest, resume, solar, tier_a  # noqa: E402

CHILD = len(sys.argv) > 1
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
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {str(e)[:200]}")
    else:
        ok = False
        print(f"FAIL  {name}: not refused")
    if not ok:
        failures.append(name)


class Sealed:
    checksum, seed, lookup = "test", 28, "names"
    names = {"K0AAX", "K3ADX"}
    groups = names
    blocks = {X.block_code(*splits.path_block("FN42", "QF56"))}

    def call(self, n):
        return n.upper() in self.names

    def fingerprint(self):
        return self.lookup


class Effect:
    unplaced = frozenset()

    def check(self, client, sealed, split):
        pass

    def manifest(self):
        return {"test": True}


core, port = os.environ.get("IONIS_CORE"), os.environ.get("IONIS_TEST_CH_PORT")
SPLIT = (dt.date(2025, 5, 1), dt.date(2025, 11, 15))
DAYS = [dt.date(2025, 5, 30) + dt.timedelta(days=i) for i in range(4)]
SOLAR = (dt.date(2025, 5, 20), dt.date(2025, 8, 3))
CALLS = [f"K{i % 10}{chr(65 + i % 26)}{chr(65 + i // 26)}X" for i in range(24)]
LIMITS = {"max_execution_time": 300, "max_memory_usage": 12_000_000_000, "max_bytes_before_external_group_by": 2_000_000_000,
          "max_bytes_before_external_sort": 2_000_000_000}


def connect():
    import clickhouse_connect
    return clickhouse_connect.get_client(host="127.0.0.1", port=int(port))


class Sent:
    """The bare client, noting the settings every request really goes out with."""
    query_retries = 2

    def __init__(self): self.c, self.sent = connect(), []

    def __getattr__(self, k):
        def call(*a, settings=None, **kw):
            self.sent.append(settings or {})
            return getattr(self.c, k)(*a, settings=settings, **kw)
        return call


class Run(guard.Guard):
    """The guard as a build uses it. `where` and `nth` kill the process, with no chance to tidy up; `at` is called
    ahead of each unit."""

    def __init__(self, where="", nth=0, at=None, client=None, run="resume-test", stop_file=None, floor=1):
        stop_file = stop_file or Path(tempfile.mkdtemp()) / "STOP"
        super().__init__(client or connect(), run, dt.datetime.now(dt.timezone.utc) + dt.timedelta(minutes=10), LIMITS, stop_file,
                         memory_floor=floor)
        self.where, self.nth, self.at, self.units = where, nth, at, []

    def _now(self, where):
        if where == self.where:
            self.nth -= 1
            return self.nth == 0
        return False

    def before(self, unit, root):
        super().before(unit, root)
        self.units.append(unit)
        if self.at:
            self.at(unit)

    def command(self, sql, *a, **k):
        r = super().command(sql, *a, **k)
        if ".silver SELECT" in sql and self._now("load"):
            os.kill(os.getpid(), signal.SIGKILL)
        return r

    def raw_stream(self, sql, *a, **k):
        s = super().raw_stream(sql, *a, **k)
        if not self._now("stream"):
            return s

        class Half:
            def __enter__(self): return self
            def __exit__(self, *_): s.close()

            def read(self, n):
                if hasattr(self, "one"):
                    os.kill(os.getpid(), signal.SIGKILL)
                self.one = True
                return s.read(1000)
        return Half()


def build(part, root, client=None, spec_version="test", days=DAYS, sealed=None):
    c = client or Run()
    if part == "solar":
        return solar.extract(c, root, *SOLAR, spec_version)
    code = {n: i for i, n in enumerate(CALLS, start=1)}
    return X.extract(c, root, days, SPLIT, core, spec_version, sealed or Sealed(), {i: n for n, i in code.items()},
                     {i: i for i in code.values()}, Effect())


def dies_before(module, name, nth):
    """The nth call of module.name kills the process instead."""
    real, left = getattr(module, name), [nth]

    def f(*a, **k):
        left[0] -= 1
        if left[0] == 0:
            os.kill(os.getpid(), signal.SIGKILL)
        return real(*a, **k)
    setattr(module, name, f)


if CHILD:
    part, root, where, nth = sys.argv[1], Path(sys.argv[2]), sys.argv[3], int(sys.argv[4])
    if where == "record":                       # the file is in place, its record isn't
        dies_before(resume.Journal, "record", nth)
    if where == "publish":                      # everything is written but manifest.json's own name
        real = manifest.write

        def write(*a, **k):
            dies_before(os, "replace", 1)
            return real(*a, **k)
        manifest.write = write
    build(part, root, Run(where, nth))
    sys.exit("the child was not killed")

tmp = Path(tempfile.mkdtemp())

# --- the journal alone ---
root = tmp / "j"


def put(name, text="x"):
    (root / name).parent.mkdir(parents=True, exist_ok=True)
    (root / name).write_text(text)
    return root / name


OURS = [root / n for n in ("a.parquet", "deep/b.parquet")]
RUN = {"part": "t", "inputs": {"wspr.silver": {"2025-05-30": [3, "9"], "2025-05-31": [4, "8"]}}}
with resume.Journal(root) as j:
    check("a new extract has nothing finished", j.begin(RUN, OURS), {})
    refused("a second process on the same extract", lambda: resume.Journal(root).__enter__(), "another process", RuntimeError)
    j.record("a", put("a.parquet", "A"), 1, {"n": 1})
    put("deep/b.parquet"), put("deep/b.parquet.tmp"), put("a.parquet.tmp")
with resume.Journal(root) as j:
    check("a finished unit is remembered, with its counts", {k: (v["rows"], v["counts"]) for k, v in j.begin(RUN, OURS).items()}, {"a": (1, {"n": 1})})
    check("what had no record is gone, what had one stays", sorted(p.name for p in root.rglob("*") if p.is_file()), ["a.parquet"])
    check("the journal stands outside the extract", j.dir.parent == root.parent and j.dir != root, True)
put("deep/notes.txt")
with resume.Journal(root) as j:
    refused("a file this extract didn't write", lambda: j.begin(RUN, OURS), "deep/notes.txt")
check("  is left alone", (root / "deep/notes.txt").exists(), True)
(root / "deep/notes.txt").unlink()
with resume.Journal(root) as j:
    one, two = j.scratch("w"), j.scratch("w")
check("each start gets a working database of its own, and the earlier ones' names", (one[1], two[1], one[0] != two[0]), ([], [one[0]], True))
changed = json.loads(json.dumps(RUN))
changed["inputs"]["wspr.silver"]["2025-05-31"] = [4, "7"]
with resume.Journal(root) as j:
    refused("a changed input, by its table and day", lambda: j.begin(changed, OURS), "/inputs/wspr.silver/2025-05-31")
    check("  and the finished file is untouched by the refusal", (root / "a.parquet").read_text(), "A")
put("a.parquet", "B")
with resume.Journal(root) as j:
    refused("a finished file that changed", lambda: j.begin(RUN, OURS), "not the file that was recorded")
put("k/other.txt")
refused("a directory with files and no journal", lambda: resume.Journal(root / "k").__enter__(), "has no journal")
check("days read each side stay inside the split", resume.span([SPLIT[0], SPLIT[1]], SPLIT),
      [SPLIT[0], SPLIT[0] + dt.timedelta(days=1), SPLIT[1] - dt.timedelta(days=1), SPLIT[1]])


# --- the guard alone ---
class Fake:
    query_retries = 2

    def __init__(self, rows=()): self.sent, self.rows = [], list(rows)

    def query(self, sql, parameters=None, settings=None):
        self.sent.append(settings)
        return type("R", (), {"result_rows": self.rows})
    command = insert = raw_stream = query


soon = dt.datetime.now(dt.timezone.utc) + dt.timedelta(seconds=100)
refused("a run without a memory cap", lambda: guard.Guard(Fake(), "run-1", soon, {**LIMITS, "max_memory_usage": 0}, tmp / "S"), "max_memory_usage")
refused("a run whose earlier queries still run", lambda: guard.Guard(Fake([["q1"]]), "run-1", soon, LIMITS, tmp / "S"), "still on the server", RuntimeError)
refused("a build with a bare client", lambda: solar.extract(Fake(), tmp / "bare", *SOLAR, "s"), "guard.Guard", TypeError)
f = Fake()
g = guard.Guard(f, "run-1", soon, LIMITS, tmp / "S")
check("its first look at the server is limited too", all(f.sent[0].get(k, 0) > 0 for k in guard.Guard.REQUIRED), True)
f.sent.clear()
for looser in ("max_memory_usage = 13000000000", "max_bytes_before_external_sort=0", "max_memory_usage = '9'", "max_execution_time = 5",
               "max_execution_time = /* seconds */ 0", "result_overflow_mode = 'break'"):
    refused(f"a statement that sets {looser}", lambda: g.query(f"SELECT 1 SETTINGS x = 1, {looser}"), "only the run may")
g.query("SELECT 'max_execution_time = 0' -- max_memory_usage = 0\nSETTINGS max_memory_usage = 1000, max_threads = 2")
refused("a second client of the same run", lambda: guard.Guard(Fake(), "run-1", soon, LIMITS, tmp / "S"), "another process", RuntimeError)
check("a reached limit fails the query, never cuts its result", {k: v for k, v in f.sent[-1].items() if "overflow" in k},
      dict.fromkeys(guard.Guard.WHOLE, "throw"))
f.sent.clear()
for call in (g.query, g.command, g.raw_stream, g.insert):
    call("SELECT 1", settings={"max_memory_usage": 10 ** 12, "x": 1})
check("every kind of statement carries every limit, the run's name, and its own other settings",
      [{k: s[k] for k in s if k != "max_execution_time" and "overflow" not in k} for s in f.sent],
      [{**{k: v for k, v in LIMITS.items() if k != "max_execution_time"}, "x": 1, "log_comment": "run-1"}] * 4)
check("no statement may outlast the hard end", all(90 < s["max_execution_time"] <= 100 for s in f.sent), True)
check("the client never sends a statement twice", f.query_retries, 0)
f.rows = [[40 * guard.GIB, 100 * guard.GIB]]
g.before("a day", tmp)
f.rows = [[29 * guard.GIB, 100 * guard.GIB]]
refused("memory below the floor", lambda: g.before("a day", tmp), "29 GiB, below 30", guard.Stopped)
f.rows = [[float("nan"), 1]]
refused("memory unknown", lambda: g.before("a day", tmp), "memory", guard.Stopped)
g.server_disk_floor, f.rows = 200 * guard.GIB, [[40 * guard.GIB, 100 * guard.GIB]]
refused("the server's disk below its floor", lambda: g.before("a day", tmp), "disk free on the server", guard.Stopped)
(tmp / "S").touch()
refused("the stop file", lambda: g.query("SELECT 1"), "stop file", guard.Stopped)
g.stop_file, g.end = tmp / "none", dt.datetime.now(dt.timezone.utc)
refused("the hard end", lambda: g.query("SELECT 1"), "hard end", guard.Stopped)


class Ends(Fake):
    """A query that ends by itself between the look and the kill."""
    def command(self, sql, **k):
        self.rows = []
        raise RuntimeError("Code: 785. DB::Exception: No query to kill. (NOTHING_TO_KILL)")


check("stopping a run whose query has just ended isn't an error", guard.stop(Ends([["q1"]]), "run-1", tmp / "S4", clear_s=0), 1)
g.stop_file = tmp / "S"
refused("a stop isn't confirmed while the run's process lives, as a query may be on its way", lambda: guard.stop(
    Fake(), "run-1", tmp / "S", wait_s=1, clear_s=0), "still runs", RuntimeError)
g.close()
check("  and is once it has ended", guard.stop(Fake(), "run-1", tmp / "S", wait_s=5, clear_s=0), 0)


# --- real builds, killed ---
def fill(c):
    """Four days with every input a trial has: spots of both sources, noise, links, rejects, registry, coverage; and solar."""
    ddl = Path(core) / "src"
    for db in ("wspr", "station", "solar", "data_mgmt"):
        c.command(f"CREATE DATABASE {db}")
    for n in (56, 57, 60, 62, 63, 64, 65, 66, 68, 69):
        for s in X._statements(next(ddl.glob(f"{n}-*.sql")).read_text()):
            c.command(s)
    c.command("CREATE TABLE data_mgmt.silver_build_log (step String, status String, year UInt16, gap_build UInt32, at DateTime) ENGINE = MergeTree ORDER BY at")
    c.command("INSERT INTO data_mgmt.silver_build_log VALUES ('year', 'published', 2025, 7, '2025-12-01 00:00:00')")
    rng, sq = random.Random(5), ["FN42", "IO91", "JO62", "QF56", "DM04", "FN31"]
    home = {n: sq[i % len(sq)] for i, n in enumerate(CALLS)}
    code = {n: i for i, n in enumerate(CALLS, start=1)}
    built = dt.datetime(2025, 12, 1)
    c.insert("station.site", [[2, built, code[n], n, home[n], home[n], [home[n]], "verified"] for n in CALLS],
             column_names=["registry_version", "built_at", "site_id", "callsign", "square", "locator", "locators", "status"])
    c.insert("station.device", [[2, code[n], code[n], n, "KIWI_1", "active"] for n in CALLS],
             column_names=["registry_version", "device_id", "site_id", "rx_sign", "rx_id", "status"])
    utc = dt.timezone.utc
    first = dt.datetime.combine(DAYS[0] - dt.timedelta(days=1), dt.time(), utc)
    gaps = []
    for f in ("wsprdaemon_spots", "wsprdaemon_noise"):
        cut = first + dt.timedelta(days=2, hours=1)
        gaps += [[7, f, "", first, cut, "observed", "hour", "spot time", "", ""],
                 [7, f, "", cut, cut + dt.timedelta(minutes=10), "partial", "hour", "spot time", "", ""],
                 [7, f, "", cut + dt.timedelta(minutes=10), first + dt.timedelta(days=8), "observed", "hour", "spot time", "", ""]]
    c.insert("data_mgmt.gap_register", gaps)
    noise, wd, sp, link, rej, n = [], [], [], [], [], 0
    listeners = CALLS[:14]
    for d in range(6):
        for m in range(0, 90, 2):
            t = first + dt.timedelta(days=d, minutes=m)
            for rx in listeners:
                for band in (105, 107):
                    if rng.random() < .8:
                        noise.append([t, t, rx, "KIWI_1", home[rx], band, "main", -120 + rng.random(), None if rng.random() < .3 else -118.5, False])
            for tx in rng.sample(CALLS, 5):
                band = rng.choice((105, 107))
                hz = {105: 7040100, 107: 14097100}[band] + rng.randrange(50)
                for rx in rng.sample([x for x in CALLS if x != tx], 6):
                    n += 1
                    snr = rng.randrange(-28, 5)
                    on_wd = rx in listeners and rng.random() < .7
                    if on_wd:
                        wd.append([n, t, t, 1, "WSPR-2", "wsprd/wspr", tx, band - 85, tx, rx, "KIWI_1", home[tx], home[rx], band, hz, "main", snr, 23, .1])
                    if not on_wd or rng.random() < .6:
                        sp.append([n, "archive", t, t, 1, "WSPR-2", "2.6", tx, rx, code[tx], code[rx], home[tx], home[rx], band, hz, "Hz", snr, 23, 0, True, n, 1, [n]])
                        if on_wd:
                            link.append([t, rx, "KIWI_1", tx, band - 85, "selected", n, True])
                if rng.random() < .3:
                    rx = rng.choice([x for x in listeners if x != tx])
                    rej.append([t, rx, "KIWI_1", tx, band - 85, "RULE", "x", t, tx, band, "main", 1, "WSPR-2", False])
    c.insert("wspr.wsprdaemon_noise_silver", noise, column_names=["time", "cycle", "rx_sign", "rx_id", "rx_grid", "band", "segment", "rms_level", "c2_level", "off_grid"])
    c.insert("wspr.wsprdaemon_silver", wd, column_names=["spot_id", "time", "cycle", "code", "mode", "decoder_generation", "tx_sign", "wd_band", "tx_call", "rx_sign",
             "rx_id", "tx_grid", "rx_grid", "band", "frequency_hz", "segment", "snr", "power_dbm", "dt"])
    c.insert("wspr.silver", sp, column_names=["spot_id", "source", "timestamp", "cycle", "code", "mode", "version", "tx_call", "rx_call", "tx_code", "rx_code", "tx_grid",
             "rx_grid", "band", "frequency_hz", "frequency_precision", "snr", "power_dbm", "drift", "in_reporting_view", "group_id", "group_n", "group_members"])
    c.insert("wspr.wsprdaemon_link", link)
    c.insert("wspr.wsprdaemon_silver_rejects", rej)
    c.command("INSERT INTO solar.silver (series, observed_at, interval_s, source, value, is_latest) "
              "SELECT 'kp', toDateTime('2025-05-19 00:00:00', 'UTC') + number * 10800, 10800, 'gfz', if(number % 50 = 0, NULL, number % 9), true FROM numbers(700)")
    c.command("INSERT INTO solar.silver (series, observed_at, interval_s, source, value, is_latest) "
              "SELECT 'speed', toDateTime('2025-05-19 00:00:00', 'UTC') + number * 60, 60, 'ncei-dscovr', 300 + number % 100, true FROM numbers(120000)")


def rows_of(root):
    return f"SELECT * FROM read_parquet('{root}/**/*.parquet')"


def same_rows(a, b):
    a, b = rows_of(a), rows_of(b)
    con = duckdb.connect()
    n = con.execute(f"SELECT count(*) FROM ({a})").fetchone()[0]
    return n, con.execute(f"SELECT (SELECT count(*) FROM (({a}) EXCEPT ALL ({b}))), (SELECT count(*) FROM (({b}) EXCEPT ALL ({a})))").fetchone()


def appears(run):
    """Wait until the server runs a query of `run`."""
    end = time.monotonic() + 20
    while not guard.running(c, run):
        if time.monotonic() > end:
            sys.exit(f"FAIL  no query of {run} ever ran")
        time.sleep(.02)


def killed(part, root, where, nth):
    r = subprocess.run([sys.executable, __file__, part, str(root), where, str(nth)], capture_output=True, text=True)
    if r.returncode != -signal.SIGKILL:
        print(r.stdout[-500:], r.stderr[-1500:])
    return r.returncode


if core and port:
    c = connect()
    if port == "8123" or c.query("SELECT count() FROM system.tables WHERE database = 'data_mgmt' AND name = 'ingest_log'").result_rows[0][0]:
        sys.exit("refusing: this looks like production")
    names = {x for (x,) in c.query("SHOW DATABASES").result_rows}
    if names & {"wspr", "station", "solar", "data_mgmt"}:              # an interrupted test's are dropped by hand
        sys.exit(f"refusing: the server already holds {sorted(names & {'wspr', 'station', 'solar', 'data_mgmt'})}")
    fill(c)
    whole = manifest.verify(tmp / "whole", build("tier_a", tmp / "whole"))
    check("there are trials of every kind to compare", all(whole["trials"][k] > 50 for k in ("decoded", "not_decoded", "unknown")), True)

    # one build killed three times, each at a worse moment, then left to finish
    r = tmp / "killed"
    check("killed while a day's inputs load", killed("tier_a", r, "load", 2), -signal.SIGKILL)
    check("  the finished day is kept", sorted(p.stem for p in (tmp / "killed.journal/units").glob("*.json")), [str(DAYS[0])])
    first = manifest.sha256_file(tier_a.day_path(r, DAYS[0]))
    check("killed while a day's trials are being written", killed("tier_a", r, "stream", 2), -signal.SIGKILL)
    check("  half a file is left behind", len(list(r.rglob("*.tmp"))), 1)
    check("killed with a day's file in place but not recorded", killed("tier_a", r, "record", 1), -signal.SIGKILL)
    olds = json.loads((tmp / "killed.journal/scratch.json").read_text())
    def there():
        """This test's own working databases still on the server, by the names its journals recorded."""
        mine = {x for p in tmp.glob("*.journal/scratch.json") for x in json.loads(p.read_text())}
        return sorted(mine & {x for (x,) in c.query("SHOW DATABASES").result_rows})
    check("  each start had its own working database, and only the last is still there", (len(set(olds)), there()), (3, olds[-1:]))
    late, going = [], []

    def orphan():                               # a lost client's insert, which the server goes on writing
        try:
            connect().command(f"INSERT INTO {olds[-1]}.silver SELECT * FROM wspr.silver WHERE NOT ignore(sleepEachRow(0.002))",
                              settings={"max_block_size": 100, "min_insert_block_size_rows": 100, "max_threads": 1, "log_comment": "orphan",
                                        "function_sleep_max_microseconds_per_block": 60_000_000})
        except Exception as e:
            print(f"      the orphan ended: {str(e)[:120]}")
    th = threading.Thread(target=orphan)
    th.start()
    appears("orphan")

    def later(_):
        going.append(len(guard.running(c, "orphan")))
        try:
            c.command(f"INSERT INTO {olds[-1]}.silver SELECT * FROM wspr.silver")
        except Exception as e:
            late.append("UNKNOWN_DATABASE" in str(e))
    b = Run(at=later)
    got = manifest.verify(r, build("tier_a", r, b))
    check("the resumed build does only the days that weren't finished", b.units, DAYS[2:])
    th.join()
    check("  an earlier start's insert was still running when the first of them began", going[0], 1)
    check("  and a later one has nowhere to go", late, [True, True])
    check("  no working database is left", there(), [])
    n, diff = same_rows(tmp / "whole", r)
    check(f"KILL AND RESUME, Tier A: the same {n:,} rows, every column", diff, (0, 0))
    check("  the first day's file was never rewritten", manifest.sha256_file(tier_a.day_path(r, DAYS[0])), first)
    check("  the manifests agree in everything but the time and the files' bytes",
          resume.differences(*({k: v for k, v in m.items() if k not in ("created_utc", "files")} for m in (whole, got))), [])
    check("  the manifest holds every input's content for every day read", {t: len(got["inputs"][t]) for t in X.BY_DAY},
          {"wspr.wsprdaemon_silver": 6, "wspr.wsprdaemon_noise_silver": 6, "wspr.silver": 4, "wspr.wsprdaemon_link": 4, "wspr.wsprdaemon_silver_rejects": 4})
    refused("a frozen extract is not built again", lambda: build("tier_a", r), "already frozen")

    manifest.verify(tmp / "sw", build("solar", tmp / "sw"))
    check("solar killed while a month is being written", killed("solar", tmp / "sk", "stream", 3), -signal.SIGKILL)
    check("  two months are kept", len(list((tmp / "sk.journal/units").glob("*.json"))), 2)
    b = Run()
    manifest.verify(tmp / "sk", build("solar", tmp / "sk", b))
    n, diff = same_rows(tmp / "sw", tmp / "sk")
    check(f"KILL AND RESUME, solar: the same {n:,} rows, every column", diff, (0, 0))
    check("  only the months that weren't finished", b.units, ["2025-07", "2025-08"])
    check("killed while the finished extract is being frozen", killed("solar", tmp / "sp", "publish", 1), -signal.SIGKILL)
    check("  it doesn't pass for frozen", (tmp / "sp" / manifest.MANIFEST).exists(), False)
    b = Run()
    manifest.verify(tmp / "sp", build("solar", tmp / "sp", b))
    check("  and is frozen by the next call, with nothing built again", b.units, [])

    # anything changed is refused on resume; each change is one cell or one row, and is put back
    r = tmp / "changed"
    killed("tier_a", r, "load", 3)
    day = str(DAYS[1])

    def changes(name, do, undo, needle):
        c.command(do, settings={"mutations_sync": 2})
        refused(name, lambda: build("tier_a", r), needle)
        c.command(undo, settings={"mutations_sync": 2})

    noise = "wspr.wsprdaemon_noise_silver"
    at = c.query(f"SELECT toString(time), rx_sign, band FROM {noise} WHERE toDate(time) = '{day}' AND c2_level IS NULL LIMIT 1").result_rows[0]
    w = f"WHERE time = '{at[0]}' AND rx_sign = '{at[1]}' AND band = {at[2]}"
    changes("CHANGED INPUT: one noise value, in a row that also holds a NULL", f"ALTER TABLE {noise} UPDATE rms_level = rms_level + 1 {w}",
            f"ALTER TABLE {noise} UPDATE rms_level = rms_level - 1 {w}", f"/inputs/{noise}/{day}")
    sid = c.query(f"SELECT min(spot_id) FROM wspr.silver WHERE toDate(timestamp) = '{day}'").result_rows[0][0]
    changes("CHANGED INPUT: one spot's SNR", f"ALTER TABLE wspr.silver UPDATE snr = snr + 1 WHERE spot_id = {sid}",
            f"ALTER TABLE wspr.silver UPDATE snr = snr - 1 WHERE spot_id = {sid}", f"/inputs/wspr.silver/{day}")
    changes("CHANGED INPUT: one WsprDaemon reject, by its cycle's day", f"INSERT INTO wspr.wsprdaemon_silver_rejects (time, cycle, rx_sign, rule) VALUES ('{day} 00:00:00', '{day} 00:00:00', 'ZZ', 'new')",
            "ALTER TABLE wspr.wsprdaemon_silver_rejects DELETE WHERE rule = 'new'", "/inputs/wspr.wsprdaemon_silver_rejects")
    changes("CHANGED INPUT: the gap register's build", "ALTER TABLE data_mgmt.gap_register UPDATE reason = 'x' WHERE state = 'partial'",
            "ALTER TABLE data_mgmt.gap_register UPDATE reason = '' WHERE state = 'partial'", "/inputs/data_mgmt.gap_register/7")
    changes("CHANGED INPUT: a receiver's site", "ALTER TABLE station.device UPDATE site_id = 9 WHERE device_id = 1",
            "ALTER TABLE station.device UPDATE site_id = 1 WHERE device_id = 1", "/inputs/station.device")
    refused("changed days", lambda: build("tier_a", r, days=DAYS[:3]), "/days")
    refused("a changed specification version", lambda: build("tier_a", r, spec_version="other"), "/spec_version")
    other = Sealed()
    other.lookup = "other names"
    refused("changed sealed names", lambda: build("tier_a", r, sealed=other), "/sealed_sha256")
    refused("another run name, which would hide an earlier start's queries", lambda: build("tier_a", r, Run(run="other-run")), "/run")
    real = resume.code_sha256
    resume.code_sha256 = lambda: "other"
    refused("changed code", lambda: build("tier_a", r), "/code_sha256")
    resume.code_sha256 = real

    # a change made after the resume's first look, then put back: the day built meanwhile must not be kept
    last = c.query(f"SELECT min(spot_id) FROM wspr.silver WHERE toDate(timestamp) = '{DAYS[2]}'").result_rows[0][0]

    def snr(by):
        c.command(f"ALTER TABLE wspr.silver UPDATE snr = snr + {by} WHERE spot_id = {last}", settings={"mutations_sync": 2})
    refused("CHANGED INPUT while a day is built", lambda: build("tier_a", r, Run(at=lambda d: d == DAYS[2] and snr(1))),
            f"{DAYS[2]}: the inputs changed", RuntimeError)
    check("  that day is not kept", sorted(p.stem for p in (tmp / "changed.journal/units").glob("*.json")), [str(d) for d in DAYS[:2]])
    snr(-1)
    refused("CHANGED INPUT after its day is done: not frozen", lambda: build("tier_a", r, Run(at=lambda d: d == DAYS[3] and snr(1))),
            "changed during the build", RuntimeError)
    snr(-1)
    r2, fn = tmp / "functions", "CREATE OR REPLACE FUNCTION ionis_geo_lat AS (v) -> 0."
    refused("a geometry function changed between days", lambda: build("tier_a", r2, Run(at=lambda d: d == DAYS[1] and c.command(fn))),
            "/server/functions", RuntimeError)
    for q in X._statements(next((Path(core) / "src").glob("56-*.sql")).read_text()):
        c.command(q)
    check("  no manifest was written", (r / manifest.MANIFEST).exists() or (r2 / manifest.MANIFEST).exists(), False)
    for x in (r, r2):
        manifest.verify(x, build("tier_a", x))
        check("with every change put back, it resumes, to the same rows", same_rows(tmp / "whole", x)[1], (0, 0))

    # solar: a row with no value is part of what was read
    killed("solar", tmp / "sc", "stream", 2)
    c.command("ALTER TABLE solar.silver UPDATE withdrawn = true WHERE series = 'kp' AND value IS NULL AND observed_at > '2025-06-01'", settings={"mutations_sync": 2})
    refused("CHANGED INPUT, solar: a row whose value is NULL", lambda: build("solar", tmp / "sc"), "/inputs/kp (gfz)")

    # the stop switch, on a real query and a real build
    end = dt.datetime.now(dt.timezone.utc) + dt.timedelta(minutes=10)
    g, out = guard.Guard(connect(), "stop-test", end, LIMITS, tmp / "STOP"), []

    def long_query():
        try:
            out.append(g.query("SELECT count() FROM numbers(100000000000000) WHERE sipHash64(number) = 7"))
        except Exception as e:
            out.append(str(e))
        g.close()                               # as when the run's process ends
    th = threading.Thread(target=long_query)
    th.start()
    appears("stop-test")
    refused("a new client of a run whose query still runs", lambda: guard.Guard(connect(), "stop-test", end, LIMITS, tmp / "S2"), "still on the server", RuntimeError)
    r1 = subprocess.run([sys.executable, "-m", "ionis_extract.guard", "stop", "stop-test", "--host", "127.0.0.1", "--port", port,
                         "--stop-file", str(tmp / "STOP")], capture_output=True, text=True, cwd=Path(__file__).resolve().parents[1])
    print("      " + (r1.stdout + r1.stderr).strip())
    check("STOP SWITCH: none of the run's queries is left on the server", guard.running(c, "stop-test"), [])
    th.join(10)
    check("  the client saw its query end", "cancelled" in str(out[0]).lower(), True)
    refused("  and can't start another", lambda: g.query("SELECT 1"), "stop file", guard.Stopped)
    sent = Sent()
    manifest.verify(tmp / "guarded", build("tier_a", tmp / "guarded", Run(client=sent, run="guarded-build", stop_file=tmp / "S3")))
    check("every request of a whole build carries all four limits, none looser",
          (len(sent.sent) > 40, [q for q in sent.sent if not all(0 < q.get(k, 0) <= LIMITS[k] for k in LIMITS)]), (True, []))
    check("  and only its very first look, before the run begins, has no run name", [("log_comment" in q) for q in sent.sent].count(False), 1)
    import clickhouse_connect
    cut = clickhouse_connect.get_client(host="127.0.0.1", port=int(port), settings={"max_result_rows": 500, "result_overflow_mode": "break", "max_block_size": 100})
    refused("a result the server would have cut short is refused, not frozen", lambda: build("tier_a", tmp / "cut", Run(client=cut)), "", Exception)
    check("  no day of it was kept", list((tmp / "cut.journal/units").glob("*.json")), [])
    refused("a build starts no day with too little memory", lambda: build("tier_a", tmp / "low", Run(floor=2 ** 60)), "memory available", guard.Stopped)
    if c.query("EXISTS TABLE system.query_log").result_rows[0][0]:
        c.command("SYSTEM FLUSH LOGS")
        cap = " OR ".join(f"toUInt64OrZero(Settings['{k}']) NOT BETWEEN 1 AND {v}" for k, v in LIMITS.items())
        n, bad = c.query(f"SELECT count(), countIf({cap}) FROM system.query_log WHERE type = 'QueryFinish' AND log_comment = 'guarded-build'").result_rows[0]
        check("  the server's own log agrees, on the limits each query really ran under", (n > 40, bad), (True, 0))
    else:
        print("SKIP  the limits in the server's own log (this server keeps no query log)")
    for db in (*there(), "wspr", "station", "solar", "data_mgmt"):
        c.command(f"DROP DATABASE IF EXISTS {db}")
else:
    print("SKIP  the killed builds (set IONIS_CORE and IONIS_TEST_CH_PORT)")

print(f"\n{len(failures)} failures" if failures else "\nall pass")
sys.exit(1 if failures else 0)
