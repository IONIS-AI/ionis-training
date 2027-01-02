"""Step 11's queries and counting (ionis_m2/completeness_reads.py), on made-up rows through clickhouse-local. Run from pipeline/: uv run python tests/test_m2_completeness_reads.py      (needs clickhouse)"""
import datetime as dt
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ionis_m2 import completeness_reads as C, receivers as R  # noqa: E402

bad = 0
LOCAL = ["clickhouse-local"] if shutil.which("clickhouse-local") else ["clickhouse", "local"]


def check(name, got, want):
    global bad
    ok = got == want
    bad += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {got!r}" + ("" if ok else f" (want {want!r})"))


TABLES = """
CREATE FUNCTION ionis_geo_distance_km AS (a, b) -> if(a = b, 0, 2000);
CREATE TABLE silver (spot_id UInt64, timestamp DateTime('UTC'), cycle DateTime('UTC') MATERIALIZED toStartOfInterval(timestamp, INTERVAL 2 MINUTE), band Int32 DEFAULT 107, tx_call String, rx_call String, tx_code Nullable(UInt32) DEFAULT cityHash64(tx_call) % 1000 + 1,
  rx_code Nullable(UInt32) DEFAULT cityHash64(rx_call) % 1000 + 1, tx_grid FixedString(4) DEFAULT 'EM12', rx_grid FixedString(4) DEFAULT 'FN42', snr Int8 DEFAULT -10, power_dbm Int8 DEFAULT 23, mode String DEFAULT 'WSPR-2', frequency_hz Nullable(UInt64) DEFAULT 14097100,
  frequency_precision String DEFAULT 'Hz', in_reporting_view Bool DEFAULT 1, placeholder_receiver Bool DEFAULT 0, receiver_multi_field Bool DEFAULT 0, rx_grid_from_tx Bool DEFAULT 0) ENGINE = Memory;
CREATE TABLE silver_rejects (timestamp DateTime('UTC'), cycle DateTime('UTC') MATERIALIZED toStartOfInterval(timestamp, INTERVAL 2 MINUTE), band Int32 DEFAULT 107, rx_call String, tx_call String, rule String DEFAULT 'RULE-1', defect String DEFAULT 'd') ENGINE = Memory;
CREATE TABLE wsprdaemon_silver (time DateTime('UTC'), cycle DateTime('UTC') MATERIALIZED toStartOfInterval(time, INTERVAL 2 MINUTE), band Int32 DEFAULT 107, segment String DEFAULT 'main', rx_sign String, rx_id String DEFAULT 'A', tx_call String, tx_sign String DEFAULT tx_call,
  wd_band Int16 DEFAULT 20, tx_grid FixedString(4) DEFAULT 'EM12', rx_grid FixedString(4) DEFAULT 'FN42', mode String DEFAULT 'WSPR-2', decoder_generation Nullable(String) DEFAULT 'wd-3.1/wspr') ENGINE = Memory;
CREATE TABLE wsprdaemon_silver_rejects (time DateTime('UTC'), cycle DateTime('UTC') MATERIALIZED toStartOfInterval(time, INTERVAL 2 MINUTE), band Int32 DEFAULT 107, rx_sign String, tx_call String, rule String DEFAULT 'RULE-2', defect String DEFAULT 'd') ENGINE = Memory;
CREATE TABLE wsprdaemon_link (time DateTime('UTC'), rx_sign String, rx_id String DEFAULT 'A', tx_sign String, wd_band Int16 DEFAULT 20, link String DEFAULT 'selected', spot_id Nullable(UInt64)) ENGINE = Memory;
CREATE TABLE sealed_calls (call String) ENGINE = Memory; CREATE TABLE sealed_blocks (code UInt16) ENGINE = Memory; CREATE TABLE devices (sign String, rx String, square String, device UInt32) ENGINE = Memory;
CREATE TABLE who (call String, number UInt32, station UInt32, nobody UInt8, whole UInt32) ENGINE = Memory;
INSERT INTO devices VALUES ('S1', 'A', 'FN42', 71), ('S1', 'B', 'FN42', 72), ('S2', 'A', 'IO91', 80);
"""
AT = "2025-07-09 12:10:00"


def put(table, **v):
    return f"INSERT INTO {table} ({', '.join(v)}) VALUES ({', '.join(str(x) if isinstance(x, (int, float)) else repr(x) for x in v.values())});\n"


def ws(tx, rx="S1", at=AT, **v):
    return put("silver", timestamp=at, tx_call=tx, rx_call=rx, **v)


def wd(tx, rx="S1", at=AT, **v):
    return put("wsprdaemon_silver", time=at, tx_call=tx, rx_sign=rx, **v)


def run(query, *data, day=AT[:10], **params):
    with tempfile.TemporaryDirectory() as tmp:
        p = {"d": day, "db": "default", **params}
        out = subprocess.run([*LOCAL, "--path", tmp, *(f"--param_{k}={v}" for k, v in p.items()), "--prefer_column_name_to_alias=1", "--query", TABLES + "".join(data) + query.split("SETTINGS join_use_nulls")[0] + " FORMAT JSONCompact"], capture_output=True, text=True, check=False)
    if out.returncode:
        raise SystemExit(out.stderr[:3000])
    got = json.loads(out.stdout)
    return [dict(zip([m["name"] for m in got["meta"]], (int(x) if isinstance(x, str) and x.isdigit() else x for x in r))) for r in got["data"]]


# ---- read 1: lost, or only without a link ----
def site(*data, **k):
    r = run(C.SITES, *data, **k)
    return [(x["site"], x["hour"], x["n"], x["linked"], x["other_form"], x["lost"]) for x in r]


link = put("wsprdaemon_link", time=AT, rx_sign="S1", tx_sign="T1", spot_id=5)
check("a WSPRnet decode WsprDaemon has no record of is lost", site(ws("T1", spot_id=5)), [(71, 12, 1, 0, 0, 1)])
check("a linked one isn't", site(ws("T1", spot_id=5), wd("T1"), link), [(71, 12, 1, 1, 0, 0)])
other = lambda *d, tx="K1A": site(ws(tx, spot_id=5), *d)
check("without a link, but another form of the callsign", other(wd("K1A/P")), [(71, 12, 1, 0, 1, 0)])
check("the same, the other way round", other(wd("K1A"), tx="VP2V/K1A"), [(71, 12, 1, 0, 1, 0)])
check("without a link, but another mode", other(wd("K1A", mode="FST4W-120")), [(71, 12, 1, 0, 1, 0)])
check("without a link, but a spot silver rejected", other(put("wsprdaemon_silver_rejects", time=AT, rx_sign="S1", tx_call="K1A")), [(71, 12, 1, 0, 1, 0)])
check("a record in the next cycle doesn't save it", other(wd("K1A", at="2025-07-09 12:12:00")), [(71, 12, 1, 0, 0, 1)])
check("nor one on another band", other(wd("K1A", band=105)), [(71, 12, 1, 0, 0, 1)])
check("nor one at another site", other(wd("K1A", rx="S2", rx_grid="IO91")), [(71, 12, 1, 0, 0, 1)])
check("a receiver that is no WsprDaemon site isn't counted", site(ws("T1", rx="R9", spot_id=5)), [])
check("a duplicate isn't counted", site(ws("T1", spot_id=5, in_reporting_view=0)), [])
check("a sealed sender isn't counted", site(ws("T1", spot_id=5), "INSERT INTO sealed_calls VALUES ('T1');"), [])
block = lambda a, b: C.exclusion.block_code(*C.splits.path_block(a, b))
check("nor a sealed path", site(ws("T1", spot_id=5), f"INSERT INTO sealed_blocks VALUES ({block('EM12', 'FN42')});"), [])
far = put("sealed_blocks", code=block("EM12", "JN58"))
check("a WsprDaemon spot on a sealed path saves nothing: the extract hasn't got it either", other(wd("K1A", rx_grid="JN58"), far), [(71, 12, 1, 0, 0, 1)])
check("linked or not", site(ws("T1", spot_id=5), wd("T1", rx_grid="JN58"), link, far), [(71, 12, 1, 0, 0, 1)])
k1 = put("wsprdaemon_link", time=AT, rx_sign="S1", tx_sign="K1A", spot_id=5)
check("a link whose own spot is on a sealed path isn't one", other(wd("K1A", rx_grid="JN58"), wd("K1A/P", rx_id="B"), k1, far), [(71, 12, 1, 0, 1, 0)])
check("the first ten minutes are kept apart", [x["early"] for x in run(C.SITES, ws("T1", at="2025-07-09 12:08:00"), ws("T1", at="2025-07-09 12:10:00"))], [0, 1])
check("the day after isn't read", site(ws("T1", at="2025-07-10 00:00:00")), [])

# ---- the planted check ----
names = [f"K{i}A" for i in range(30)]
lots = "".join(ws(t, spot_id=i, at=f"2024-02-15 12:{10 + 2 * (i // 2)}:00") + wd(t, at=f"2024-02-15 12:{10 + 2 * (i // 2)}:00") + put("wsprdaemon_link", time=f"2024-02-15 12:{10 + 2 * (i // 2)}:00", rx_sign="S1", tx_sign=t, spot_id=i) for i, t in enumerate(names))
lots += "".join(ws(t, rx="S2", spot_id=100 + i, rx_grid="IO91", at="2024-02-15 12:20:00") + wd(t, rx="S2", rx_grid="IO91", at="2024-02-15 12:20:00") for i, t in enumerate(names[:9]))
lots += ws("K9Z", spot_id=300, at="2024-02-15 12:04:00") + wd("K9Z/P", rx_id="A", at="2024-02-15 12:04:00")
frame = lambda q, **k: pd.DataFrame(run(q, lots, day="2024-02-15", **k)).assign(day="2024-02-15")
was, now = frame(C.SITES), frame(C.PLANTED, planted=71)
check("three of thirty are taken out of one site's hour, none of another's or of minutes 0-9", [sorted((x.site, x.early, x.linked, x.other_form, x.lost) for x in f.itertuples()) for f in (was, now)],
      [[(71, 0, 30, 0, 0), (71, 1, 0, 1, 0), (80, 0, 0, 9, 0)], [(71, 0, 27, 0, 3), (71, 1, 0, 1, 0), (80, 0, 0, 9, 0)]])
dev = pd.DataFrame(run(C.DEVICES, lots, day="2024-02-15")).assign(day="2024-02-15")
there = pd.DataFrame([("2024-02-15", 12, 71, 71, 107), ("2024-02-15", 12, 80, 80, 107)], columns=["day", "hour", "site", "device", "band"])
check("the site chosen: one receiver, the most linked", C.planted_site(was, dev, there), 71)
check("not one with two receivers", C.planted_site(was, pd.concat([dev, dev[dev.site == 71].assign(device=72)]), there), None)
check("nor one whose trials are another receiver's", C.planted_site(was, dev, there.assign(device=there.device + 1)), None)
holds = lambda b, a: C.planted_holds(C.duck(), b, a, dev, there, 71)
check("rule L catches it, and nothing else moved", holds(was, now), (True, {"site": 71, "hours_judged": 1, "caught": 1, "caught_without_it": 0, "decodes_taken_out": 3, "other_sites_unchanged": True}))
check("it fails if the hour isn't caught", holds(was, was)[0], False)
already = was.assign(lost=[3 if x.site == 71 and not x.early else 0 for x in was.itertuples()], linked=[27 if x.site == 71 and not x.early else x.linked for x in was.itertuples()])
check("or if it was caught without the planted loss", holds(already, already)[0], False)
moved = now.copy()
moved.loc[moved.site == 80, "lost"] = 1
check("or if another site's counts moved", holds(was, moved)[0], False)
check("or if no hour has 20", holds(was.assign(linked=was.linked.clip(upper=19)), now)[0], False)

# ---- read 1: by receiver, and generations ----
d = run(C.DEVICES, wd("T1"), wd("T2"), wd("T1", rx_id="B"), wd("T1", rx_id="C"))
check("decodes by receiver; one the registry hasn't is 0", sorted((x["device"], x["site"], x["n"]) for x in d), [(0, 71, 1), (71, 71, 2), (72, 71, 1)])
g = run(C.GENERATIONS, wd("T1"), wd("T2", decoder_generation="wd-3.2/wspr"), wd("T3", decoder_generation="unknown"), wd("T1", rx_id="B"), wd("T1", rx_id="B", mode="FST4W-120", decoder_generation="wd-3.1/fst4w"))
check("two generations in an hour are seen, and a side is apart", sorted((x["device"], x["side"], x["known"], x["without"]) for x in g), [(71, "wspr", 2, 1), (72, "fst4w", 1, 0), (72, "wspr", 1, 0)])
g = run(C.GENERATIONS, wd("T1"), wd("T2", decoder_generation="wd-3.1/mixed"))
check("a mixed one is no second generation of the side", sorted((x["side"], x["known"]) for x in g), [("mixed", 1), ("wspr", 1)])


# ---- read 1: the other direction ----
def up(*data):
    return sorted((x["listening"], x["n"], x["missing"]) for x in run(C.UPLOADS, *data))


check("WSPRnet has another decode from the site in the cycle, and not this one: missing, and listening", up(wd("T1"), ws("T2")), [(1, 1, 1)])
check("another decode under the name, from another square, isn't listening", up(wd("T1"), ws("T2", rx_grid="FN31")), [(0, 1, 1)])
check("WSPRnet has nothing from it in the cycle: missing, but the long record wouldn't count it", up(wd("T1"), ws("T2", at="2025-07-09 12:12:00")), [(0, 1, 1)])
check("WSPRnet has only this one", up(wd("T1"), ws("T1")), [(0, 1, 0)])
check("WSPRnet has it under another form", up(wd("K1A"), ws("K1A/P"), ws("T2")), [(1, 1, 0)])
check("WSPRnet has it on a sealed path only", up(wd("T1"), ws("T2"), ws("T1", rx_grid="JN58"), far), [(1, 1, 1)])
check("WSPRnet's was rejected", up(wd("T1"), ws("T2"), put("silver_rejects", timestamp=AT, rx_call="S1", tx_call="T1")), [(1, 1, 0)])
check("two receivers of a site are one decode", up(wd("T1"), wd("T1", rx_id="B"), ws("T2")), [(1, 1, 1)])
check("the links hold every spot, or don't", list(run(C.SAME, wd("T1"), wd("T2"), link)[0].values()), [2, 1, 1])
check("two links for one spot and none for the other", list(run(C.SAME, wd("T1"), wd("T2"), link, link)[0].values()), [2, 2, 1])
check("a sealed path's spot and link are in neither count", list(run(C.SAME, wd("T1", rx_grid="JN58"), link, far)[0].values()), [0, 0, 0])

# ---- read 2 ----
who = "INSERT INTO who VALUES ('T1', 1, 1, 0, 1), ('S1', 2, 2, 0, 2), ('R1', 3, 3, 0, 3), ('R2', 4, 3, 0, 4), ('SWL', 9, 9, 1, 9), ('VP2V/K1A', 5, 5, 0, 11), ('VP2V/K2D', 5, 6, 0, 12);"
r = run(C.RECEIVERS, who, ws("T1", spot_id=5, tx_code=7), wd("T1"), link, ws("T1", rx="R1", tx_code=7, spot_id=6, rx_grid="IO91"), wd("T1", rx="SWL"), ws("T1", rx="R2", mode="unknown", spot_id=8))
check("a linked decode and its spot are one receiver, a name that is nobody and an unknown mode are left out", sorted({(list(x.values())[7], list(x.values())[9]) for x in r}), [(2, "FN42"), (3, "IO91")])
multi = lambda **k: len(run(C.RECEIVERS, who, wd("T1", rx="R1"), ws("T1", rx="R1", receiver_multi_field=1, **k), put("sealed_blocks", code=block("EM12", "JN58"))))
check("a name of several fields is no receiver that hour, unless only a sealed path says so", (multi(), multi(rx_grid="JN58")), (0, 1))
v = run(C.RECEIVERS, who, ws("VP2V/K1A", rx="R1"), ws("VP2V/K2D", rx="R2"))
check("two senders behind one prefix stay two", sorted(list(x.values())[4] for x in v), [11, 12])
check("the query's columns are the record's", len(r[0]), len(C.ROW.names))

tmp = Path(tempfile.mkdtemp())
CY = int(dt.datetime(2025, 7, 9, 12, 10, tzinfo=dt.timezone.utc).timestamp())


def rows(*names):
    """A transmission of sender 1 (group 1, code 7): (name, group, square) decoded it."""
    return np.array([(CY, 107, 0, 0, 1, 1, c, n, g, q) for n, g, q in names for c in (7, 0)], C.ROW)


def four(names, me=2, group=2, rx="FN42", code=7, evidence=2, extra=None, sender="'EM12'"):
    duckdb.execute(f"COPY (SELECT TIMESTAMPTZ '{AT}+00' AS cycle, 50 AS rx_device, 107 AS band, 'main' AS segment, 'WSPR-2' AS mode, {code} AS tx_code, {sender}::VARCHAR AS tx_grid, '{rx}' AS rx_grid, 'decoded' AS state, {evidence} AS evidence_receivers) TO '{tmp}/t.parquet' (FORMAT parquet)")
    x = rows(*names)
    got = C.who_they_are(C.duck(), x if extra is None else np.concatenate([x, extra]), tmp / "t.parquet", [(50, me, group)])
    return [None if pd.isna(v) else bool(v) for v in got.iloc[0][["found", "same_count", "written", "no_sender", "stations", "squares"]]]


me, far, near = (2, 2, "FN42"), (3, 3, "IO91"), (4, 4, "JN58")
check("two others, elsewhere: two by every count", four([me, far, near]), [True] * 6)
check("one of the two is the sender's own station", four([me, far, (5, 1, "EM12")]), [True, True, True, False, False, False])
check("the two are one station", four([me, far, (4, 3, "IO91")]), [True, True, True, True, False, False])
check("one of them is at the trial's own station", four([me, far, (4, 2, "JN58")]), [True, True, True, True, False, True])
check("two stations in one square", four([me, far, (4, 4, "IO91")]), [True, True, True, True, True, False])
check("the trial's own name never counts, decoded or not", (four([me, far], evidence=1)[1:3], four([far, near])[1:3]), ([True, False], [True, True]))
check("the sender's square unknown: three others are enough, two can't be told, one is too few", [four(x, sender="NULL")[5] for x in ([me, far, near, (6, 6, "EM12")], [me, far, near], [me, far])], [True, None, False])
check("a transmission its code doesn't find is apart", four([me, far, near], code=8)[0], False)
twin = rows(far)
twin["tx"] = 99
check("and one whose code stands for two", four([me, far, near], extra=twin)[0], False)

# ---- read 3 ----
n = run(C.LEFT_OUT, ws("T1"), ws("T1", rx="R1", rx_grid="IO91"), ws("T1", rx="R2", rx_grid="JN58"), ws("T2"), ws("T3"), ws("T3", rx="R3"), put("sealed_calls", call="T9"), ws("T9"))
check("a decode is counted by the receivers outside its square", sorted((x["others"], x["decodes"]) for x in n), [(0, 3), (2, 3)])

# ---- read 4 ----
m = run(C.REJECTED, put("silver_rejects", timestamp=AT, rx_call="R1", tx_call="T1"), put("silver_rejects", timestamp=AT, rx_call="R1", tx_call="T9"), put("wsprdaemon_silver_rejects", time=AT, rx_sign="S1", tx_call="T1"), put("sealed_calls", call="T9"), a="2025-07-01", b="2025-08-01")
check("rejects by reason, sealed senders left out", sorted((x["source"], x["rule"], x["n"]) for x in m), [("silver_rejects", "RULE-1", 1), ("wsprdaemon_silver_rejects", "RULE-2", 1)])

# ---- the trial's conditions ----
by = {C.TRIAL[0]: [(1, 1000, 10), (2, 1000, 20), (3, 1000, 900), (4, 50, 50)], C.TRIAL[1]: [(1, 1000, 500)], C.TRIAL[2]: [(1, 1000, 0)]}
check("passes: the median of the sites with enough", (C.conditions([3, 3, 4], by)[0], C.conditions([3, 3, 4], by)[1]["median_site_lost_share"]), (True, 0.02))
check("too slow", C.conditions([4, 4, 5], by)[0], False)
check("a baseline over 2.5 %", C.conditions([1, 1, 1], {**by, C.TRIAL[0]: [(1, 1000, 26)]})[0], False)
check("no site with enough is not a pass", C.conditions([1, 1, 1], {**by, C.TRIAL[0]: [(4, 50, 0)]})[0], False)
pd.DataFrame([(71, 12, 0, "WSPR-2", 100, 5, "2025-07-09"), (71, 13, 0, "WSPR-2", 100, 90, "2025-07-09"), (71, 12, 0, "FST4W-120", 9, 9, "2025-07-09")], columns=["site", "hour", "early", "mode", "n", "lost", "day"]).pipe(lambda f: C.put(f, tmp / "s.parquet"))
check("only the hours with trials, and WSPR-2", C.shares(C.duck(), tmp / "s.parquet", tmp / "t.parquet", {50: 71}), [(71, 100, 5)])
at = lambda m, s=0: C.pause(dt.datetime(2027, 1, 2, 3, m, s, tzinfo=dt.timezone.utc))
check("no read starts from minute 12 to 25", (at(11), at(12), at(25, 30), at(26)), (0, 840, 30, 0))
check("two hours hold the slowest run allowed", (92 - 20) * 60 >= C.SLOWEST * len(C.READ1), True)


# ---- what stops a run ----
def refused(name, f, why):
    try:
        f()
        check(name, "went through", why)
    except R.Refused as e:
        check(name, why in str(e), True)


refused("the rest without a trial", lambda: C.rest(None, None, tmp, None, None), "no trial here that passed")
C.note(tmp / "trial.json", {"passed": False})
refused("the rest after one that failed", lambda: C.rest(None, None, tmp, None, None), "no trial here that passed")
(tmp / "x.json").write_text('{"made_by": "other"}')
refused("a day made by other queries", lambda: C.done(tmp / "x.json"), "other queries")
import subprocess  # noqa: E402
odd = ["A\tB", "A\\B", "A\nB", "A\rB", "A\0B", "\\N", "K1A/P", ""]
back = subprocess.run([*LOCAL, "--path", tempfile.mkdtemp(dir=tmp), "--input-format", "TSV", "--structure", "i UInt32, call String", "-q", "SELECT i, hex(call) FROM table ORDER BY i FORMAT TSV"], input=C.tsv(list(enumerate(odd))), capture_output=True, check=True).stdout.decode()
check("the server reads every damaged name back as it is", [bytes.fromhex(x.split("\t")[1]).decode() for x in back.splitlines()], odd)
check("an ordinary list is written as before", C.tsv([("K1A", 5), ("K1B/P", 6)]), b"K1A\t5\nK1B/P\t6")
from types import SimpleNamespace as NS  # noqa: E402
res = lambda rows: NS(result_rows=rows, column_names=["source", "n"], column_types=[NS(name="LowCardinality(String)"), NS(name="UInt64")])
for i, x in enumerate(([], [("a", 3)])):
    C.put(C.table(res(x)).assign(month="2008-03"), tmp / f"e{i}.parquet")
check("a month with nothing can be read beside one with something", duckdb.execute(f"SELECT * FROM read_parquet('{tmp}/e*.parquet')").fetchall(), [("a", 3, "2008-03")])
(tmp / "f.parquet").write_text("x")
C.note(tmp / "f.json", {}, [tmp / "f.parquet"])
check("a finished piece", bool(C.done(tmp / "f.json")), True)
(tmp / "f.parquet").write_text("y")
refused("whose file has changed", lambda: C.done(tmp / "f.json"), "changed")
(tmp / "in/read1").mkdir(parents=True)
(tmp / "in/read1/d.json").write_text("{}")
C.note(tmp / "in/trial.json", {"passed": True}, [tmp / "in/read1/d.json"])
check("a trial whose days are as they were", C.done(tmp / "in/trial.json")["passed"], True)
(tmp / "in/read1/d.json").unlink()
refused("one with a day gone", lambda: C.rest(None, None, tmp / "in", None, None), "is gone or has changed")
C.same_inputs(tmp / "in", "x", "s")
refused("another sealed list in the same folder", lambda: C.same_inputs(tmp / "in", "x", "t"), "another sealed list")
(tmp / "in/trial.json").unlink()
C.note(tmp / "in/trial.json", {"passed": True, "judged_by": "other"})
refused("the rest after a trial other code judged", lambda: C.rest(None, None, tmp / "in", None, None), "judged by other code")
(tmp / "in/trial.json").unlink()
refused("a folder without its trial", lambda: C.finished(tmp / "in"), "no trial here that passed")
(tmp / "in/sites-of-receivers.parquet").write_text("x")
C.note(tmp / "in/trial.json", {"passed": True, "judged_by": C.judged_by()}, [tmp / "in/sites-of-receivers.parquet"])
was, C.EARLY = C.EARLY, C.EARLY[:1] * 2
refused("a trial judged with other minutes left out", lambda: C.finished(tmp / "in"), "judged by other code")
C.EARLY = was
refused("tables rebuilt since", lambda: C.same_inputs(tmp / "in", "x", "s", {"silver": ["new", 1]}), "other tables")
refused("a folder with reads missing", lambda: C.finished(tmp / "in"), f"are missing, the first read1/{C.READ1[0]}")


class Server:
    query_retries = 0

    def query(self, *a, **k):
        return NS(result_rows=[])


reg = NS(device=[("S1", "A", "EM12", 71)])
cat = lambda uuid, n=5: NS(query=lambda *a, **k: NS(result_rows=[(t, uuid, 7) for t in C.READ_FROM[:n]]))
check("a rebuilt table isn't the same source", (C.source(cat("a"), reg) == C.source(cat("a"), reg), C.source(cat("a"), reg) == C.source(cat("b"), reg)), (True, False))
refused("a table gone", lambda: C.source(cat("a", 4), reg), "isn't there")
left, slept = [30, 30, 20, 0], []
C.pause, C.time.sleep = lambda now=None: left.pop(0) if left else 0, slept.append
g = C.Paced(Server(), C.RUN, dt.datetime.now(dt.timezone.utc) + dt.timedelta(hours=1), C.LIMITS, tmp / "stop")
g.query("SELECT 1")
g.query("SELECT 1")
check("every statement waits, and the wait isn't counted as reading", (slept, g.waited), ([5, 5], 30.0))
g.close()
check("nothing reaches the sealed period", max(C.READ1 + C.READ2 + C.READ3) < dt.date(2026, 6, 1), True)
check("names are compared as the trials do", [C.base(x) for x in ("k1a/5", "K1B-K1", "K1C_K0")], ["K1A", "K1B", "K1C"])
writes = [k for k, q in C.QUERIES.items() if any(w in q.upper().split() for w in ("INSERT", "CREATE", "DROP", "ALTER", "TRUNCATE"))]
check("no query writes", writes, [])

shutil.rmtree(tmp)
print(f"\n{bad} failures" if bad else "\nall pass")
sys.exit(bool(bad))
