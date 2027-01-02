"""Step 11's reads on the server (ionis-devel planning/V28-M2-COMPLETENESS-PLAN.md, section 6): what each record has of a decode that the other lacks.

    python -m ionis_m2.completeness_reads trial OUT ...   read 1 for three days and the planted check, then the three conditions; it always stops there
    python -m ionis_m2.completeness_reads rest  OUT ...   every read, only after a trial that passed; finished days are kept and not read again

Nothing is written on the server. Every statement goes through guard.Guard: its limits, the stop file, the hard end and the floors. What comes back is counts by registry code; names stay in this process.

**Read 1, a day at a time.** A WsprDaemon site also uploads to WSPRnet, so for one site and hour there are two lists of its decodes.
- `sites`: WSPRnet's decodes by the site: linked to a WsprDaemon spot, in WsprDaemon in another form, or **lost**: no record there of any form of the sender's callsign at that site, band and cycle, in any
  mode, rejected spots included.
- `devices`: WsprDaemon's decodes by receiver. `generations`: the decoder generations in each receiver's hour.
- `uploads`: the other direction. WsprDaemon's WSPR-2 decodes by site, and how many WSPRnet has no record of in any form, apart for the cycles in which the long record counts the site as listening: WSPRnet has
  another decode from it there, in the same square: the long record's receiver is a callsign in a square.
A band edge, and other software at the site under the same callsign, can't be told from a loss.

**Read 2** counts who the receivers behind each trial are, and keeps the counts. **Read 3** counts what the two-receiver rule leaves out of the long record. **Read 4** is the gap register and the rejects.
"""

import argparse
import datetime as dt
import hashlib
import inspect
import json
import os
import resource
import statistics
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from ionis_eval import grouping, splits
from ionis_extract import exclusion, guard, manifest
from ionis_extract import long_record as L

from . import receivers as R

RUN = "v28-step11"
GIB = 2**30
LIMITS = {"readonly": 2, "max_execution_time": 120, "max_memory_usage": 8_000_000_000, "max_threads": 8, "max_bytes_before_external_group_by": 2_000_000_000, "max_bytes_before_external_sort": 2_000_000_000,
          "max_bytes_before_external_join": 1_000_000_000, "prefer_column_name_to_alias": 1}
HOURS, SERVER_DISK = 2, 500 * GIB                                    # the hard end, and the server's free disk
FIRST, LAST = dt.date(2023, 1, 16), dt.date(2025, 11, 15)
TRIAL = (dt.date(2024, 2, 15), dt.date(2024, 11, 15), dt.date(2025, 7, 15))
SLOWEST, BASELINE, ENOUGH = 4.0, 0.025, 100                          # seconds a day; the median site's lost share on TRIAL[0]; decodes a site needs to have a share
NO_TRIALS = {dt.date(2024, 10, 15)}
EARLY = (dt.date(2023, 10, 1), dt.date(2025, 6, 1))                  # WSPRnet lost most of its minutes 0-9 from the first to the day before the second, as the long record has it
PARTS = ("sites", "devices", "generations", "uploads")

middle = lambda a, b: [dt.date(y, m, 15) for y in range(a.year, b.year + 1) for m in range(1, 13) if a <= dt.date(y, m, 15) <= b]
DAILY = [FIRST + dt.timedelta(days=i) for i in range((LAST - FIRST).days + 1)]
READ1 = middle(dt.date(2020, 6, 1), dt.date(2022, 12, 31)) + DAILY
READ2 = [d for d in middle(dt.date(2023, 2, 1), LAST) if d not in NO_TRIALS]
READ3 = middle(dt.date(2008, 4, 1), LAST)
assert (len(DAILY), len(READ1), len(READ2), len(READ3)) == (1035, 1066, 33, 212) and max(READ1 + READ2 + READ3) <= LAST < splits.SEALED_FROM.date()

# ---- the queries ----
T = "{db:Identifier}"
SITE = lambda c: f"toString({c}) IN (SELECT sign FROM devices)"
PATH = lambda tx, rx: f"{exclusion.BLOCK_SQL(f'toString({tx})', f'toString({rx})')} NOT IN (SELECT code FROM sealed_blocks)"
SEGMENT = "multiIf(band = 103 AND frequency_hz >= 3582000, 'eu', band = 104 AND frequency_hz >= 5327000, 'eu', 'main')"
HAM = "band BETWEEN 102 AND 111"
NUMBER = "(SELECT sign, min(device) AS site FROM devices GROUP BY sign)"     # a site's number is its lowest device code
# one decode of one station, as silver reports it
VIEW = f"in_reporting_view AND NOT placeholder_receiver AND NOT receiver_multi_field AND NOT (band IN (103, 104) AND (frequency_hz IS NULL OR frequency_precision = 'MHz')) AND {HAM}"
SAID = f"(mode = 'WSPR-2' OR (mode = 'unknown' AND timestamp < toDateTime('{L.ASSUMED_BEFORE}', 'UTC')))"

KEY = "cityHash64(time, toString(rx_sign), toString(rx_id), toString(tx_sign), wd_band)"
KEPT = f"FROM {T}.wsprdaemon_silver WHERE {L.DAY('time')} AND {L.OPEN('tx_call', 'rx_sign')} AND {PATH('tx_grid', 'rx_grid')}"

CALLS = "SELECT DISTINCT c FROM (" + " UNION ALL ".join(f"SELECT toString({c}) AS c FROM {T}.{t} WHERE {L.DAY(w)}" for t, w, r in (("silver", "timestamp", "rx_call"), ("silver_rejects", "timestamp", "rx_call"),
                                                        ("wsprdaemon_silver", "time", "rx_sign"), ("wsprdaemon_silver_rejects", "time", "rx_sign")) for c in ("tx_call", r)) + ")"

SITES = f"""
WITH every AS (
  SELECT arrayJoin({L.RECORD('cycle', 'band', 'rx_sign', 'tx_call')}) AS k FROM {T}.wsprdaemon_silver WHERE {L.DAY('time')} AND {L.OPEN('tx_call', 'rx_sign')} AND {PATH('tx_grid', 'rx_grid')}
  UNION ALL SELECT arrayJoin({L.RECORD('cycle', 'band', 'rx_sign', 'tx_call')}) FROM {T}.wsprdaemon_silver_rejects WHERE {L.DAY('time')} AND {L.OPEN('tx_call', 'rx_sign')}),
w AS (
  SELECT toString(rx_call) AS sign, band, {SEGMENT} AS segment, toString(mode) AS how, toHour(timestamp, 'UTC') AS hour, toMinute(timestamp, 'UTC') < 10 AS early,
    spot_id IN (SELECT assumeNotNull(spot_id) FROM {T}.wsprdaemon_link WHERE {L.DAY('time')} AND link = 'selected' AND {KEY} IN (SELECT {KEY} {KEPT})) AS linked,
    arrayExists(x -> x IN (SELECT k FROM every), {L.RECORD('cycle', 'band', 'rx_call', 'tx_call')}) AS recorded
  FROM {T}.silver WHERE {L.DAY('timestamp')} AND {VIEW} AND {SITE('rx_call')} AND {L.OPEN('tx_call', 'rx_call')} AND {PATH('tx_grid', 'rx_grid')})
SELECT n.site AS site, band, segment, how AS mode, hour, toUInt8(early) AS early, count() AS n, countIf(linked AND recorded) AS linked, countIf(NOT linked AND recorded) AS other_form, countIf(NOT recorded) AS lost
FROM w INNER JOIN {NUMBER} AS n ON n.sign = w.sign GROUP BY ALL ORDER BY ALL"""

# the planted check: the same query, with every tenth linked WSPR-2 decode of one site's hour, by time, band and name, taken out of WsprDaemon's record in all its forms
LINKED = f"spot_id IN (SELECT assumeNotNull(spot_id) FROM {T}.wsprdaemon_link WHERE {L.DAY('time')} AND link = 'selected' AND {KEY} IN (SELECT {KEY} {KEPT}))"
assert SITES.count(LINKED) == 1 and SITES.count("x IN (SELECT k FROM every)") == 1 and SITES.count("\nw AS (") == 1
PLANTED = SITES.replace("x IN (SELECT k FROM every)", "x IN (SELECT k FROM every WHERE k NOT IN (SELECT k FROM gone))").replace("\nw AS (", f"""
gone AS (SELECT arrayJoin({L.RECORD('cycle', 'band', 'rx_call', 'tx_call')}) AS k FROM (
  SELECT cycle, band, rx_call, tx_call, row_number() OVER (PARTITION BY toHour(timestamp, 'UTC') ORDER BY timestamp, band, tx_call, spot_id) AS place FROM {T}.silver
  WHERE {L.DAY('timestamp')} AND {VIEW} AND mode = 'WSPR-2' AND toMinute(timestamp, 'UTC') >= 10 AND toString(rx_call) IN (SELECT sign FROM {NUMBER} WHERE site = {{planted:UInt32}}) AND {L.OPEN('tx_call', 'rx_call')} AND {PATH('tx_grid', 'rx_grid')} AND {LINKED})
  WHERE place % 10 = 0),
w AS (""")

DEVICES = f"""
SELECT d.device AS device, n.site AS site, w.band AS band, toString(w.segment) AS segment, toString(w.mode) AS mode, toHour(w.time, 'UTC') AS hour, toUInt8(toMinute(w.time, 'UTC') < 10) AS early, count() AS n
FROM (SELECT * FROM {T}.wsprdaemon_silver WHERE {L.DAY('time')} AND {L.OPEN('tx_call', 'rx_sign')} AND {PATH('tx_grid', 'rx_grid')}) AS w
LEFT JOIN devices AS d ON d.sign = toString(w.rx_sign) AND d.rx = toString(w.rx_id) AND d.square = toString(w.rx_grid) LEFT JOIN {NUMBER} AS n ON n.sign = toString(w.rx_sign)
GROUP BY ALL ORDER BY ALL"""

GENERATIONS = f"""
SELECT d.device AS device, toHour(w.time, 'UTC') AS hour, if(g NOT IN ('', 'unknown'), splitByChar('/', g)[2], if(startsWith(toString(w.mode), 'WSPR'), 'wspr', 'fst4w')) AS side, uniqExactIf(g, g NOT IN ('', 'unknown')) AS known, countIf(g IN ('', 'unknown')) AS without, count() AS n
FROM (SELECT *, ifNull(toString(decoder_generation), '') AS g FROM {T}.wsprdaemon_silver WHERE {L.DAY('time')} AND {L.OPEN('tx_call', 'rx_sign')} AND {PATH('tx_grid', 'rx_grid')}) AS w
INNER JOIN devices AS d ON d.sign = toString(w.rx_sign) AND d.rx = toString(w.rx_id) AND d.square = toString(w.rx_grid) GROUP BY ALL ORDER BY ALL"""

UPLOADS = f"""
WITH every AS (
  SELECT arrayJoin({L.RECORD('cycle', 'band', 'rx_call', 'tx_call')}) AS k FROM {T}.silver WHERE {L.DAY('timestamp')} AND {SITE('rx_call')} AND {L.OPEN('tx_call', 'rx_call')} AND {PATH('tx_grid', 'rx_grid')}
  UNION ALL SELECT arrayJoin({L.RECORD('cycle', 'band', 'rx_call', 'tx_call')}) FROM {T}.silver_rejects WHERE {L.DAY('timestamp')} AND {SITE('rx_call')} AND {L.OPEN('tx_call', 'rx_call')}),
live AS (
  SELECT toString(rx_call) AS sign, toString(rx_grid) AS square, cycle, band, {SEGMENT} AS segment, groupUniqArray(toString(tx_call)) AS heard FROM {T}.silver
  WHERE {L.DAY('timestamp')} AND {VIEW} AND {SAID} AND toMinute(timestamp, 'UTC') % 2 = 0 AND NOT rx_grid_from_tx AND tx_code IS NOT NULL AND rx_code IS NOT NULL AND {SITE('rx_call')} AND {L.OPEN('tx_call', 'rx_call')} AND {PATH('tx_grid', 'rx_grid')}
  GROUP BY ALL),
w AS (
  SELECT DISTINCT toString(rx_sign) AS sign, toString(rx_grid) AS square, cycle, band, toString(segment) AS segment, toString(tx_call) AS tx FROM {T}.wsprdaemon_silver
  WHERE {L.DAY('time')} AND mode = 'WSPR-2' AND {HAM} AND {SITE('rx_sign')} AND {L.OPEN('tx_call', 'rx_sign')} AND {PATH('tx_grid', 'rx_grid')})
SELECT n.site AS site, w.band AS band, w.segment AS segment, toHour(w.cycle, 'UTC') AS hour, toUInt8(toMinute(w.cycle, 'UTC') < 10) AS early, toUInt8(length(arrayFilter(x -> x != w.tx, live.heard)) > 0) AS listening,
  count() AS n, countIf(NOT arrayExists(x -> x IN (SELECT k FROM every), {L.RECORD('w.cycle', 'w.band', 'w.sign', 'w.tx')})) AS missing
FROM w LEFT JOIN live ON live.sign = w.sign AND live.square = w.square AND live.cycle = w.cycle AND live.band = w.band AND live.segment = w.segment INNER JOIN {NUMBER} AS n ON n.sign = w.sign
GROUP BY ALL ORDER BY ALL"""

SAME = f"SELECT (SELECT count() {KEPT}) AS spots, l.1 AS links, l.2 AS linked_spots FROM (SELECT (count(), uniqExact({KEY})) AS l FROM {T}.wsprdaemon_link WHERE {L.DAY('time')} AND {KEY} IN (SELECT {KEY} {KEPT}))"

# read 2: each transmission's receivers, as wspr.opportunity counts them (its `attrs`), one line a receiver name; `who` gives each name its number, its station group and whether it is no station
ROW = np.dtype([("cycle", "<u4"), ("band", "<i4"), ("eu", "u1"), ("fst", "u1"), ("tx", "<u4"), ("tx_group", "<u4"), ("code", "<u4"), ("rx", "<u4"), ("rx_group", "<u4"), ("square", "S4")])
RECEIVERS = f"""
SELECT DISTINCT toUnixTimestamp(x.time), x.band, toUInt8(x.segment = 'eu'), toUInt8(x.how = 'FST4W-120'), a.whole, a.station, toUInt32(x.code), b.number, b.station, toFixedString(x.square, 4)
FROM (
  SELECT if(l.linked, l.tx, s.tx) AS tx, if(l.linked, l.time, s.time) AS time, if(l.linked, l.band, s.band) AS band, if(l.linked, l.segment, s.segment) AS segment, if(l.linked, l.how, s.how) AS how, s.rx AS rx, s.square AS square, s.code AS code
  FROM (SELECT spot_id, toString(tx_call) AS tx, timestamp AS time, band, {SEGMENT} AS segment, toString(mode) AS how, toString(rx_call) AS rx, toString(rx_grid) AS square, ifNull(tx_code, 0) AS code, frequency_precision = 'MHz' AND band IN (103, 104) AS vague
        FROM {T}.silver WHERE {L.DAY('timestamp')} AND in_reporting_view AND NOT placeholder_receiver AND NOT receiver_multi_field AND {L.OPEN('tx_call', 'rx_call')} AND {PATH('tx_grid', 'rx_grid')}) AS s
  LEFT JOIN (SELECT assumeNotNull(k.spot_id) AS spot_id, true AS linked, w.time AS time, toString(w.tx_call) AS tx, w.band AS band, toString(w.segment) AS segment, toString(w.mode) AS how
        FROM (SELECT * FROM {T}.wsprdaemon_link WHERE {L.DAY('time')} AND link = 'selected') AS k
        INNER JOIN (SELECT time, rx_sign, rx_id, tx_sign, wd_band, tx_call, band, segment, mode FROM {T}.wsprdaemon_silver WHERE {L.DAY('time')} AND {L.OPEN('tx_call', 'rx_sign')} AND {PATH('tx_grid', 'rx_grid')}) AS w USING (time, rx_sign, rx_id, tx_sign, wd_band)) AS l ON s.spot_id = l.spot_id
  WHERE l.linked OR NOT s.vague
  UNION ALL
  SELECT toString(tx_call), time, band, toString(segment), toString(mode), toString(rx_sign), toString(rx_grid), 0 FROM {T}.wsprdaemon_silver
  WHERE {L.DAY('time')} AND {L.OPEN('tx_call', 'rx_sign')} AND {PATH('tx_grid', 'rx_grid')} AND (toString(rx_sign), toStartOfHour(time)) NOT IN
    (SELECT toString(rx_call), toStartOfHour(timestamp) FROM {T}.silver WHERE receiver_multi_field AND {L.DAY('timestamp')} AND {L.OPEN('tx_call', 'rx_call')} AND {PATH('tx_grid', 'rx_grid')})) AS x
INNER JOIN who AS a ON a.call = x.tx INNER JOIN who AS b ON b.call = x.rx
WHERE x.how IN ('WSPR-2', 'FST4W-120') AND {HAM} AND toMinute(x.time, 'UTC') % 2 = 0 AND NOT b.nobody
SETTINGS join_use_nulls = 0"""

KM = "multiIf(km < 500, 0, km < 1500, 500, km < 3000, 1500, km < 6000, 3000, km < 10000, 6000, 10000)"
LEFT_OUT = L.PAIRS[:L.PAIRS.index("live AS (SELECT")].rstrip().rstrip(",") + f""",
t AS (SELECT cycle, band, segment, tx, groupUniqArray((rx, rg, tg)) AS by FROM d GROUP BY ALL)
SELECT band, toHour(cycle, 'UTC') AS hour, {KM} AS km_from, least(others, 2) AS others, count() AS decodes
FROM (SELECT cycle, band, arrayJoin(by) AS me, length(arrayDistinct(arrayMap(x -> x.1, arrayFilter(x -> x.2 != me.2, by)))) AS others, ionis_geo_distance_km(toFixedString(me.3, 4), toFixedString(me.2, 4)) AS km FROM t)
GROUP BY ALL ORDER BY ALL"""

GAPS = "SELECT toString(feed), substream, toUnixTimestamp(start), toUnixTimestamp(least(end, toDateTime({last:Date}, 'UTC') + INTERVAL 1 DAY)), toString(state), reason FROM data_mgmt.gap_register WHERE build_id = {b:UInt32} AND feed IN ('wspr', 'wsprdaemon_spots', 'wsprdaemon_noise') AND start < toDateTime({last:Date}, 'UTC') + INTERVAL 1 DAY ORDER BY feed, substream, start"
IN_MONTH = lambda t: f"{t} >= toDateTime({{a:Date}}, 'UTC') AND {t} < toDateTime({{b:Date}}, 'UTC')"
REJECTS = (("silver_rejects", "timestamp", "rx_call"), ("wsprdaemon_silver_rejects", "time", "rx_sign"))
REJECT_CALLS = "SELECT DISTINCT c FROM (" + " UNION ALL ".join(f"SELECT toString({c}) AS c FROM {T}.{t} WHERE {IN_MONTH(w)}" for t, w, r in REJECTS for c in ("tx_call", r)) + ")"
REJECTED = " UNION ALL ".join(f"SELECT '{t}' AS source, toString(rule) AS rule, toString(defect) AS defect, band, count() AS n FROM {T}.{t} WHERE {IN_MONTH(w)} AND {L.OPEN('tx_call', r)} GROUP BY ALL" for t, w, r in REJECTS)
QUERIES = {"calls": CALLS, "sites": SITES, "planted": PLANTED, "devices": DEVICES, "generations": GENERATIONS, "uploads": UPLOADS, "same": SAME, "receivers": RECEIVERS, "left_out": LEFT_OUT, "gaps": GAPS, "reject_calls": REJECT_CALLS, "rejected": REJECTED}


# ---- names ----
NOBODY = {"N0CALL", "NOCALL", "AB1CDE", "SWL", "TEST", "AUTO", "KIWISDR", "SDRNXZ", "SWLNXZ", "NA00SDR", "NA001SWL", "NA001SDR", "NA02SDR"}


def base(call):
    """A receiver's name as wspr.opportunity compares it: upper case, cut at the first '/', '_' or '-'."""
    return call.upper().replace("_", "/").replace("-", "/").split("/")[0]


class Registry:
    """Which names are sealed, each name's station group by the frozen map, and the receivers' codes. The sealed file is deleted once read."""

    def __init__(self, client, spec, out, sealed_sha):
        try:
            _, group, calls, square = R.registry(client, out)
            self.sealed = exclusion.Sealed(str(spec), group, calls, 28)
        finally:
            R.forget(spec)
        if self.sealed.checksum != sealed_sha:
            raise R.Refused("not the sealed list the extract was built with")
        rows = R.devices(client)
        self.device = [(s, r, square[site], int(d)) for d, site, s, r in rows if not (self.sealed.call(s) or self.sealed.call(calls[site]))]
        self.bases, self.wholes, self.groups = {}, {}, {}

    def group(self, call):
        """One number for a name's station group. A name that is no callsign is its own."""
        try:
            ids = sorted(grouping.identities(call))
        except ValueError:
            ids = []
        return self.groups.setdefault(next((self.sealed.identity_group[i] for i in ids if i in self.sealed.identity_group), ids[0] if ids else f"?{call}"), len(self.groups) + 1)

    def whole(self, call):
        """A sender's number, by its whole name: VP2V/K1A and VP2V/K2D are two, though a receiver's name is cut at the slash."""
        return self.wholes.setdefault(call, len(self.wholes) + 1)

    def number(self, call):
        return self.bases.setdefault(base(call), len(self.bases) + 1)


TSV = str.maketrans({"\\": "\\\\", "\t": "\\t", "\n": "\\n", "\r": "\\r", "\0": "\\0"})


def tsv(rows):
    """Rows as the server reads them back. A damaged name can hold a tab, a line end or a backslash: each goes out as ClickHouse's TSV writes it."""
    return "\n".join("\t".join(str(x).translate(TSV) for x in r) for r in rows).encode()


def lists(reg, calls, who=False):
    """What goes with a day's queries: the sealed names seen that day, the sealed paths, the receivers, and for read 2 every name's numbers."""
    from clickhouse_connect.driver.external import ExternalData
    e = ExternalData(file_name="sealed_calls", data=tsv([(c,) for c in sorted(calls) if reg.sealed.call(c)]), fmt="TSV", structure="call String")
    e.add_file(file_name="sealed_blocks", data=tsv([(b,) for b in sorted(reg.sealed.blocks)]), fmt="TSV", structure="code UInt16")
    e.add_file(file_name="devices", data=tsv(reg.device), fmt="TSV", structure="sign String, rx String, square String, device UInt32")
    if who:
        e.add_file(file_name="who", data=tsv([(c, reg.number(c), reg.group(c), int(c.upper().replace("_", "-").split("-")[0] in NOBODY), reg.whole(c)) for c in sorted(calls) if c and not reg.sealed.call(c)]), fmt="TSV",
                   structure="call String, number UInt32, station UInt32, nobody UInt8, whole UInt32")
    return e


def made_from(extract, sha):
    """The extract's manifest, if it is the one named."""
    m = json.loads((Path(extract) / manifest.MANIFEST).read_bytes())
    if hashlib.sha256(manifest.canonical(m)).hexdigest() != sha:
        raise R.Refused("not the extract named")
    return m


READ_FROM = ("silver", "silver_rejects", "wsprdaemon_link", "wsprdaemon_silver", "wsprdaemon_silver_rejects")


def source(client, reg):
    """What the server's tables are now: each one's identity, which a rebuild changes, and its rows; and the receivers' registry. A look at the catalogue: no table is read."""
    got = {n: [str(u), int(k)] for n, u, k in client.query("SELECT name, uuid, total_rows FROM system.tables WHERE database = 'wspr' AND name IN {names:Array(String)}", parameters={"names": list(READ_FROM)}).result_rows}
    if set(got) != set(READ_FROM):
        raise R.Refused("a table to read isn't there")
    return {**got, "receivers": hashlib.sha256(repr(sorted(map(tuple, reg.device))).encode()).hexdigest()}


def same_inputs(out, extract, sealed, tables=None):
    """A folder holds the reads of one set of queries, one extract, one sealed list and one state of the server's tables."""
    now, f = {"queries": MADE_BY, "extract": extract, "sealed": sealed, "tables": tables}, Path(out) / "inputs.json"
    if not f.exists():
        if any((Path(out) / "read1").glob("*")):
            raise R.Refused("reads here, and no record of what made them")
        f.write_text(json.dumps(now))
    if json.loads(f.read_text()) != now:
        raise R.Refused("the reads here are of other queries, another extract, another sealed list or other tables. Use a new folder")


# ---- the reads ----
class Paced(guard.Guard):
    """Every statement, not only a day's first, waits out the server's other work."""
    waited = 0.0

    def _settings(self, sql, given):
        if s := pause():
            print(f"waiting {s} s: the server's other work", flush=True)
            while (left := pause()) and not self.stop_file.exists():
                time.sleep(min(left, 5))
            self.waited += s
        return super()._settings(sql, given)


def table(r):
    """A result with its columns' types, so that an empty one still has them."""
    f = pd.DataFrame(r.result_rows, columns=r.column_names)
    return f.astype({c: "float64" if "Float" in t.name else "int64" if "Int" in t.name else "string" for c, t in zip(r.column_names, r.column_types)})


def put(frame, path):
    """Written whole or not at all."""
    part = Path(f"{path}.part")
    db = duckdb.connect()
    db.register("f", frame.astype({c: "string" for c in frame.columns if frame[c].dtype == object}))
    db.execute(f"COPY f TO '{part}' (FORMAT parquet, COMPRESSION zstd)")
    db.close()
    os.replace(part, path)


def note(path, what, files=()):
    """Written last. It holds its files' hashes, so a piece is finished only while they are there and unchanged."""
    part = Path(f"{path}.part")
    part.write_text(json.dumps({"made_by": MADE_BY, **what, "files": {os.path.relpath(f, path.parent): manifest.sha256_file(f) for f in files}}))
    os.replace(part, path)


def done(path):
    """The note of a finished piece, or None. One made by other queries is refused, never mixed in."""
    if not path.exists():
        return None
    n = json.loads(path.read_text())
    if n["made_by"] != MADE_BY:
        raise R.Refused(f"{path.name}: made by other queries. Use a new folder")
    for f, h in n.get("files", {}).items():
        if not (path.parent / f).exists() or manifest.sha256_file(path.parent / f) != h:
            raise R.Refused(f"{path.name}: {f} is gone or has changed")
    return n


def reject_months():
    a = dt.date(2008, 3, 1)
    while a <= LAST:
        yield a
        a = (a + dt.timedelta(days=32)).replace(day=1)


def finished(out):
    """{kind of read: its files}, each one a note vouches for. Refuses a folder in which any read is missing, unfinished or changed; a file no note names is never read."""
    want = [*(f"read1/{d}" for d in READ1), *(f"read2/{d}" for d in READ2), *(f"read3/{d}" for d in READ3), "read4/gaps", *(f"read4/rejects-{a:%Y-%m}" for a in reject_months())]
    t = done(Path(out) / "trial.json")                                 # its note holds the hash of the receivers' sites too
    if not t or not t["passed"] or "sites-of-receivers.parquet" not in t["files"]:
        raise R.Refused("no trial here that passed")
    if t.get("judged_by") != judged_by():
        raise R.Refused("the trial was judged by other code. Run it again")
    lack, got = [], {}
    for w in want:
        n, where = done(Path(out) / f"{w}.json"), (Path(out) / w).parent
        name = w.split("/")[1]
        kinds = {k: f"{name}.{k}.parquet" for k in PARTS} if w.startswith("read1/") else {"gaps" if name == "gaps" else "rejects" if "rejects" in name else w[:5]: f"{name}.parquet"}
        if not n or set(n["files"]) != set(kinds.values()):
            lack.append(w)
        for k, f in kinds.items():
            got.setdefault(k, []).append(str(where / f))
    if lack:
        raise R.Refused(f"{len(lack)} reads of {len(want)} are missing, the first {lack[0]}")
    return got


def pause(now=None):
    """Seconds to wait before a read may start: none from minute 12 to 25, so with 120 s a query none runs in minutes 15 to 25, which other work on the server uses. The waiting counts against the hard end:
    two hours hold at least 92 minutes of reading, which 1,066 days at SLOWEST and 20 minutes of other reads fit."""
    now = now or dt.datetime.now(dt.timezone.utc)
    return (26 - now.minute) * 60 - now.second if 12 <= now.minute <= 25 else 0


def before(client, what, out):
    client.before(what, out)


def calls_of(client, day, db):
    return [c for (c,) in client.query(CALLS, parameters={"d": day, "db": db}).result_rows]


def read1(client, reg, day, out, db="wspr"):
    """One day of read 1. Returns its seconds, or None if it was done before."""
    end = out / "read1" / f"{day}.json"
    if done(end):
        return None
    before(client, str(day), out)
    began, p = time.monotonic() - client.waited, {"d": day, "db": db}
    with_it = lists(reg, calls_of(client, day, db))
    spots, links, held = client.query(SAME, parameters=p, external_data=with_it).result_rows[0]
    if not spots == links == held:
        raise R.Refused(f"{day}: {spots:,} WsprDaemon spots, {links:,} links, of {held:,} of them")
    got = {k: table(client.query(QUERIES[k], parameters=p, external_data=with_it)) for k in PARTS}
    for k, f in got.items():
        put(f.assign(day=str(day)), out / "read1" / f"{day}.{k}.parquet")
    s = time.monotonic() - client.waited - began                      # the waiting isn't reading
    note(end, {"seconds": round(s, 2), "rows": {k: len(f) for k, f in got.items()}, "spots": int(spots)}, [out / "read1" / f"{day}.{k}.parquet" for k in PARTS])
    return s


def tier_a_day(root, sha, day):
    """The extract's file for a day, proved against its manifest."""
    m = made_from(root, sha)
    f = [f for f in m["files"] if f["path"].endswith(f"/{day}.parquet")]
    if len(f) != 1 or manifest.sha256_file(Path(root) / f[0]["path"]) != f[0]["sha256"]:
        raise R.Refused(f"{day}: not the file the manifest records")
    return Path(root) / f[0]["path"]


def duck():
    db = duckdb.connect()
    db.execute("SET temp_directory = ''; SET memory_limit = '32GB'; SET threads = 12; SET TimeZone = 'UTC'")
    return db


def usable(day="day"):
    return f"NOT (early = 1 AND {day}::DATE >= DATE '{EARLY[0]}' AND {day}::DATE < DATE '{EARLY[1]}')"


def shares(db, sites, trials, device_site):
    """[(site, WSPRnet decodes, lost)] in the hours in which the extract has trials at the site, WSPR-2 only. `sites`: the read's file. `trials`: the extract's."""
    db.register("device_site", pd.DataFrame(sorted(device_site.items()), columns=["device", "site"]))
    return db.execute(f"""SELECT s.site, sum(s.n)::BIGINT, sum(s.lost)::BIGINT FROM read_parquet(?) s
        JOIN (SELECT DISTINCT site, hour(cycle) AS hour FROM read_parquet(?) t JOIN device_site d ON d.device = t.rx_device WHERE t.mode = 'WSPR-2' AND t.band BETWEEN 102 AND 111) h ON h.site = s.site AND h.hour = s.hour
        WHERE s.mode = 'WSPR-2' AND {usable('s.day')} GROUP BY s.site ORDER BY s.site""", [str(sites), str(trials)]).fetchall()


def conditions(seconds, by_day):
    """What the plan asks of the three days. `by_day`: {day: [(site, decodes, lost)]}. Returns (passed, the report)."""
    share = {str(d): sorted(l / n for _, n, l in v if n >= ENOUGH) for d, v in by_day.items()}
    first = share[str(TRIAL[0])]
    report = {"seconds_a_day": round(statistics.mean(seconds), 2), "slowest_allowed": SLOWEST, "baseline_day": str(TRIAL[0]), "median_site_lost_share": round(statistics.median(first), 5) if first else None, "most_allowed": BASELINE,
              "days": {d: {"sites_with_a_share": len(v), "median": round(statistics.median(v), 5) if v else None, "sites_over_5_percent": sum(x > 0.05 for x in v), "decodes": sum(n for _, n, _ in by_day[dt.date.fromisoformat(d)]),
                           "lost": sum(l for _, _, l in by_day[dt.date.fromisoformat(d)])} for d, v in share.items()}}
    report["time_passes"], report["baseline_passes"] = report["seconds_a_day"] <= SLOWEST, bool(first) and statistics.median(first) <= BASELINE
    return report["time_passes"] and report["baseline_passes"], report


def planted_site(sites, devices, present):
    """The site with one receiver that day and the most linked WSPR-2 decodes outside minutes 0-9, of those with trials, or None."""
    d = pd.concat([devices[devices["mode"] == "WSPR-2"][["site", "device"]], present[["site", "device"]]]).groupby("site").device.agg(["nunique", "min"])      # those with decodes and those with trials, together
    alone = set(d.index[(d["nunique"] == 1) & (d["min"] > 0)]) & set(present.site)
    n = sites[sites.site.isin(alone) & (sites["mode"] == "WSPR-2") & (sites.early == 0)].groupby("site").linked.sum()
    return int(n.sort_index().idxmax()) if len(n) and n.max() > 0 else None


def planted_holds(db, was, now, devices, present, site):
    """Whether rule L catches every hour of the site with trials and 20 linked decodes or more outside minutes 0-9, and no other site's counts moved. At least one of those hours must be one it didn't catch before,
    or the check shows nothing. `was`, `now`: the `sites` read without and with the planted loss."""
    from . import completeness
    key = ["site", "band", "segment", "mode", "hour", "early"]
    rest = lambda f: f[f.site != site].sort_values(key).reset_index(drop=True)[[*key, "n", "linked", "other_form", "lost"]]
    same = rest(was).astype(str).equals(rest(now).astype(str))
    f = was[(was.site == site) & (was["mode"] == "WSPR-2") & (was.early == 0)].groupby("hour").linked.sum()
    hours = sorted(set(f.index[f >= 20].astype(int)) & set(present[present.site == site].hour.astype(int)))

    def caught(sites):
        r = completeness.rule_l(db, sites, devices, present)
        return {int(h) for h in r.hour[(r.site == site) & (r.reason == 1)]}
    before, after = caught(was), caught(now)
    lost = lambda s: int(s[(s.site == site) & (s["mode"] == "WSPR-2")].lost.sum())
    return bool(same and set(hours) <= after and set(hours) - before and lost(now) > lost(was)), {"site": site, "hours_judged": len(hours), "caught": len(set(hours) & after), "caught_without_it": len(set(hours) & before), "decodes_taken_out": lost(now) - lost(was), "other_sites_unchanged": same}


def planted(client, reg, out, extract, sha, where, db_name="wspr"):
    """The planted check on the baseline day. Returns (held, the report)."""
    day, db, read = TRIAL[0], duck(), lambda k: db.execute("SELECT * FROM read_parquet(?)", [str(out / "read1" / f"{TRIAL[0]}.{k}.parquet")]).df()
    db.register("site_of", pd.DataFrame(sorted(where.items()), columns=["device", "site"]))
    present = db.execute(f"SELECT DISTINCT '{day}' AS day, hour(cycle)::INTEGER AS hour, site, device, band FROM read_parquet(?) t JOIN site_of ON device = rx_device WHERE mode = 'WSPR-2' AND band BETWEEN 102 AND 111", [str(tier_a_day(extract, sha, day))]).df()
    was, devices = read("sites"), read("devices")
    site = planted_site(was, devices, present)
    if site is None:
        return False, {"site": None}
    before(client, "the planted check", out)
    now = table(client.query(PLANTED, parameters={"d": day, "db": db_name, "planted": site}, external_data=lists(reg, calls_of(client, day, db_name)))).assign(day=str(day))
    return planted_holds(db, was, now, devices, present, site)


def site_numbers(reg):
    low = {}
    for s, _, _, d in reg.device:
        low[s] = min(d, low.get(s, d))
    return {d: low[s] for s, _, _, d in reg.device}


def trial(client, reg, out, extract, sha):
    put(pd.DataFrame(sorted(site_numbers(reg).items()), columns=["device", "site"]), out / "sites-of-receivers.parquet")      # every receiver, those with no spot on any day too
    for day in TRIAL:
        read1(client, reg, day, out)
    seconds, where, db = [done(out / "read1" / f"{d}.json")["seconds"] for d in TRIAL], site_numbers(reg), duck()
    by_day = {d: shares(db, out / "read1" / f"{d}.sites.parquet", tier_a_day(extract, sha, d), where) for d in TRIAL}
    passed, report = conditions(seconds, by_day)
    report["planted_check_holds"], report["planted_check"] = planted(client, reg, out, extract, sha, where)
    passed = passed and report["planted_check_holds"]
    note(out / "trial.json", {"passed": passed, "judged_by": judged_by(), **report, "by_site": {str(d): v for d, v in by_day.items()}},
         [out / "sites-of-receivers.parquet", *(out / "read1" / f"{d}{x}" for d in TRIAL for x in (".json", *(f".{k}.parquet" for k in PARTS)))])      # a trial day changed or gone since means a new trial
    print(json.dumps(report, indent=1), "\nthe trial passes: the rest waits for the checker" if passed else "\nSTOPPED by the trial: nothing else is read", flush=True)
    return passed


# ---- read 2: who the receivers are ----
def stream(client, sql, **k):
    s, left, kept = client.raw_stream(sql, fmt="RowBinary", **k), b"", []
    try:
        while True:
            more = s.read(ROW.itemsize << 18)
            data = left + more
            n = len(data) // ROW.itemsize * ROW.itemsize
            left = data[n:]
            if n:
                kept.append(np.frombuffer(data[:n], ROW))
            if not more:
                break
    finally:
        s.close()
    if left:
        raise R.Refused("part of a row arrived")
    return np.concatenate(kept) if kept else np.zeros(0, ROW)


def who_they_are(db, rows, trials, target):
    """Counts of WSPR-2 trials by band, state and how many receivers stand behind each, counted four ways. `rows`: ROW records. `trials`: a day of the extract. `target`: [(device, its name's number, its group)].

    written: names other than the trial's own, as the extract counts them. no_sender: less those of the sender's own station. stations: station groups, less the sender's and the trial's own.
    squares: 4-character squares, less the sender's and the trial's own: the lower limit of how many places there are; empty where the sender's square isn't known and it would decide. A trial whose transmission can't be found by its code, or stands for two, is counted apart."""
    db.register("rows0", pd.DataFrame({n: rows[n].astype(str) if n == "square" else rows[n] for n in ROW.names}))
    db.register("target", pd.DataFrame(target, columns=["device", "me", "my_group"]))
    db.execute("CREATE OR REPLACE TEMP TABLE e AS SELECT * FROM rows0 WHERE fst = 0")
    db.execute("""CREATE OR REPLACE TEMP TABLE one AS SELECT cycle, band, eu, tx, any_value(tx_group) AS tx_group, max(code) AS code, list(DISTINCT rx) AS names, list(DISTINCT rx) FILTER (rx_group != tx_group) AS away,
        list(DISTINCT rx_group) FILTER (rx_group != tx_group) AS stations, list(DISTINCT square) AS squares FROM e GROUP BY ALL HAVING count(DISTINCT code) FILTER (code > 0) = 1""")
    db.execute("CREATE OR REPLACE TEMP TABLE only_one AS SELECT * FROM one QUALIFY count(*) OVER (PARTITION BY cycle, band, eu, code) = 1")
    less = lambda l, *x: f"len(coalesce({l}, [])) - " + " - ".join(f"(CASE WHEN list_contains(coalesce({l}, []), {v}) THEN 1 ELSE 0 END)" for v in x)
    return db.execute(f"""SELECT t.band, t.state::VARCHAR AS state, o.code IS NOT NULL AS found, t.evidence_receivers >= 2 AS extract_says_two, coalesce(({less('o.names', 'g.me')}) = t.evidence_receivers, false) AS same_count,
          coalesce(({less('o.names', 'g.me')}) >= 2, false) AS written, coalesce(({less('o.away', 'g.me')}) >= 2, false) AS no_sender, coalesce(({less('o.stations', 'g.my_group')}) >= 2, false) AS stations,
          CASE WHEN o.code IS NULL THEN false WHEN t.tx_grid IS NOT NULL THEN len(list_filter(coalesce(o.squares, []), lambda x: x != t.rx_grid AND x != t.tx_grid)) >= 2
               WHEN len(list_filter(coalesce(o.squares, []), lambda x: x != t.rx_grid)) = 2 THEN NULL ELSE len(list_filter(coalesce(o.squares, []), lambda x: x != t.rx_grid)) > 2 END AS squares, count(*)::BIGINT AS n
        FROM read_parquet(?) t JOIN target g ON g.device = t.rx_device
        LEFT JOIN only_one o ON o.cycle = epoch(t.cycle)::BIGINT AND o.band = t.band AND o.eu = (t.segment = 'eu')::INT AND o.code = t.tx_code
        WHERE t.mode = 'WSPR-2' AND t.band BETWEEN 102 AND 111 GROUP BY ALL ORDER BY ALL""", [str(trials)]).df()


def read2(client, reg, day, out, extract, sha, db="wspr"):
    end = out / "read2" / f"{day}.json"
    if done(end):
        return
    trials = tier_a_day(extract, sha, day)
    before(client, f"read 2, {day}", out)
    rows = stream(client, RECEIVERS, parameters={"d": day, "db": db}, external_data=lists(reg, calls_of(client, day, db), who=True))
    got = who_they_are(duck(), rows, trials, [(d, reg.number(s), reg.group(s)) for s, _, _, d in reg.device])
    found = got[got.found]
    agree = found[found.same_count].n.sum() / max(found.n.sum(), 1)
    if len(got) and agree < 0.99:
        raise R.Refused(f"{day}: only {agree:.2%} of the trials have the number of receivers the extract gives")
    put(got.assign(day=str(day)), out / "read2" / f"{day}.parquet")
    note(end, {"names": len(rows), "agree": round(float(agree), 6)}, [out / "read2" / f"{day}.parquet"])


def read3(client, reg, day, out, db="wspr"):
    end = out / "read3" / f"{day}.json"
    if done(end):
        return
    before(client, f"read 3, {day}", out)
    got = table(client.query(LEFT_OUT, parameters={"d": day, "db": db}, external_data=lists(reg, calls_of(client, day, db))))
    put(got.assign(day=str(day)), out / "read3" / f"{day}.parquet")
    note(end, {"rows": len(got)}, [out / "read3" / f"{day}.parquet"])


def read4(client, reg, out, build, db="wspr"):
    (out / "read4").mkdir(exist_ok=True)
    if not done(out / "read4" / "gaps.json"):
        before(client, "the gap register", out)
        got = pd.DataFrame(client.query(GAPS, parameters={"b": build, "last": LAST}).result_rows, columns=["feed", "substream", "start", "end", "state", "reason"])
        put(got, out / "read4" / "gaps.parquet")
        note(out / "read4" / "gaps.json", {"rows": len(got), "build": build}, [out / "read4" / "gaps.parquet"])
    for a in reject_months():
        after = (a + dt.timedelta(days=32)).replace(day=1)
        end = out / "read4" / f"rejects-{a:%Y-%m}.json"
        if not done(end):
            before(client, f"the rejects of {a:%Y-%m}", out)
            p = {"a": a, "b": min(after, LAST + dt.timedelta(days=1)), "db": db}
            calls = [c for (c,) in client.query(REJECT_CALLS, parameters=p).result_rows]
            got = table(client.query(REJECTED, parameters=p, external_data=lists(reg, calls)))
            put(got.assign(month=f"{a:%Y-%m}"), out / "read4" / f"rejects-{a:%Y-%m}.parquet")
            note(end, {"rows": len(got)}, [out / "read4" / f"rejects-{a:%Y-%m}.parquet"])


def rest(client, reg, out, extract, sha):
    t = done(out / "trial.json")
    if not t or not t["passed"]:
        raise R.Refused("no trial here that passed")
    if t.get("judged_by") != judged_by():
        raise R.Refused("the trial was judged by other code. Run it again")
    build = set(made_from(extract, sha)["inputs"]["gap_build_per_year"].values())
    if len(build) != 1:
        raise R.Refused(f"the extract was built from {len(build)} gap registers")
    for i, day in enumerate(READ1):
        s = read1(client, reg, day, out)
        if s is not None and i % 30 == 0:
            print(f"read 1, {day}: {s:.1f} s", flush=True)
    for day in READ2:
        read2(client, reg, day, out, extract, sha)
    print("read 2 done", flush=True)
    for day in READ3:
        read3(client, reg, day, out)
    print("read 3 done", flush=True)
    read4(client, reg, out, build.pop())
    print("every read done", flush=True)


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("step", choices=["trial", "rest"])
    a.add_argument("out", type=Path)
    for x in ("--host", "--extract", "--extract-sha256", "--sealed", "--stop-file"):
        a.add_argument(x, required=True)
    a.add_argument("--port", type=int, default=8123)
    a = a.parse_args(argv)
    try:
        import clickhouse_connect
        if 5 <= (m := dt.datetime.now(dt.timezone.utc).minute) <= 25:         # before anything is sent: opening the client asks the server too, and the registry's reads need room before minute 10
            raise R.Refused(f"minute {m}: start from minute 26 to 4 of the hour")
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        for d in (a.out, a.out / "read1", a.out / "read2", a.out / "read3"):
            d.mkdir(mode=0o700, parents=True, exist_ok=True)
        end = dt.datetime.now(dt.timezone.utc) + dt.timedelta(hours=HOURS)
        client = Paced(clickhouse_connect.get_client(host=a.host, port=a.port, connect_timeout=10, send_receive_timeout=180), RUN, end, LIMITS, a.stop_file, server_disk_floor=SERVER_DISK, local_disk_floor=10 * GIB)
        try:
            m = made_from(a.extract, a.extract_sha256)
            reg = Registry(client, a.sealed, a.out, m["sealed_exclusions"]["spec_sha256"])
            same = lambda: same_inputs(a.out, a.extract_sha256, reg.sealed.checksum, source(client, reg))
            same()
            trial(client, reg, a.out, a.extract, a.extract_sha256) if a.step == "trial" else rest(client, reg, a.out, a.extract, a.extract_sha256)
            same()                                                     # nothing was rebuilt while it ran
        finally:
            client.close()
    except Exception as e:
        raise SystemExit(R.told(e)) from None
    finally:
        R.forget(a.sealed)


def code_of(*parts):
    return hashlib.sha256("\n".join(inspect.getsource(p) for p in parts).encode()).hexdigest()


def judged_by():
    """The code that decides whether a trial passes: an approval holds only for the code that gave it."""
    from . import completeness
    return code_of(conditions, shares, usable, planted_site, planted_holds, planted, tier_a_day, completeness.rule_l) + f" {EARLY} {SLOWEST} {BASELINE} {ENOUGH} {completeness.SHARE} {completeness.FEW} {completeness.ON_BAND} {completeness.SIBLING}"


# what the saved reads depend on: the queries, and the code that turns their rows into files
MADE_BY = hashlib.sha256((json.dumps(QUERIES, sort_keys=True) + code_of(base, Registry, lists, table, put, calls_of, read1, site_numbers, stream, who_they_are, read2, read3, read4) + repr((sorted(NOBODY), ROW.descr))).encode()).hexdigest()


if __name__ == "__main__":
    main()
