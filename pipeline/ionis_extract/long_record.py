"""The long record: training rows for 2008-03-11 to 2025-11-15 from wspr.silver, in the shape V28 trains on.

    python -m ionis_extract.long_record size OUT          a day in 20, counted: the sampling rate for each year and band
    python -m ionis_extract.long_record build OUT [i/n]   every day, or the i-th of n parts; days already there are kept
    python -m ionis_extract.long_record solar OUT         solar.py's values for the same cycles
    python -m ionis_extract.long_record months OUT        joins the days and the solar values into one file a month
    python -m ionis_extract.long_record network OUT       stations, squares and decodes for each day and band, before sampling
    python -m ionis_extract.long_record several OUT E2    where a square counted as one receiver has two or more WsprDaemon devices
    python -m ionis_extract.long_record seal OUT          MANIFEST.json, and the SHA-256 of every file people are given

Tier A needs WsprDaemon's noise records to know who was listening, so it starts in 2023, near a solar maximum. Here
every year is built by one rule, 2023 to 2025 too: two rules for who was listening would differ in the share heard, and
the old years hold the solar minimums, so a model could take the difference for the Sun's. WSPRnet says who was listening: **a receiver counts on a band in a cycle if it decoded another transmitter there in that
same cycle**. Same cycle, not same hour: many stations change band every cycle.

One row is a (receiving square, transmitter, band, cycle), as in V28's sample:
- heard: a listening receiver of the square decoded it. snr: the best of them. receivers: how many were listening.
- At least two receivers outside the square decoded it, so it was on the air.
- Sampled by a hash of the key, at a rate for each year and band. The chance of a row being taken never depends on the
  outcome.
- noise is always empty: WSPRnet has none.
- frequency_hz: the median of the decodes from receivers outside the square, never the square's own, heard or not;
  frequency_spread: their highest less lowest. Empty where none of them has the frequency to the Hz.
- crowding: other transmitters decoded on the band in the cycle, the most at one of the square's listening receivers.

**Unknown is never "not heard".** If a listening receiver has any other record of the transmitter on that band in that
cycle, whether it heard it isn't known, and a square with no certain decode is left out. Such records are spots this build
doesn't count as decodes (a callsign from a hash that can collide, so silver gives it no code; a duplicate; another mode,
segment, square or form of the callsign), spots silver rejected, and WsprDaemon's own
spots, rejected ones too. Found 2027-01-02: under 1 %
of the "not heard" rows, mostly from 2021 on.

**What this can't show**: a receiver that decoded nobody on the band in the cycle makes no row, so a band closed to
everyone at a receiver is under-represented.

Mode: silver has it as unknown before 2020-10-09, when WSPRnet began to record it. FST4W first shipped in WSJT-X 2.3.0-rc1
on 2020-09-28, so unknown spots before that day are taken as WSPR-2 (`mode_assumed`); unknown ones from that day on are left out.

WSPR-2 starts on even minutes, so a spot of unknown or ambiguous mode at an odd minute isn't taken as one.

80 m has two places in the band 24 kHz apart, and 60 m two as well: a receiver on one can't hear the other, so they are
kept apart (`segment`). A spot there whose frequency is known only to the MHz is left out.

WSPRnet lost most of its spots in minutes 0 to 9 of each hour from 2023-10-16 to early May 2025. From 2023-10 to 2025-05
those minutes are left out, so a lost spot is never taken as not heard.

**Sealed stations and paths** are removed inside the query before anything is counted, by callsign identity
(exclusion.Sealed), and every file is checked again by station code. Nothing is written to ClickHouse.
"""

import datetime as dt
import hashlib
import json
import os
import sys
import time
from pathlib import Path

from .exclusion import BLOCK_SQL

FIRST, LAST, ASSUMED_BEFORE = dt.date(2008, 3, 11), dt.date(2025, 11, 15), "2020-09-28 00:00:00"
TRAINING_SPLIT = (dt.date(2020, 6, 1), dt.date(2025, 11, 15))      # only its end is checked: the registry check's evidence runs to it
REGISTRY, SEED = 2, 28
REGISTRY_CHECK = "322c482a5d45a54732f0f5fe39bf6f43c0f1c4d1f44c16965d72413aa36d4b20"
TARGET = 330_000                                                   # rows for a year and band
BANDS = range(102, 112)
FLOOR = 30 * 2**30                                                 # bytes the server must have available before each day
SETTINGS = {"readonly": 2, "max_memory_usage": 8_000_000_000, "max_threads": 6, "max_execution_time": 300, "priority": 10, "prefer_column_name_to_alias": 1}

CALLS = """SELECT DISTINCT c FROM (SELECT toString(tx_call) AS c FROM {db:Identifier}.silver WHERE timestamp >= toDateTime({d:Date}, 'UTC') AND timestamp < toDateTime({d:Date}, 'UTC') + INTERVAL 1 DAY
 UNION ALL SELECT toString(rx_call) FROM {db:Identifier}.silver WHERE timestamp >= toDateTime({d:Date}, 'UTC') AND timestamp < toDateTime({d:Date}, 'UTC') + INTERVAL 1 DAY)"""

# The callsigns a name can stand for, so that K1ABC and K1ABC/P are one station here, and VP2V/K1A is looked up under both parts.
PARTS = lambda c: f"arrayDistinct(arrayPushBack(arrayFilter(x -> length(x) >= 3 AND match(x, '[0-9]'), splitByChar('/', replaceAll(replaceAll(toString({c}), '<', ''), '>', ''))), toString({c})))"
RECORD = lambda cycle, band, rx, tx: f"arrayMap(x -> cityHash64(toUnixTimestamp({cycle}), toInt32({band}), toString({rx}), x), {PARTS(tx)})"
DAY = lambda t: f"{t} >= toDateTime({{d:Date}}, 'UTC') AND {t} < toDateTime({{d:Date}}, 'UTC') + INTERVAL 1 DAY"
OPEN = lambda tx, rx: f"toString({tx}) NOT IN (SELECT call FROM sealed_calls) AND toString({rx}) NOT IN (SELECT call FROM sealed_calls)"

# every: any record at all of a transmitter at a receiver, whatever became of it.
# d: the decodes that count. live: who was listening. t: the transmissions, with their decodes. p: each transmission at each listening receiver.
PAIRS = f"""
WITH every AS (
  SELECT arrayJoin({RECORD('cycle', 'band', 'rx_call', 'tx_call')}) AS k FROM {{db:Identifier}}.silver WHERE {DAY('timestamp')} AND {OPEN('tx_call', 'rx_call')}
  UNION ALL SELECT arrayJoin({RECORD('cycle', 'band', 'rx_call', 'tx_call')}) FROM {{db:Identifier}}.silver_rejects WHERE {DAY('timestamp')} AND {OPEN('tx_call', 'rx_call')}
  UNION ALL SELECT arrayJoin({RECORD('cycle', 'band', 'rx_sign', 'tx_call')}) FROM {{db:Identifier}}.wsprdaemon_silver WHERE {DAY('time')} AND {OPEN('tx_call', 'rx_sign')}
  UNION ALL SELECT arrayJoin({RECORD('cycle', 'band', 'rx_sign', 'tx_call')}) FROM {{db:Identifier}}.wsprdaemon_silver_rejects WHERE {DAY('time')} AND {OPEN('tx_call', 'rx_sign')}),
d AS (
  SELECT cycle, band, assumeNotNull(tx_code) AS tx, assumeNotNull(rx_code) AS rx, toString(tx_grid) AS tg, toString(rx_grid) AS rg, snr, power_dbm, mode = 'unknown' AS assumed, toString(tx_call) AS tc, toString(rx_call) AS rc, if(frequency_precision = 'Hz', ifNull(frequency_hz, 0), 0) AS hz,
    multiIf(band = 103 AND frequency_hz >= 3582000, 'eu', band = 104 AND frequency_hz >= 5327000, 'eu', 'main') AS segment
  FROM {{db:Identifier}}.silver
  WHERE timestamp >= toDateTime({{d:Date}}, 'UTC') AND timestamp < toDateTime({{d:Date}}, 'UTC') + INTERVAL 1 DAY AND band BETWEEN 102 AND 111 AND toMinute(timestamp, 'UTC') % 2 = 0
    AND (mode = 'WSPR-2' OR (mode = 'unknown' AND timestamp < toDateTime('{ASSUMED_BEFORE}', 'UTC')))
    AND NOT (timestamp >= toDateTime('2023-10-01 00:00:00', 'UTC') AND timestamp < toDateTime('2025-06-01 00:00:00', 'UTC') AND toMinute(timestamp, 'UTC') < 10)
    AND NOT (band IN (103, 104) AND (frequency_hz IS NULL OR frequency_precision = 'MHz'))
    AND in_reporting_view AND NOT placeholder_receiver AND NOT receiver_multi_field AND NOT rx_grid_from_tx AND tx_code IS NOT NULL AND rx_code IS NOT NULL
    AND toString(tx_call) NOT IN (SELECT call FROM sealed_calls) AND toString(rx_call) NOT IN (SELECT call FROM sealed_calls)
    AND {BLOCK_SQL('toString(tx_grid)', 'toString(rx_grid)')} NOT IN (SELECT code FROM sealed_blocks)),
live AS (SELECT cycle, band, segment, rx, any(rg) AS rg, any(rc) AS rc, uniqExact(tx) AS n FROM d GROUP BY cycle, band, segment, rx HAVING uniqExact(rg) = 1),
t AS (
  SELECT cycle, band, segment, tx, any(tg) AS tg, any(tc) AS tc, any(power_dbm) AS power, any(assumed) AS assumed, max(rate) AS rate, groupArray((rx, rg, snr, hz)) AS decodes
  FROM d INNER JOIN rates ON rates.band = d.band
  WHERE cityHash64(tx, band, cycle, 'transmission') % 1000000 < least(1, rate * {{spread:Float64}}) * 1000000
  GROUP BY cycle, band, segment, tx HAVING uniqExact(tg) = 1 AND uniqExact(power_dbm) = 1 AND uniqExact(rx) >= 2),
p AS (
  SELECT t.cycle AS cycle, t.band AS band, t.segment AS segment, t.tx AS tx, t.tg AS tg, t.power AS power, t.assumed AS assumed, live.rx AS rx, live.rg AS rg,
    arrayFilter(x -> x.1 = live.rx, t.decodes) AS mine, length(arrayDistinct(arrayMap(x -> x.1, arrayFilter(x -> x.2 != live.rg, t.decodes)))) AS outside,
    arrayMap(x -> x.4, arrayFilter(x -> x.2 != live.rg AND x.4 > 0, t.decodes)) AS hz, live.n - notEmpty(mine) AS others, empty(mine) AND arrayExists(x -> x IN (SELECT k FROM every), {RECORD('t.cycle', 't.band', 'live.rc', 't.tc')}) AS unknown
  FROM t INNER JOIN live ON live.cycle = t.cycle AND live.band = t.band AND live.segment = t.segment
  WHERE cityHash64(live.rg, t.tx, t.band, t.cycle, 'pair') % 1000000 < least(1, t.rate / least(1, t.rate * {{spread:Float64}})) * 1000000
    AND live.n > notEmpty(mine) AND outside >= 2
    AND {BLOCK_SQL('t.tg', 'live.rg')} NOT IN (SELECT code FROM sealed_blocks)),
r AS (
  SELECT cycle, rg AS rx_grid, tx AS tx_code, band, segment, any(tg) AS tx_grid, any(p.power) AS power, max(notEmpty(mine)) AS heard, count() AS receivers, any(p.outside) AS outside, any(p.assumed) AS mode_assumed,
    if(heard, toNullable(max(arrayMax(arrayMap(x -> x.3, arrayPushBack(mine, (0, '', toInt8(-128), 0)))))), NULL) AS snr, groupArray(rx) AS rx_codes,
    any(p.hz) AS f, if(empty(f), NULL, toUInt32(arrayReduce('quantileExactLow(0.5)', f))) AS frequency_hz, if(empty(f), NULL, toUInt32(arrayMax(f) - arrayMin(f))) AS frequency_spread, toUInt16(max(others)) AS crowding
  FROM p GROUP BY cycle, rx_grid, tx_code, band, segment HAVING heard OR NOT max(unknown))
"""

COUNT = PAIRS + "SELECT band, count() AS n, sum(heard) AS heard FROM r GROUP BY band ORDER BY band"

NETWORK = PAIRS[:PAIRS.index("live AS (SELECT")].rstrip().rstrip(",") + """
SELECT {d:Date} AS day, band, segment, uniqExact(rx) AS receivers, uniqExact(rg) AS rx_squares, uniqExact(tx) AS transmitters, uniqExact(cycle) AS cycles, count() AS decodes FROM d GROUP BY band, segment ORDER BY band, segment"""

ROWS = PAIRS + """SELECT cycle, rx_grid, tx_code, band, segment, tx_grid, power, heard = 1 AS heard, snr, outside, receivers, CAST(NULL, 'Nullable(Float32)') AS noise,
  ionis_geo_distance_km(tx_grid, rx_grid) AS km, ionis_geo_azimuth(tx_grid, rx_grid) AS azimuth, toFloat32(ionis_geo_vertex_lat(tx_grid, rx_grid)) AS vertex_lat, toFloat32(ionis_geo_mid_lat(tx_grid, rx_grid)) AS mid_lat,
  toFloat32(ionis_geo_mid_lon(tx_grid, rx_grid)) AS mid_lon, toFloat32(ionis_geo_sq_elevation(tx_grid, cycle)) AS tx_el, toFloat32(ionis_geo_sq_elevation(rx_grid, cycle)) AS rx_el,
  toFloat32(ionis_geo_mid_elevation(tx_grid, rx_grid, cycle)) AS mid_el, toFloat32(ionis_geo_mid_solar_hour(tx_grid, rx_grid, cycle)) AS mid_hour, mode_assumed, frequency_hz, frequency_spread, crowding, rx_codes
FROM r ORDER BY cycle, rx_grid, tx_code, band
SETTINGS output_format_parquet_compression_method = 'zstd', output_format_parquet_string_as_string = 1"""


def external(calls, blocks, rates):
    """The lists a query needs, sent with it: nothing is written on the server."""
    from clickhouse_connect.driver.external import ExternalData
    e = ExternalData(file_name="sealed_calls", data="\n".join(sorted(calls)).encode(), fmt="TSV", structure="call String")
    e.add_file(file_name="sealed_blocks", data="\n".join(map(str, sorted(blocks))).encode(), fmt="TSV", structure="code UInt16")
    e.add_file(file_name="rates", data="\n".join(f"{b}\t{r}" for b, r in sorted(rates.items())).encode(), fmt="TSV", structure="band Int32, rate Float64")
    return e


def sealed_rows(path, sealed, site_group):
    """Rows of a written file with a sealed transmitter, a sealed receiver, a station with no group, or a sealed path."""
    import duckdb

    from ionis_eval import splits

    from .exclusion import block_code
    con = duckdb.connect()
    try:
        tx = [x for (x,) in con.execute("SELECT DISTINCT tx_code FROM read_parquet(?)", [str(path)]).fetchall()]
        rx = [x for (x,) in con.execute("SELECT DISTINCT unnest(rx_codes) FROM read_parquet(?)", [str(path)]).fetchall()]
        pairs = con.execute("SELECT DISTINCT tx_grid, rx_grid FROM read_parquet(?)", [str(path)]).fetchall()
    finally:
        con.close()
    bad = [sum(site_group.get(int(x)) is None or site_group[int(x)] in sealed.groups for x in v) for v in (tx, rx)]
    return bad + [sum(block_code(*splits.path_block(a, b)) in sealed.blocks for a, b in pairs)]


class Source:
    """The server, the sealed set and the registry, opened once."""

    def __init__(self, db="wspr"):
        import clickhouse_connect

        from . import registry_effect, sealed_coverage
        from .exclusion import Sealed
        self.db = db
        self.c = clickhouse_connect.get_client(host=os.environ.get("CH_HOST", "localhost"), port=8123, send_receive_timeout=400, settings=SETTINGS, query_retries=0)
        self.site_group, _, _ = sealed_coverage.groups_from_registry(self.c, REGISTRY)
        names = {int(i): s for i, s in self.c.query("SELECT site_id, callsign FROM station.site WHERE registry_version = 2").result_rows}
        self.sealed = Sealed(os.environ["SEALED_SPEC"], self.site_group, names, SEED)
        self.effect = registry_effect.from_registry(self.c, os.environ["REGISTRY_CHECK"], REGISTRY_CHECK, REGISTRY)
        self.effect.check(self.c, self.sealed, TRAINING_SPLIT)

    def available(self):
        return self.c.query("SELECT value FROM system.asynchronous_metrics WHERE metric = 'OSMemoryAvailable'").result_rows[0][0]

    def lists(self, day, rates):
        free = self.available()
        if free < FLOOR:
            raise SystemExit(f"STOPPED before {day}: {free / 2**30:.0f} GiB available, under 30")
        calls = [x for (x,) in self.c.query(CALLS, parameters={"d": day, "db": self.db}).result_rows]
        return external([x for x in calls if self.sealed.call(x)], self.sealed.blocks, rates), bool(calls)

    def count(self, day, rates, spread):
        lists, any_rows = self.lists(day, rates)
        return self.c.query(COUNT, parameters={"d": day, "db": self.db, "spread": spread}, external_data=lists).result_rows if any_rows else []

    def write(self, day, rates, spread, path):
        """One day's file, or None for a day without spots. A file with a sealed row is deleted and the run ends."""
        import duckdb
        lists, any_rows = self.lists(day, rates)
        if not any_rows:
            return None
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(self.c.raw_query(ROWS, parameters={"d": day, "db": self.db, "spread": spread}, fmt="Parquet", external_data=lists))
        bad = sealed_rows(tmp, self.sealed, self.site_group)
        n, distinct, heard, holes = duckdb.execute("SELECT count(*), count(DISTINCT (cycle, rx_grid, tx_code, band, segment)), coalesce(avg(heard::INT), 0), count(*) FILTER (heard <> (snr IS NOT NULL) OR outside < 2 OR snr = -128) FROM read_parquet(?)", [str(tmp)]).fetchone()
        if any(bad) or n != distinct or holes:
            tmp.unlink()
            raise SystemExit(f"STOPPED: {day}: sealed or unknown transmitters, receivers, paths {bad}; {n - distinct} rows twice; {holes} rows that contradict themselves. The file is deleted")
        tmp.rename(path)
        return n, heard


def digest(b):
    return hashlib.sha256(b).hexdigest()


def days():
    return [FIRST + dt.timedelta(days=i) for i in range((LAST - FIRST).days + 1)]


def rates_from(counts, rate, step):
    """{year: {band: rate}} for about TARGET rows each, from {year: {band: rows}} counted at `rate` on a day in `step`."""
    out = {y: {b: min(1.0, round(TARGET / max(c.get(b, 0) * step / rate, 1), 7)) for b in BANDS} for y, c in counts.items()}
    return out


def main(what, out, part="0/1"):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True, mode=0o700)
    say = lambda *a: print(f"{dt.datetime.now(dt.UTC):%m-%d %H:%M:%S}", *a, flush=True)
    if what == "months":
        import duckdb
        c = duckdb.connect()
        c.execute("SET TimeZone = 'UTC'")
        c.execute("SET memory_limit = '8GB'")
        (out / "rows").mkdir(exist_ok=True)
        solar = str(out / "solar/solar/**/*.parquet")
        for m in sorted({p.stem[:7] for p in (out / "days").glob("*.parquet")}):
            f = out / "rows" / f"{m}.parquet"
            c.execute(f"COPY (SELECT r.* EXCLUDE (rx_codes), s.sfi_observed AS sfi, s.kp FROM read_parquet('{out}/days/{m}-*.parquet') r LEFT JOIN read_parquet('{solar}') s USING (cycle) ORDER BY cycle, rx_grid, tx_code, band) TO '{f}' (FORMAT parquet, COMPRESSION zstd)")
            say(m, *c.execute(f"SELECT count(*), round(avg(heard::INT), 4), count(*) FILTER (sfi IS NULL), count(*) FILTER (kp IS NULL) FROM '{f}'").fetchone())
        return
    if what == "several":      # `part` is the E2 extract's folder here. A receiver is a callsign in these rows, and a site may run several under one
        import duckdb
        c = duckdb.connect()
        c.execute("SET TimeZone = 'UTC'")
        c.execute("SET memory_limit = '24GB'")
        c.execute("CREATE TABLE several (cycle TIMESTAMPTZ, rx_grid VARCHAR, band INTEGER, segment VARCHAR)")
        for p in sorted(Path(part).glob("tier_a/tier_a/*/*/*.parquet")):
            day = out / "days" / p.name
            if p.stem >= "2023-01-16" and day.exists():
                c.execute(f"""INSERT INTO several SELECT DISTINCT b.cycle, b.rx_grid, b.band, b.segment FROM read_parquet('{day}') b
                    JOIN (SELECT cycle, rx_grid, band, segment FROM read_parquet('{p}') GROUP BY ALL HAVING count(DISTINCT rx_device) >= 2) a USING (cycle, rx_grid, band, segment) WHERE b.receivers = 1""")
        c.execute(f"COPY (SELECT * FROM several ORDER BY cycle, rx_grid, band, segment) TO '{out}/several-receivers.parquet' (FORMAT parquet, COMPRESSION zstd)")
        say(c.execute("SELECT count(*), count(DISTINCT rx_grid) FROM several").fetchone())
        return
    s = Source()
    if what == "solar":
        import duckdb

        from . import solar
        for first, last in solar._months(FIRST, LAST):
            f = solar.month_path(out / "solar", first)
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(s.c.raw_query(solar.QUERY, parameters={"day_from": first, "day_to": last}, fmt="Parquet"))
            n, sfi, kp = duckdb.execute("SELECT count(DISTINCT cycle), count(sfi_observed), count(kp) FROM read_parquet(?)", [str(f)]).fetchone()
            if n != ((last - first).days + 1) * 720:
                raise SystemExit(f"STOPPED: {f.name} has {n} cycles")
            if sfi < n or kp < n:
                say(f.stem, n - sfi, "cycles without SFI,", n - kp, "without Kp")
        say("solar finished")
        return
    if what == "size":
        step, rate, counts = 20, 0.002, {}
        for day in days()[step // 2::step]:
            t0, got = time.time(), s.count(day, dict.fromkeys(BANDS, 1.0 if day.year < 2012 else rate * 10 if day.year < 2016 else rate), 10.0)
            scale = 1.0 if day.year < 2012 else rate * 10 if day.year < 2016 else rate
            for b, n, _ in got:
                counts.setdefault(day.year, {}).setdefault(b, 0)
                counts[day.year][b] += n / scale
            say(day, sum(x[1] for x in got), "rows, heard", round(sum(x[2] for x in got) / max(sum(x[1] for x in got), 1), 4), f"{time.time() - t0:.1f} s")
        rates = rates_from(counts, 1.0, step)
        (out / "rates.json").write_text(json.dumps(rates, indent=1))
        return
    if what == "network":
        lines = ["day,band,segment,receivers,rx_squares,transmitters,cycles,decodes"]
        for day in days():
            lists, any_rows = s.lists(day, dict.fromkeys(BANDS, 1.0))
            if any_rows:
                lines += [",".join(map(str, x)) for x in s.c.query(NETWORK, parameters={"d": day, "db": s.db}, external_data=lists).result_rows]
            if day.day == 1:
                say(day)
        (out / "network.csv").write_text("\n".join(lines) + "\n")
        return
    rates = {int(y): {int(b): r for b, r in v.items()} for y, v in json.loads((out / "rates.json").read_text()).items()}
    if what == "seal":
        read = {t: s.c.query(f"SELECT count() FROM wspr.{t}").result_rows[0][0] for t in ("silver", "silver_rejects", "wsprdaemon_silver", "wsprdaemon_silver_rejects")}
        (out / "MANIFEST.json").write_text(json.dumps({"rules": __doc__, "contract": "ionis-devel planning/E2-V28-EXTRACT-CONTRACT.md", "data_spec": os.environ["DATA_SPEC"], "query_sha256": digest(ROWS.encode()), "silver_rows": read, "registry_version": REGISTRY,
            "solar": "solar.silver, latest value of each series when this was built (hindcast with final values)", "solar_rows": s.c.query("SELECT count() FROM solar.silver").result_rows[0][0],
            "rates": rates, "first": str(FIRST), "last": str(LAST), "sealed_spec_sha256": s.sealed.checksum, "registry_check": s.effect.sha256}, indent=1))
        rows = sorted((out / "rows").glob("*.parquet"))
        (out / "rows.sha256").write_text("".join(f"{digest(p.read_bytes())}  {p.name}\n" for p in rows))
        files = [out / x for x in ("MANIFEST.json", "network.csv", "rates.json", "rows.sha256")] + sorted((out / "solar").rglob("*.parquet"))
        (out / "files.sha256").write_text("".join(f"{digest(p.read_bytes())}  {p.relative_to(out)}\n" for p in files))
        say(len(rows), "months; rows.sha256", digest((out / "rows.sha256").read_bytes()))
        return
    (out / "days").mkdir(exist_ok=True)
    made_by, made = digest(json.dumps([ROWS, rates], sort_keys=True).encode()), out / "days/made-by.txt"   # days of two queries or two sets of rates are never mixed
    if not made.exists():
        if any((out / "days").glob("*.parquet")):
            raise SystemExit("STOPPED: there are days here and no record of what made them")
        made.write_text(made_by)
    if made.read_text() != made_by:
        raise SystemExit("STOPPED: the days here were made with another query or other rates. Use a new folder")
    i, n = map(int, part.split("/"))
    for day in days()[i::n]:
        f = out / "days" / f"{day}.parquet"
        if f.exists():
            continue
        t0 = time.time()
        got = s.write(day, rates[day.year], 10.0, f)
        say(day, "no spots" if got is None else f"{got[0]:,} rows, heard {got[1]:.4f}, {time.time() - t0:.1f} s")
    say("finished")


if __name__ == "__main__":
    main(*sys.argv[1:])
