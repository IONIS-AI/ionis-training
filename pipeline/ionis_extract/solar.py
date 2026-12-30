"""The solar inputs: one frozen row per 2-minute cycle, read from solar.silver (E2 contract, "Solar inputs and the
time policy").

**Hindcast with final values**, the policy for V28: every series is read at its latest version in solar.silver
(`is_latest`), never "as known at the time", which can't be reconstructed for the training period (the version
histories begin 2026-12-11/12). The manifest says so, per series. A withdrawn latest version is no value. Native
cadences are kept by reading, for each cycle, the value of the period that contains the cycle's start:

| column | series | rule |
|---|---|---|
| kp, ap | kp, ap (GFZ, 3-hourly) | the block containing the cycle |
| hp30, ap30 | hp30, ap30 (GFZ, half-hourly) | the block containing the cycle |
| sfi_observed, sfi_adjusted | DRAO 10.7 cm flux | the median of the cycle's UTC day's readings without a burst (RULE-2; with an even count, the mean of the middle two) |
| ssn | SIDC daily sunspot number | the cycle's UTC day |
| xrs_long, xrs_short | GOES X-ray (one satellite per minute, RULE-3) | the larger of the cycle's two minutes, so a flare isn't averaged away |
| speed, temperature, bt, bx_gsm, by_gsm, bz_gsm | solar wind | the mean of the cycle's two minutes, each minute from the NCEI archive where it has a value, else the real-time feed |
| density | solar wind | the NCEI archive only (solar.dscovr SOURCE-6): NULL after 2026-06-29 |

Gaps stay gaps: a cycle with no value for a series has NULL, never a neighbour's value. The Tier A and Tier B rows
carry `cycle`; a run joins them to this table on it, exactly, which gives each row the values the contract asks
the extract to join, without copying them onto every trial.
"""

import hashlib
from pathlib import Path

from . import guard, manifest, resume

QUERY = f"""
WITH
    toDateTime({{day_from:Date}}, 'UTC') AS t0, toDateTime({{day_to:Date}}, 'UTC') + INTERVAL 1 DAY AS t1,
    cycles AS (SELECT t0 + number * 120 AS cycle FROM numbers(toUInt64(dateDiff('second', t0, t1) / 120))),
    -- 3-hourly (kp, ap) and half-hourly (hp30, ap30) blocks start on their interval's boundary, so each cycle's
    -- block is found by its start, an exact join (checked: every block's start is on the boundary)
    blocks AS
    (
        SELECT toDateTime(observed_at, 'UTC') AS start,
               anyIf(value, series = 'kp') AS kp, anyIf(value, series = 'ap') AS ap,
               anyIf(value, series = 'hp30') AS hp30, anyIf(value, series = 'ap30') AS ap30
        FROM solar.silver
        WHERE is_latest AND NOT withdrawn AND series IN ('kp', 'ap', 'hp30', 'ap30')
          AND observed_at >= t0 - INTERVAL 3 HOUR AND observed_at < t1
        GROUP BY start
    ),
    daily AS
    (
        SELECT toDate(observed_at) AS day,
               quantileExactInclusiveIf(0.5)(value, series = 'sfi_observed' AND NOT burst) AS sfi_observed,
               quantileExactInclusiveIf(0.5)(value, series = 'sfi_adjusted' AND NOT burst) AS sfi_adjusted,
               anyIf(value, series = 'ssn') AS ssn
        FROM solar.silver
        WHERE is_latest AND NOT withdrawn AND series IN ('sfi_observed', 'sfi_adjusted', 'ssn')
          AND observed_at >= t0 AND observed_at < t1
        GROUP BY day
    ),
    -- one value per series and minute: the archive's where it has a value, else the real-time feed's (RULE-4/5),
    -- chosen minute by minute before the cycle's two minutes are combined; density from the archive only
    per_minute AS
    (
        SELECT series, toDateTime(observed_at, 'UTC') AS minute,
               if(series IN ('xrs_long', 'xrs_short'), any(value),
                  if(countIf(source = 'ncei-dscovr' AND value IS NOT NULL) > 0,
                     anyIf(value, source = 'ncei-dscovr' AND value IS NOT NULL),
                     if(series = 'density', NULL, anyIf(value, source != 'ncei-dscovr' AND value IS NOT NULL)))) AS value
        FROM solar.silver
        WHERE is_latest AND NOT withdrawn AND observed_at >= t0 AND observed_at < t1
          AND series IN ('xrs_long', 'xrs_short', 'speed', 'temperature', 'bt', 'bx_gsm', 'by_gsm', 'bz_gsm', 'density')
        GROUP BY series, minute
    ),
    minutes AS
    (
        SELECT toStartOfInterval(minute, INTERVAL 2 MINUTE) AS cycle,
               maxIf(value, series = 'xrs_long') AS xrs_long, maxIf(value, series = 'xrs_short') AS xrs_short,
               avgIf(value, series = 'speed') AS speed, avgIf(value, series = 'temperature') AS temperature,
               avgIf(value, series = 'bt') AS bt, avgIf(value, series = 'bx_gsm') AS bx_gsm,
               avgIf(value, series = 'by_gsm') AS by_gsm, avgIf(value, series = 'bz_gsm') AS bz_gsm,
               avgIf(value, series = 'density') AS density
        FROM per_minute
        GROUP BY cycle
    )
SELECT c.cycle AS cycle,
       k3.kp AS kp, k3.ap AS ap, h.hp30 AS hp30, h.ap30 AS ap30,
       d.sfi_observed, d.sfi_adjusted, d.ssn,
       m.xrs_long, m.xrs_short, m.speed, m.temperature, m.density, m.bt, m.bx_gsm, m.by_gsm, m.bz_gsm
FROM cycles AS c
LEFT JOIN (SELECT start, kp, ap FROM blocks WHERE kp IS NOT NULL OR ap IS NOT NULL) AS k3
    ON k3.start = toStartOfInterval(c.cycle, INTERVAL 3 HOUR)
LEFT JOIN (SELECT start, hp30, ap30 FROM blocks WHERE hp30 IS NOT NULL OR ap30 IS NOT NULL) AS h
    ON h.start = toStartOfInterval(c.cycle, INTERVAL 30 MINUTE)
LEFT JOIN daily AS d ON d.day = toDate(c.cycle)
LEFT JOIN minutes AS m ON m.cycle = c.cycle
ORDER BY cycle
SETTINGS join_use_nulls = 1, output_format_parquet_compression_method = 'zstd'
"""

QUERY_SHA256 = hashlib.sha256(QUERY.encode()).hexdigest()

# what the manifest records about each column: its series, sources and the policy it was read under
POLICY = "hindcast: latest version (is_latest) in the frozen solar.silver snapshot; withdrawn is no value"
COLUMNS = {
    "kp": ("kp", "gfz", "3-hourly block containing the cycle"),
    "ap": ("ap", "gfz", "3-hourly block containing the cycle"),
    "hp30": ("hp30", "gfz", "half-hourly block containing the cycle"),
    "ap30": ("ap30", "gfz", "half-hourly block containing the cycle"),
    "sfi_observed": ("sfi_observed", "drao", "median of the UTC day's readings without a burst"),
    "sfi_adjusted": ("sfi_adjusted", "drao", "median of the UTC day's readings without a burst"),
    "ssn": ("ssn", "sidc", "the UTC day"),
    "xrs_long": ("xrs_long", "goes (one satellite per minute)", "max of the cycle's two minutes"),
    "xrs_short": ("xrs_short", "goes (one satellite per minute)", "max of the cycle's two minutes"),
    "density": ("density", "ncei-dscovr only", "mean of the cycle's two minutes"),
    **{c: (c, "ncei-dscovr, else the real-time feed", "mean of the cycle's two minutes")
       for c in ("speed", "temperature", "bt", "bx_gsm", "by_gsm", "bz_gsm")},
}

# The snapshot: per series and source, the rows and a hash of every value read for the range (the 3 hours before
# it included, for the blocks), so any change to a value between the first read and the last is seen; the wind and
# X-ray minutes carry no version stamp, so counts and dates alone could miss a correction. The hash takes the row as
# one tuple: given separate arguments it is NULL for a row whose value is NULL, and the sum would skip that row
SNAPSHOT = """
SELECT series, source, count() AS rows,
       sum(cityHash64(tuple(observed_at, interval_s, value, burst, withdrawn, copy_order))) AS content
FROM solar.silver
WHERE is_latest AND observed_at >= toDateTime({day_from:Date}, 'UTC') - INTERVAL 3 HOUR
  AND observed_at < toDateTime({day_to:Date}, 'UTC') + INTERVAL 1 DAY
GROUP BY series, source ORDER BY series, source
"""


def month_path(root, first):
    return Path(root) / "solar" / f"{first:%Y}" / f"{first:%Y-%m}.parquet"


def _months(day_from, day_to):
    """(first, last) day of each calendar month the range touches, clipped to the range."""
    import datetime as dt
    out, d = [], day_from
    while d <= day_to:
        nxt = (d.replace(day=1) + dt.timedelta(days=32)).replace(day=1)
        out.append((d, min(day_to, nxt - dt.timedelta(days=1))))
        d = nxt
    return out


def _file_checks(path, first, last):
    import duckdb
    con = duckdb.connect()
    try:
        return con.execute("SELECT count(*), count(DISTINCT cycle), min(cycle), max(cycle) FROM read_parquet(?)",
                           [str(path)]).fetchone()
    finally:
        con.close()


def extract(client, root, day_from, day_to, spec_version, extra=None):
    """Freeze one row per 2-minute cycle from day_from to day_to (UTC, inclusive) into `root`.

    Each finished month is saved: the same call again picks up after the last one, and is refused if solar.silver or
    anything else it is built from has changed (resume.py). `client` is a guard.Guard, as for Tier A."""
    if day_from > day_to:
        raise ValueError("day_from is after day_to")
    guard.required(client)
    root = Path(root)

    def snap():
        return [{"series": r[0], "source": r[1], "rows": int(r[2]), "content": str(r[3])}
                for r in client.query(SNAPSHOT, parameters={"day_from": day_from, "day_to": day_to}).result_rows]
    with resume.Journal(root) as journal:
        snapshot, server = snap(), resume.server(client)
        done = journal.begin({"part": "solar", "run": client.run, "spec_version": spec_version, "range": [str(day_from), str(day_to)],
                              "query_sha256": QUERY_SHA256, "code_sha256": resume.code_sha256(), "extra": extra or {},
                              "server": server,
                              "inputs": {f"{x['series']} ({x['source']})": [x["rows"], x["content"]] for x in snapshot}},
                             [month_path(root, first) for first, _ in _months(day_from, day_to)])
        for first, last in _months(day_from, day_to):
            month = f"{first:%Y-%m}"
            if month in done:
                continue
            client.before(month, root)
            path = month_path(root, first)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".parquet.tmp")
            with client.raw_stream(QUERY, parameters={"day_from": first, "day_to": last}, fmt="Parquet") as stream, \
                    open(tmp, "wb") as f:
                for block in iter(lambda: stream.read(1 << 20), b""):
                    f.write(block)
            rows, distinct, lo, hi = _file_checks(tmp, first, last)
            want = ((last - first).days + 1) * 720
            if rows != want or distinct != rows:
                tmp.unlink()
                raise RuntimeError(f"{month}: {rows} rows ({distinct} distinct cycles), want one per cycle: {want}")
            # every month must come from one snapshot: solar.silver unchanged from the first read to this one
            if snap() != snapshot or resume.server(client) != server:
                tmp.unlink()
                raise RuntimeError(f"{month}: solar.silver changed while it was built (a rebuild or a load), so it is not kept")
            tmp.rename(path)
            journal.record(month, path, rows, {})
        if snap() != snapshot or resume.server(client) != server:
            raise RuntimeError("solar.silver changed during the extract (a rebuild or a load), so it is not frozen")
        files = journal.files()
        info = {"range": [str(day_from), str(day_to)], "policy": POLICY,
                "columns": {c: {"series": s, "source": src, "rule": rule} for c, (s, src, rule) in COLUMNS.items()},
                "snapshot": snapshot, "join": "Tier A and Tier B rows join on cycle (UTC, 2-minute), exactly"}
        clash = set(extra or {}) & set(info)
        if clash:
            raise ValueError(f"extra fields may not replace {sorted(clash)}")
        info.update(extra or {})
        return manifest.write(root, part="solar", spec_version=spec_version, silver={"solar.silver": sum(s["rows"] for s in snapshot)},
                              query_sha256=QUERY_SHA256, files=files, extra=info)
