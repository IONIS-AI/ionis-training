"""Tier A: one row per trial, a transmitter x a listening WsprDaemon receiver x band x 2-minute cycle (E2 contract).

The trials are silver's own: `wspr.opportunity` (ionis-core scripts/silver/wspr.opportunity/opportunity.sql) run
per UTC day inside its split, with the gap-register build that day's silver year was built against, joined to
`wspr.receiver_health` (the DC4 inputs and both noise measures) run with the same split. Both queries are read
from an ionis-core checkout, never copied, and the manifest records that checkout's commit and each query's
SHA-256.

What this part adds, as the contract says:
- **frequency, the same way for every trial, heard or not**: the median `frequency_hz` of the other receivers'
  decodes of the same transmission (transmitter, time, band, segment, mode; the target receiver's own excluded,
  by the name rule opportunity uses), with their spread and count, read from WSPRnet's spots (to the Hz) and
  WsprDaemon's own, one per receiver. Decodes known only to the MHz carry no frequency. With none, frequency is NULL: the trial is kept, scored on its band, and counted.
- **geometry for every trial**, heard or not, from the `ionis_geo_` functions on the two squares (never an inner
  join on wspr.path_geometry, which would drop unheard paths); a trial whose transmitter square is unknown keeps
  NULL geometry, and opportunity already makes it unknown for scoring.
- **no outcome in the covariates**: receiver_health's ±24 h decode count includes the trial's own decode, so the
  receiver's own spots of the transmission are subtracted (a decode and a miss then count alike); crowding
  already excludes them (opportunity RULE-4) and the dt window ends before the cycle.
- callsigns are dropped: the receiver is its device code, the transmitter its station code. `trial_key` (a hash
  of the trial's natural key, callsigns included) and the other receivers' frequencies are written only so the
  file can be checked, then removed: the frozen file holds neither.

The written file is checked: no trial twice (a join that multiplied rows would repeat a key), every state one of
the three, and a decoded trial always has an SNR while no other does.

Not here yet: the solar join and the upstream exclusion of sealed stations and paths, both their own parts. Until
the second lands, this part is for testing only: it builds trials from all receivers.
"""

import hashlib
import subprocess
from pathlib import Path

from . import manifest

OPPORTUNITY = "scripts/silver/wspr.opportunity/opportunity.sql"
HEALTH = "scripts/silver/wspr.receiver_health/receiver_health.sql"
DATABASES = {"wd_db": "wspr", "ev_db": "wspr", "silver_db": "wspr", "link_db": "wspr",
             "station_db": "station", "dm_db": "data_mgmt"}


def _strip_settings(sql):
    """The query without its final SETTINGS line, so it can stand as a subquery; the settings it needs are
    applied once to the whole query below (opportunity's join semantics depend on them)."""
    body = sql.rstrip().rstrip(";")
    i = body.rfind("\nSETTINGS ")
    if i < 0:
        return body, ""
    return body[:i], body[i + 1:]


def load_queries(core_dir):
    """(opportunity, health, provenance): both queries from an ionis-core checkout, and what to record about them."""
    core_dir = Path(core_dir)
    texts = {name: (core_dir / rel).read_text() for name, rel in (("opportunity", OPPORTUNITY), ("health", HEALTH))}
    commit = subprocess.run(["git", "-C", str(core_dir), "rev-parse", "HEAD"], capture_output=True, text=True,
                            check=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(core_dir), "status", "--porcelain", "--", OPPORTUNITY, HEALTH],
                           capture_output=True, text=True, check=True).stdout.strip()
    if dirty:
        raise ValueError(f"the silver queries in {core_dir} have uncommitted changes: extract from a clean checkout")
    prov = {"ionis_core_commit": commit,
            "queries": {OPPORTUNITY: hashlib.sha256(texts["opportunity"].encode()).hexdigest(),
                        HEALTH: hashlib.sha256(texts["health"].encode()).hexdigest()}}
    return texts["opportunity"], texts["health"], prov


BASE = "upper(replaceRegexpOne(o.rx_sign, '[/_-].*$', ''))"   # the target's name by opportunity's rule (RULE-1)

# Every decode of each transmission that day, one frequency per receiver name: WSPRnet's (to the Hz, segment by
# the frequency rule) and WsprDaemon's own (its segment), so a receiver that reports only through WsprDaemon counts
FREQUENCIES = """
    SELECT tx_call, time, band, segment, mode, groupArray((rx, freq)) AS fr
    FROM
    (
        SELECT tx_call, time, band, segment, mode, rx, min(freq) AS freq
        FROM
        (
            SELECT toString(tx_call) AS tx_call, timestamp AS time, band,
                   multiIf(band = 103 AND frequency_hz >= 3582000, 'eu', band = 104 AND frequency_hz >= 5327000, 'eu',
                           'main') AS segment,
                   toString(mode) AS mode, upper(replaceRegexpOne(toString(rx_call), '[/_-].*$', '')) AS rx,
                   assumeNotNull(frequency_hz) AS freq
            FROM {silver_db:Identifier}.silver
            WHERE timestamp >= toDateTime({day_from:Date}, 'UTC')
              AND timestamp < toDateTime({day_to:Date}, 'UTC') + INTERVAL 1 DAY
              AND frequency_precision = 'Hz' AND frequency_hz IS NOT NULL AND mode IN ('WSPR-2', 'FST4W-120')
              AND in_reporting_view AND NOT placeholder_receiver AND NOT receiver_multi_field
            UNION ALL
            SELECT toString(tx_call), time, band, toString(segment), toString(mode),
                   upper(replaceRegexpOne(toString(rx_sign), '[/_-].*$', '')), frequency_hz
            FROM {wd_db:Identifier}.wsprdaemon_silver
            WHERE time >= toDateTime({day_from:Date}, 'UTC') AND time < toDateTime({day_to:Date}, 'UTC') + INTERVAL 1 DAY
              AND mode IN ('WSPR-2', 'FST4W-120') AND frequency_hz > 0
        )
        GROUP BY tx_call, time, band, segment, mode, rx
    )
    GROUP BY tx_call, time, band, segment, mode
"""

# The median of every receiver's frequency for the transmission (a receiver that didn't decode it is the 95 %
# case: the others are all of them), and, for each receiver that did, the median of the rest. Same answer as
# filtering each trial's array, as two scalar lookups instead of copying an array onto every trial.
FREQ_ALL = f"""
    SELECT tx_call, time, band, segment, mode, arraySort(arrayMap(x -> x.2, fr)) AS s,
           s[intDiv(length(s) + 1, 2)] AS median_hz, s[-1] - s[1] AS spread_hz, toUInt16(length(s)) AS n
    FROM ({FREQUENCIES})
"""
FREQ_EXCL = f"""
    SELECT tx_call, time, band, segment, mode, rx,
           arraySort(arrayMap(x -> x.2, arrayFilter(x -> x.1 != rx, fr))) AS s,
           if(empty(s), NULL, toNullable(s[intDiv(length(s) + 1, 2)])) AS median_hz,
           if(empty(s), NULL, toNullable(s[-1] - s[1])) AS spread_hz, toUInt16(length(s)) AS n
    FROM ({FREQUENCIES}) ARRAY JOIN arrayMap(x -> x.1, fr) AS rx
"""

# The receiver's own WsprDaemon spots of each transmission: receiver_health's decodes_24h counts every spot of the
# device (rx_sign, rx_id at its square), the trial's own decode included, so E2 subtracts these from it
OWN = """
    SELECT toString(rx_sign) AS rx_sign, toString(rx_id) AS rx_id, toString(ifNull(rx_grid, '')) AS sq,
           toString(tx_call) AS tx_call, time, band, toString(segment) AS segment, toString(mode) AS mode,
           toUInt32(count()) AS n
    FROM {wd_db:Identifier}.wsprdaemon_silver
    WHERE time >= toDateTime({day_from:Date}, 'UTC') AND time < toDateTime({day_to:Date}, 'UTC') + INTERVAL 1 DAY
    GROUP BY rx_sign, rx_id, sq, tx_call, time, band, segment, mode
"""

# The same spots whatever square they report, as opportunity matches a decode (by the receiver's names, RULE-2): the
# check that a decode and a miss line up uses this; the subtraction above keeps health's square
OWN_ANY = """
    SELECT toString(rx_sign) AS rx_sign, toString(rx_id) AS rx_id, toString(tx_call) AS tx_call, time, band,
           toString(segment) AS segment, toString(mode) AS mode, toUInt32(count()) AS n
    FROM {wd_db:Identifier}.wsprdaemon_silver
    WHERE time >= toDateTime({day_from:Date}, 'UTC') AND time < toDateTime({day_to:Date}, 'UTC') + INTERVAL 1 DAY
    GROUP BY rx_sign, rx_id, tx_call, time, band, segment, mode
"""


# geometry from the squares, for heard and unheard trials alike; NULL when a square is unknown
def _geo(fn, *args):
    cond = " AND ".join(f"{a} IS NOT NULL" for a in args)
    call = f"{fn}(" + ", ".join(f"assumeNotNull({a})" for a in args)
    return call, cond


def build_query(opportunity_sql, health_sql, where=None):
    """The day's Tier A query. `where`, if given, is a condition on the trials (o.*) that drops pairs before they are
    written: the sealed paths' candidate pairs, for a training extract (exclusion.py)."""
    opp, opp_settings = _strip_settings(opportunity_sql)
    hl, _ = _strip_settings(health_sql)
    if "join_use_nulls = 0" not in opp_settings:
        raise ValueError(f"opportunity.sql's settings changed ({opp_settings!r}): review before extracting")
    g = {}
    for name, fn, args in (("distance_km", "ionis_geo_distance_km", ("o.tx_grid", "o.rx_grid")),
                           ("azimuth", "ionis_geo_azimuth", ("o.tx_grid", "o.rx_grid")),
                           ("vertex_lat", "ionis_geo_vertex_lat", ("o.tx_grid", "o.rx_grid")),
                           ("mid_lat", "ionis_geo_mid_lat", ("o.tx_grid", "o.rx_grid")),
                           ("mid_lon", "ionis_geo_mid_lon", ("o.tx_grid", "o.rx_grid"))):
        call, cond = _geo(fn, *args)
        g[name] = f"if({cond}, toNullable({call})), NULL) AS {name}"
    t = "o.cycle"
    feats = [
        f"if(o.tx_grid IS NOT NULL, toNullable(toFloat32(ionis_geo_sq_elevation(assumeNotNull(o.tx_grid), {t}))), NULL) AS tx_elevation",
        f"if(o.rx_grid IS NOT NULL, toNullable(toFloat32(ionis_geo_sq_elevation(assumeNotNull(o.rx_grid), {t}))), NULL) AS rx_elevation",
        f"if(o.tx_grid IS NOT NULL AND o.rx_grid IS NOT NULL, toFloat32(ionis_geo_mid_elevation(assumeNotNull(o.tx_grid), assumeNotNull(o.rx_grid), {t})), NULL) AS mid_elevation",
        f"if(o.tx_grid IS NOT NULL AND o.rx_grid IS NOT NULL, toFloat32(ionis_geo_mid_solar_hour(assumeNotNull(o.tx_grid), assumeNotNull(o.rx_grid), {t})), NULL) AS mid_solar_hour",
        f"if(o.tx_grid IS NOT NULL, ionis_geo_light(ionis_geo_sq_elevation(assumeNotNull(o.tx_grid), {t})), NULL) AS tx_light",
        f"if(o.rx_grid IS NOT NULL, ionis_geo_light(ionis_geo_sq_elevation(assumeNotNull(o.rx_grid), {t})), NULL) AS rx_light",
        f"if(o.tx_grid IS NOT NULL AND o.rx_grid IS NOT NULL, ionis_geo_light(ionis_geo_mid_elevation(assumeNotNull(o.tx_grid), assumeNotNull(o.rx_grid), {t})), NULL) AS mid_light",
        f"if(o.tx_grid IS NOT NULL AND o.rx_grid IS NOT NULL, ionis_geo_high_latitude(assumeNotNull(o.tx_grid), assumeNotNull(o.rx_grid), {t}), NULL) AS high_latitude",
    ]
    return f"""
SELECT
    cityHash64(o.cycle, o.rx_sign, o.rx_id, o.band, o.segment, o.tx_call, o.mode) AS trial_key,
    o.cycle AS cycle, o.rx_device AS rx_device, o.rx_grid AS rx_grid, o.band AS band, o.segment AS segment,
    o.tx_code AS tx_code, o.tx_grid AS tx_grid, o.tx_power_dbm AS tx_power_dbm, o.mode AS mode,
    o.state AS state, o.unknown_reason AS unknown_reason, o.snr AS snr, o.evidence_receivers AS evidence_receivers,
    o.crowding AS crowding, o.rx_generation AS rx_generation,
    h.matched AS health_matched, h.noise_rows AS noise_rows, h.rms_level AS rms_level, h.c2_level AS c2_level,
    h.ov AS ov,
    -- the receiver's own spots of this transmission taken out, so a decode and a miss count alike (no outcome)
    if(h.decodes_24h IS NULL, NULL, toNullable(toUInt32(h.decodes_24h - w.n))) AS decodes_24h,
    w.n AS _own, wa.n AS _own_any,
    h.dt_recent_n AS dt_recent_n, h.dt_recent_median AS dt_recent_median,
    -- the target among the transmission's decoders: the median of the rest; otherwise: the median of all
    if(fx.matched = 1, fx.median_hz, if(fa.matched = 1, toNullable(fa.median_hz), NULL)) AS frequency_hz,
    if(fx.matched = 1, fx.spread_hz, if(fa.matched = 1, toNullable(fa.spread_hz), NULL)) AS frequency_spread_hz,
    toUInt16(if(fx.matched = 1, fx.n, if(fa.matched = 1, fa.n, 0))) AS frequency_n,
    {", ".join(g.values())},
    {", ".join(feats)}
FROM ({opp}) AS o
ALL LEFT JOIN (SELECT 1 AS matched, * FROM ({hl})) AS h
    ON h.cycle = o.cycle AND h.rx_sign = o.rx_sign AND h.rx_id = o.rx_id AND h.band = o.band
   AND h.segment = o.segment AND h.square = ifNull(o.rx_grid, '')
ALL LEFT JOIN ({OWN}) AS w
    ON w.rx_sign = o.rx_sign AND w.rx_id = o.rx_id AND w.sq = ifNull(o.rx_grid, '') AND w.tx_call = o.tx_call
   AND w.time = o.cycle AND w.band = o.band AND w.segment = toString(o.segment) AND w.mode = toString(o.mode)
ALL LEFT JOIN ({OWN_ANY}) AS wa
    ON wa.rx_sign = o.rx_sign AND wa.rx_id = o.rx_id AND wa.tx_call = o.tx_call AND wa.time = o.cycle
   AND wa.band = o.band AND wa.segment = toString(o.segment) AND wa.mode = toString(o.mode)
ALL LEFT JOIN (SELECT 1 AS matched, * FROM ({FREQ_EXCL})) AS fx
    ON fx.tx_call = o.tx_call AND fx.time = o.cycle AND fx.band = o.band AND fx.segment = toString(o.segment)
   AND fx.mode = toString(o.mode) AND fx.rx = {BASE}
ALL LEFT JOIN (SELECT 1 AS matched, * FROM ({FREQ_ALL})) AS fa
    ON fa.tx_call = o.tx_call AND fa.time = o.cycle AND fa.band = o.band AND fa.segment = toString(o.segment)
   AND fa.mode = toString(o.mode)
{"WHERE " + where if where else ""}
ORDER BY cycle, trial_key
SETTINGS join_use_nulls = 0, join_algorithm = 'default', output_format_parquet_compression_method = 'zstd',
         output_format_parquet_row_group_size = 1000000,
         -- a day is ~27 M rows: the sort and the groupings spill to disk rather than hold them in memory, and the
         -- threads are capped, so one day stays well under the 9975's ClickHouse limit beside its other work
         max_threads = 6, max_bytes_before_external_sort = 2000000000,
         max_bytes_before_external_group_by = 2000000000, max_memory_usage = 12000000000
"""


def day_path(root, day):
    return Path(root) / "tier_a" / f"{day:%Y}" / f"{day:%m}" / f"{day:%Y-%m-%d}.parquet"


GAP_BUILD = """
SELECT argMax(gap_build, at) FROM data_mgmt.silver_build_log
WHERE step = 'year' AND status = 'published' AND year = toYear({day:Date})
"""


def _file_checks(path):
    import duckdb
    con = duckdb.connect()
    try:
        return con.execute(
            "SELECT count(*), count(DISTINCT trial_key), "
            "count(*) FILTER (WHERE state NOT IN ('decoded', 'not_decoded', 'unknown')), "
            "count(*) FILTER (WHERE (state = 'decoded') != (snr IS NOT NULL)), "
            "count(*) FILTER (WHERE state = 'decoded'), count(*) FILTER (WHERE state = 'not_decoded'), "
            "count(*) FILTER (WHERE health_matched = 0), count(*) FILTER (WHERE frequency_hz IS NULL), "
            "count(*) FILTER (WHERE state = 'decoded' AND _own_any = 0), "
            "count(*) FILTER (WHERE state = 'not_decoded' AND _own_any > 0), "
            "count(*) FILTER (WHERE _own > _own_any) "
            "FROM read_parquet(?)", [str(path)]).fetchone()
    finally:
        con.close()


DROP = ("trial_key", "_own", "_own_any")   # kept only for the checks: a hash of callsigns, the other receivers'
                                     # frequencies, and the receiver's own spots of the transmission


def _final(tmp, path):
    """The checked file, rewritten without the columns kept only for checking."""
    import duckdb
    con = duckdb.connect()
    try:
        con.execute(f"COPY (SELECT * EXCLUDE ({', '.join(DROP)}) FROM read_parquet(?)) TO '{path}' "
                    "(FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 1000000)", [str(tmp)])
        n = con.execute("SELECT count(*) FROM read_parquet(?)", [str(path)]).fetchone()[0]
        cols = {r[0] for r in con.execute("DESCRIBE SELECT * FROM read_parquet(?)", [str(path)]).fetchall()}
    finally:
        con.close()
    if cols & set(DROP):
        raise RuntimeError(f"{path}: {sorted(cols & set(DROP))} survived the rewrite")
    return n


def extract_day(client, root, day, split, query, databases=None):
    """Write one UTC day's trials, inside `split` = (from, to), to Parquet; return (path, rows, counts)."""
    gap_build = client.query(GAP_BUILD, parameters={"day": day}).result_rows[0][0]
    if not gap_build:
        raise RuntimeError(f"{day}: no published silver year names a gap-register build")
    params = {"day_from": day, "day_to": day, "split_from": split[0], "split_to": split[1],
              "build_id": int(gap_build), **(databases or DATABASES)}
    path = day_path(root, day)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.tmp")
    for attempt in (1, 2):
        try:
            with client.raw_stream(query, parameters=params, fmt="Parquet") as stream, open(tmp, "wb") as f:
                for block in iter(lambda: stream.read(1 << 20), b""):
                    f.write(block)
            break
        except Exception as e:                       # one more try, after a pause, for a memory clash only
            tmp.unlink(missing_ok=True)
            if attempt == 2 or "memory limit exceeded" not in str(e).lower():
                raise
            import time
            time.sleep(120)
    (rows, keys, bad_state, bad_snr, decoded, not_decoded, no_health, no_frequency,
     decoded_no_own, missed_with_own, own_over_any) = _file_checks(tmp)
    problems = []
    if keys != rows:
        problems.append(f"{rows - keys} trials written more than once")
    if bad_state:
        problems.append(f"{bad_state} rows with no valid state")
    if bad_snr:
        problems.append(f"{bad_snr} rows whose SNR doesn't match their state")
    # a decode and a miss must line up with the receiver's own spots, matched as opportunity matches them (any
    # square): one or more when decoded, none when not; the square-specific count, the one subtracted from
    # decodes_24h, can never exceed it
    if decoded_no_own:
        problems.append(f"{decoded_no_own} decoded trials with no own spot of the transmission")
    if missed_with_own:
        problems.append(f"{missed_with_own} missed trials with an own spot of the transmission")
    if own_over_any:
        problems.append(f"{own_over_any} trials whose square's own spots outnumber all their own spots")
    if problems:
        tmp.unlink()
        raise RuntimeError(f"{day}: " + "; ".join(problems))
    if _final(tmp, path) != rows:
        path.unlink()
        tmp.unlink()
        raise RuntimeError(f"{day}: the rewritten file lost rows")
    tmp.unlink()
    return path, rows, {"decoded": decoded, "not_decoded": not_decoded, "unknown": rows - decoded - not_decoded,
                        "no_health_row": no_health, "frequency_missing": no_frequency, "gap_build": int(gap_build)}


def extract(client, root, days, split, core_dir, spec_version, extra=None):
    """Extract each of `days` (all inside `split`) into an empty `root` and freeze it; return the manifest checksum."""
    days = sorted(set(days))
    if not days:
        raise ValueError("no days to extract")
    if days[0] < split[0] or days[-1] > split[1]:
        raise ValueError("every day must lie inside the split")
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise ValueError(f"{root} is not empty: an extract is written once, into a new directory")
    # the client must never resend a slow request while the first still runs: two copies of a day's query at once
    # is what exceeded the server's memory (clickhouse-connect retries reads twice by default)
    client.query_retries = 0
    opp, health, prov = load_queries(core_dir)
    query = build_query(opp, health)
    files, per_day = {}, {}
    for day in days:
        path, rows, counts = extract_day(client, root, day, split, query)
        files[path] = rows
        per_day[str(day)] = counts
    totals = {k: sum(c[k] for c in per_day.values()) for k in ("decoded", "not_decoded", "unknown",
                                                                "no_health_row", "frequency_missing")}
    info = {"days": [str(d) for d in days], "split": [str(split[0]), str(split[1])], "trials": totals,
            "per_day": per_day, "sealed_exclusions": "not applied (testing only)", **prov}
    clash = set(extra or {}) & set(info)
    if clash:
        raise ValueError(f"extra fields may not replace {sorted(clash)}")
    info.update(extra or {})
    return manifest.write(root, part="tier_a", spec_version=spec_version, silver={},
                          query_sha256=hashlib.sha256(query.encode()).hexdigest(), files=files, extra=info)
