"""Tier B: one row per decoded WSPR spot, not pre-averaged (E2 contract, "Two parts" and "Columns").

Each row carries what the contract lists for every row and for Tier B: time and cycle; transmitter and receiver
by stable code (callsigns stay with the build), square and its centre; band, segment, frequency and transmit
power; the path geometry joined from wspr.path_geometry by square pair; the time-dependent features computed here
per row from the same `ionis_geo_` functions silver uses (GEOMETRY.md), never stored in silver, kept as Float32
(about 1e-5 degrees and hours, far finer than a 4-character square; Float64 doubles the extract's size), with
the light states taken from the full-precision elevation so rounding can't move a row across a boundary; source,
decoder version and generation; silver's flags; SNR and drift.

Segment and mode on every row (contract): mode unknown is excluded and counted. The segment is taken as
wspr.transmission_evidence RULE-1 takes it: a spot WsprDaemon linked (wspr.wsprdaemon_link `selected`) has
WsprDaemon's segment, read to the Hz; an unlinked one is `eu` above 3,582,000 Hz on 80 m and 5,327,000 Hz on
60 m, else `main`; an unlinked spot on 80 m or 60 m whose frequency is known only to the MHz can't be told and
is excluded and counted.

Every count is checked against the written file, not only against the query that wrote it: the file must hold
exactly the eligible spots (counted from wspr.silver alone, with no join that could multiply them), each once,
every one with geometry and a segment. A spot whose pair has no geometry row would get NULLs (join_use_nulls;
ClickHouse's default fills zeros, a 0 km path that looks real), and the extract refuses it.

`extract` here is for testing only: it reads every station, the sealed ones too. A training extract is
exclusion_b.extract, which removes the sealed stations and paths first. Not here yet: the solar join (its own part).
"""

import hashlib
import subprocess
from pathlib import Path

from . import manifest

SETTLE_DAYS = 90  # wspr.live's settling window (ionis-core docs/spec/README.md, "Settling windows")

DAY = "toDateTime({day:Date}, 'UTC') AS t0, t0 + INTERVAL 1 DAY AS t1"

# WsprDaemon's own segment for the spots it linked that day: one selected link per spot (checked in COUNTS)
LINKED = """
    SELECT assumeNotNull(k.spot_id) AS spot_id, toString(w.segment) AS segment
    FROM {link_db:Identifier}.wsprdaemon_link AS k
    INNER JOIN {wd_db:Identifier}.wsprdaemon_silver AS w USING (time, rx_sign, rx_id, tx_sign, wd_band)
    WHERE k.link = 'selected' AND k.time >= t0 AND k.time < t1 AND w.time >= t0 AND w.time < t1
"""

UNRESOLVED = "s.frequency_precision = 'MHz' AND s.band IN (103, 104)"

SEGMENT = """if(l.spot_id IS NOT NULL, l.segment,
                 multiIf(s.band = 103 AND s.frequency_hz >= 3582000, 'eu',
                         s.band = 104 AND s.frequency_hz >= 5327000, 'eu', 'main'))"""

COLUMNS = f"""
    s.spot_id                       AS spot_id,
    s.timestamp                     AS time,
    s.cycle                         AS cycle,
    s.source                        AS source,
    s.mode                          AS mode,
    s.mode_ambiguous                AS mode_ambiguous,
    s.version                       AS decoder_version,
    s.decoder_generation            AS decoder_generation,
    s.tx_code                       AS tx_code,
    s.rx_code                       AS rx_code,
    toString(s.tx_grid)             AS tx_grid,
    toString(s.rx_grid)             AS rx_grid,
    s.rx_grid_from_tx               AS rx_grid_from_tx,
    g.tx_lat, g.tx_lon, g.rx_lat, g.rx_lon,
    s.band                          AS band,
    {SEGMENT}                       AS segment,
    s.frequency_hz                  AS frequency_hz,
    s.frequency_precision           AS frequency_precision,
    s.power_dbm                     AS power_dbm,
    s.snr                           AS snr,
    s.drift                         AS drift,
    g.distance_km, g.azimuth, g.vertex_lat, g.mid_lat, g.mid_lon,
    toFloat32(ionis_geo_sq_elevation(toString(s.tx_grid), s.timestamp))                          AS tx_elevation,
    toFloat32(ionis_geo_sq_elevation(toString(s.rx_grid), s.timestamp))                          AS rx_elevation,
    toFloat32(ionis_geo_mid_elevation(toString(s.tx_grid), toString(s.rx_grid), s.timestamp))    AS mid_elevation,
    toFloat32(ionis_geo_mid_solar_hour(toString(s.tx_grid), toString(s.rx_grid), s.timestamp))   AS mid_solar_hour,
    ionis_geo_light(ionis_geo_sq_elevation(toString(s.tx_grid), s.timestamp))                     AS tx_light,
    ionis_geo_light(ionis_geo_sq_elevation(toString(s.rx_grid), s.timestamp))                     AS rx_light,
    ionis_geo_light(ionis_geo_mid_elevation(toString(s.tx_grid), toString(s.rx_grid), s.timestamp)) AS mid_light,
    ionis_geo_high_latitude(toString(s.tx_grid), toString(s.rx_grid), s.timestamp)               AS high_latitude,
    s.path_class, s.coverage_unknown, s.placeholder_receiver, s.receiver_multi_field, s.is_reupload,
    s.in_reporting_view, s.group_id, s.group_n, s.group_freq_spread_hz, s.group_snr_min, s.group_snr_max,
    s.group_versions, s.alias_suspect, s.is_singleton, s.crowding
"""

DATABASES = {"silver_db": "wspr", "wd_db": "wspr", "link_db": "wspr"}   # path_geometry holds no spot: always wspr's

# A row with an end no station is named for (a placeholder or multi-field receiver, wspr.live's wrong receiver
# locator, a hashed transmitter): a training extract leaves it out, as Tier A does (exclusion_b.py)
NO_STATION = "(s.tx_code IS NULL OR s.rx_code IS NULL)"


def build_query(coded=False):
    """The day's Tier B query; `coded` keeps only the spots whose both ends have a station code."""
    return _QUERY + (f"  AND NOT {NO_STATION}\n" if coded else "") + _TAIL


_QUERY = f"""
WITH {DAY}
SELECT {COLUMNS}
FROM {{silver_db:Identifier}}.silver AS s
LEFT JOIN ({LINKED}) AS l ON l.spot_id = s.spot_id
LEFT JOIN wspr.path_geometry AS g ON g.tx_grid = s.tx_grid AND g.rx_grid = s.rx_grid
WHERE s.timestamp >= t0 AND s.timestamp < t1 AND s.mode != 'unknown'
  AND (l.spot_id IS NOT NULL OR NOT ({UNRESOLVED}))
"""

_TAIL = """ORDER BY s.timestamp, s.spot_id
SETTINGS join_use_nulls = 1, output_format_parquet_compression_method = 'zstd',
         output_format_parquet_row_group_size = 1000000
"""

QUERY = build_query()

# Counted from silver alone (membership tests, no join that could multiply a spot)
COUNTS = f"""
WITH {DAY}
SELECT count() AS silver_rows,
       countIf(s.mode = 'unknown') AS mode_unknown,
       countIf(s.mode != 'unknown' AND s.spot_id NOT IN (SELECT spot_id FROM ({LINKED})) AND {UNRESOLVED}) AS segment_unresolved,
       countIf(s.mode != 'unknown' AND {NO_STATION}
               AND NOT (s.spot_id NOT IN (SELECT spot_id FROM ({LINKED})) AND {UNRESOLVED})) AS no_station_code,
       (SELECT count() - uniqExact(spot_id) FROM ({LINKED})) AS linked_duplicates,
       (SELECT count() FROM {{link_db:Identifier}}.wsprdaemon_link AS k
        WHERE k.link = 'selected' AND k.spot_id IS NOT NULL AND k.time >= t0 AND k.time < t1)
         - (SELECT count() FROM ({LINKED})) AS linked_orphans
FROM {{silver_db:Identifier}}.silver AS s
WHERE s.timestamp >= t0 AND s.timestamp < t1
"""

GEOMETRY_KEYS = "SELECT count() AS rows, count() - uniqExact(tx_grid, rx_grid) AS duplicate_keys FROM wspr.path_geometry"
REGISTRY = "SELECT max(registry_version) FROM station.site"

QUERY_SHA256 = hashlib.sha256((QUERY + COUNTS + GEOMETRY_KEYS).encode()).hexdigest()


def core_provenance(core_dir, *scripts):
    """The ionis-core commit and each script's SHA-256; refused if a script has uncommitted changes."""
    def git(*args):
        return subprocess.run(["git", "-C", str(core_dir), *args], capture_output=True, text=True, check=True).stdout.strip()
    if git("status", "--porcelain", "--", *scripts):
        raise ValueError(f"the silver scripts in {core_dir} have uncommitted changes: extract from a clean checkout")
    return {"ionis_core_commit": git("rev-parse", "HEAD"),
            "queries": {n: hashlib.sha256((Path(core_dir) / n).read_bytes()).hexdigest() for n in scripts}}


def day_path(root, day):
    return Path(root) / "tier_b" / f"{day:%Y}" / f"{day:%m}" / f"{day:%Y-%m-%d}.parquet"


def _file_checks(path):
    """(rows, distinct spots, rows without geometry, rows without a segment), read from the written file."""
    import duckdb
    con = duckdb.connect()
    try:
        return con.execute("SELECT count(*), count(DISTINCT spot_id), count(*) FILTER (WHERE distance_km IS NULL), "
                           "count(*) FILTER (WHERE segment IS NULL OR segment = '') FROM read_parquet(?)",
                           [str(path)]).fetchone()
    finally:
        con.close()


def extract_day(client, root, day, databases=None, coded=False):
    """Write one UTC day's Tier B rows to Parquet; return (path, rows, counts). `coded` leaves out the spots with an
    end no station is named for. Refuses a file that isn't exactly
    the day's eligible spots, each once, with geometry and a segment."""
    params = {"day": day, **(databases or DATABASES)}
    names = ("silver_rows", "mode_unknown", "segment_unresolved", "no_station_code", "linked_duplicates", "linked_orphans")
    counts = dict(zip(names, client.query(COUNTS, parameters=params).result_rows[0]))
    if counts["linked_duplicates"]:
        raise RuntimeError(f"{day}: {counts['linked_duplicates']} spots have more than one selected WsprDaemon link")
    if counts["linked_orphans"]:
        # a selected link with no WsprDaemon spot would silently fall back to the frequency rule
        raise RuntimeError(f"{day}: {counts['linked_orphans']} selected WsprDaemon links don't resolve to a spot")
    eligible = counts["silver_rows"] - counts["mode_unknown"] - counts["segment_unresolved"]
    if coded:
        eligible -= counts["no_station_code"]
    path = day_path(root, day)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.tmp")
    with client.raw_stream(build_query(coded), parameters=params, fmt="Parquet") as stream, open(tmp, "wb") as f:
        for block in iter(lambda: stream.read(1 << 20), b""):
            f.write(block)
    rows, distinct, no_geometry, no_segment = _file_checks(tmp)
    problems = []
    if rows != eligible:
        problems.append(f"{rows} rows written, {eligible} eligible")
    if distinct != rows:
        problems.append(f"{rows - distinct} spots written more than once")
    if no_geometry:
        problems.append(f"{no_geometry} rows without geometry")
    if no_segment:
        problems.append(f"{no_segment} rows without a segment")
    if problems:
        tmp.unlink()
        raise RuntimeError(f"{day}: " + "; ".join(problems))
    tmp.rename(path)
    return path, rows, counts


def extract(client, root, days, spec_version, today, extra=None):
    """Extract each of `days` into `root` (which must be empty) and freeze it; return the manifest checksum.

    `today` sets the settling cut: days within SETTLE_DAYS of it are recorded as still settling. The station
    registry version and wspr.path_geometry's size are recorded; the geometry's keys must be unique."""
    days = list(days)
    if not days:
        raise ValueError("no days to extract")
    if len(set(days)) != len(days):
        raise ValueError("a day is listed more than once")
    days.sort()
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise ValueError(f"{root} is not empty: an extract is written once, into a new directory")
    geometry_rows, duplicate_keys = client.query(GEOMETRY_KEYS).result_rows[0]
    if duplicate_keys:
        raise RuntimeError(f"wspr.path_geometry has {duplicate_keys} duplicate square pairs")
    registry_version = client.query(REGISTRY).result_rows[0][0]
    files, totals = {}, {"silver_rows": 0, "mode_unknown": 0, "segment_unresolved": 0}
    for day in days:
        path, rows, counts = extract_day(client, root, day)
        files[path] = rows
        for k in totals:
            totals[k] += counts[k]
    cut = today.toordinal() - SETTLE_DAYS
    info = {"days": [str(d) for d in days],
            "excluded": {"mode_unknown": totals["mode_unknown"], "segment_unresolved": totals["segment_unresolved"]},
            "settling": {"window_days": SETTLE_DAYS, "as_of": str(today),
                         "days_still_settling": [str(d) for d in days if d.toordinal() > cut]},
            "station_registry_version": int(registry_version), "sealed_exclusions": "not applied (testing only)"}
    clash = set(extra or {}) & set(info)
    if clash:
        raise ValueError(f"extra fields may not replace {sorted(clash)}")
    info.update(extra or {})
    return manifest.write(root, part="tier_b", spec_version=spec_version,
                          silver={"wspr.silver": totals["silver_rows"], "wspr.path_geometry": int(geometry_rows)},
                          query_sha256=QUERY_SHA256, files=files, extra=info)
