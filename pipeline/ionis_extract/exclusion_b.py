"""Tier B with the sealed stations and paths removed upstream (E2 contract; SPLITS.md §3), as exclusion.py does Tier A.

For each UTC day the WSPR spots and WsprDaemon's are copied into a working database **without any sealed row** (either
end a sealed station, or the path sealed), and Tier B reads only the copies.
Removing the rows is not enough: silver worked out some of the columns Tier B carries by counting other stations'
rows, so what they say is made again from what is left:

- `crowding` (wspr.silver RULE-20: the reporting view's decodes at a receiver, band and cycle) is counted from the
  kept rows.
- the links between the two (wspr.wsprdaemon_link), and from them `is_singleton` (RULE-19: the transmission's only
  receiver) and a linked spot's segment, are made by silver's own scripts, run on the copies.
- the reporting group's columns (RULE-18) are of one transmitter at one receiver, so a sealed station's group goes
  whole. A group can span two paths only when a station's square changes between duplicates; when one of them is
  sealed the whole group is left out and counted (0 to 240 spots a day before other exclusions, on six days
  2012-2025), so no kept row carries a value a sealed row took part in.

**A spot with an end no station is named for is left out** (and counted): no station code, so the output check can't
show it isn't sealed. Tier A drops the same pairs. These are placeholder and multi-field receivers, wspr.live's rows
with the transmitter's locator given as the receiver's (whose path is false), and hashed transmitters: 1 to 2 % of a
2021-2025 day.

**Known second-order effect, as in exclusion.py**: `receiver_multi_field` and `is_reupload` were decided in
production with sealed rows present. Neither can carry a sealed station's outcome; they can move a little allowed
evidence.

The working databases hold one day at a time and are never silver tables.
"""

import datetime as dt
import hashlib
from pathlib import Path

from ionis_eval import splits

from . import manifest, tier_b
from .exclusion import BLOCK_SQL, _statements, block_code
from .registry_effect import reads_only_keys

WORK = "e2_work_b"
LINK = "scripts/silver/wspr.wsprdaemon_link/build.sql"
SINGLETON = "scripts/silver/wspr.silver/singleton.sql"
COPIED = ("silver", "wsprdaemon_silver", "wsprdaemon_link")


def _out(work):
    """Where silver's singleton script writes the finished copy: a second database, as it writes a table `silver`."""
    return work + "_s"


def prepare_work(client, work=WORK, src="wspr"):
    for d in (work, _out(work)):
        client.command(f"CREATE DATABASE IF NOT EXISTS {d}")
    for t in COPIED:
        client.command(f"CREATE TABLE IF NOT EXISTS {work}.{t} AS {src}.{t}")
    client.command(f"CREATE TABLE IF NOT EXISTS {_out(work)}.silver AS {src}.silver")
    client.command(f"CREATE TABLE IF NOT EXISTS {work}.sealed_calls (call String) ENGINE = Memory")
    client.command(f"CREATE TABLE IF NOT EXISTS {work}.sealed_blocks (code UInt16) ENGINE = Memory")
    client.command(f"CREATE TABLE IF NOT EXISTS {work}.broken_groups (id UInt64) ENGINE = Memory")


def load_day(client, sealed, day, link_sql, singleton_sql, work=WORK, src="wspr"):
    """Fill the working databases with `day`, every sealed row removed and the columns that counted one made again.
    Returns what was removed."""
    for t in COPIED + ("sealed_calls", "sealed_blocks", "broken_groups"):
        client.command(f"TRUNCATE TABLE {work}.{t}")
    client.command(f"TRUNCATE TABLE {_out(work)}.silver")
    p = {"d": day}
    calls = client.query(
        "SELECT DISTINCT c FROM ("
        f" SELECT toString(tx_call) AS c FROM {src}.silver WHERE toDate(timestamp) = {{d:Date}}"
        f" UNION ALL SELECT toString(rx_call) FROM {src}.silver WHERE toDate(timestamp) = {{d:Date}}"
        f" UNION ALL SELECT toString(tx_call) FROM {src}.wsprdaemon_silver WHERE toDate(time) = {{d:Date}}"
        f" UNION ALL SELECT toString(rx_sign) FROM {src}.wsprdaemon_silver WHERE toDate(time) = {{d:Date}})",
        parameters=p).result_rows
    bad = sorted(c for (c,) in calls if sealed.call(c))
    if bad:
        client.insert(f"{work}.sealed_calls", [[c] for c in bad], column_names=["call"])
    if sealed.blocks:
        client.insert(f"{work}.sealed_blocks", [[b] for b in sorted(sealed.blocks)], column_names=["code"])

    def keep(rx):
        return (f"toString(tx_call) NOT IN {work}.sealed_calls AND toString({rx}) NOT IN {work}.sealed_calls"
                f" AND {BLOCK_SQL('toString(tx_grid)', 'toString(rx_grid)')} NOT IN {work}.sealed_blocks")

    client.command(f"INSERT INTO {work}.broken_groups SELECT group_id FROM {src}.silver "
                   f"WHERE toDate(timestamp) = {{d:Date}} GROUP BY group_id "
                   f"HAVING countIf({keep('rx_call')}) > 0 AND countIf({keep('rx_call')}) < count()", parameters=p)
    kept = f"toDate(timestamp) = {{d:Date}} AND {keep('rx_call')} AND group_id NOT IN {work}.broken_groups"
    client.command(
        f"INSERT INTO {work}.silver SELECT s.* REPLACE ("
        f"if(s.placeholder_receiver OR s.receiver_multi_field, NULL, toNullable(toUInt16(c.n))) AS crowding) "
        f"FROM (SELECT * FROM {src}.silver WHERE {kept}) AS s ALL LEFT JOIN "
        f"(SELECT rx_call, band, cycle, count() AS n FROM {src}.silver WHERE {kept} AND in_reporting_view "
        f"AND NOT placeholder_receiver AND NOT receiver_multi_field GROUP BY rx_call, band, cycle) AS c "
        f"ON c.rx_call = s.rx_call AND c.band = s.band AND c.cycle = s.cycle SETTINGS join_use_nulls = 0", parameters=p)
    client.command(f"INSERT INTO {work}.wsprdaemon_silver SELECT * FROM {src}.wsprdaemon_silver "
                   f"WHERE toDate(time) = {{d:Date}} AND {keep('rx_sign')}", parameters=p)
    # the links made again from the kept spots, by silver's own script, then the singletons: filtering the old links
    # would lose a WsprDaemon spot whose WSPRnet twin was removed, which now counts as a receiver of its own
    for stmt in _statements(link_sql):
        client.command(stmt, parameters={"db": work, "silver_db": work, "wd_db": work, "day_from": day, "day_to": day})
    for stmt in _statements(singleton_sql):
        client.command(stmt, parameters={"db": _out(work), "silver_db": work, "wd_db": work, "link_db": work,
                                         "day_from": day, "day_to": day})
    total, broken, kept_rows, written = client.query(
        f"SELECT (SELECT count() FROM {src}.silver WHERE toDate(timestamp) = {{d:Date}}),"
        f" (SELECT count() FROM {src}.silver WHERE toDate(timestamp) = {{d:Date}} AND group_id IN {work}.broken_groups),"
        f" (SELECT count() FROM {work}.silver), (SELECT count() FROM {_out(work)}.silver)", parameters=p).result_rows[0]
    if written != kept_rows:
        raise RuntimeError(f"{day}: silver's singleton script wrote {written} of {kept_rows} rows")
    return {"sealed_calls_seen": len(bad), "calls_seen": len(calls), "silver_rows_before": total,
            "removed": total - kept_rows, "removed_with_a_sealed_duplicate": broken}


def check_inputs(client, work=WORK):
    """Sealed rows left in the copies Tier B reads: (WSPRnet spots, WsprDaemon spots). Must be none."""
    def left(table, rx):
        return (f"(SELECT count() FROM {table} WHERE toString(tx_call) IN {work}.sealed_calls"
                f" OR toString({rx}) IN {work}.sealed_calls"
                f" OR {BLOCK_SQL('toString(tx_grid)', 'toString(rx_grid)')} IN {work}.sealed_blocks)")
    return client.query(f"SELECT {left(_out(work) + '.silver', 'rx_call')}, "
                        f"{left(work + '.wsprdaemon_silver', 'rx_sign')}").result_rows[0]


def check_spots(path, sealed, site_group):
    """Spots in the written file with a sealed transmitter, a sealed receiver, on a sealed path, or with an end that
    has no station (must be none): from the file alone, by station code, not by the callsigns the removal used."""
    import duckdb
    con = duckdb.connect()
    try:
        rows = con.execute("SELECT tx_code, rx_code, tx_grid, rx_grid, count(*) FROM read_parquet(?) GROUP BY ALL",
                           [str(path)]).fetchall()
    finally:
        con.close()
    tx = rx = path_n = no_station = 0
    for tx_code, rx_code, tg, rg, n in rows:
        groups = [None if c is None else site_group.get(int(c)) for c in (tx_code, rx_code)]
        if None in groups:
            no_station += n
        tx += n if groups[0] in sealed.groups else 0
        rx += n if groups[1] in sealed.groups else 0
        tg, rg = (g.decode() if isinstance(g, (bytes, bytearray)) else g for g in (tg, rg))
        if block_code(*splits.path_block(tg, rg)) in sealed.blocks:
            path_n += n
    return tx, rx, path_n, no_station


def extract(client, root, days, split, core_dir, spec_version, today, sealed, site_group, effect, work=WORK):
    """Training/development Tier B for `days` inside `split`, sealed rows removed upstream; return the checksum.
    `effect` is this materialisation's registry check, required as for Tier A."""
    days = sorted(set(days))
    if not days or days[0] < split[0] or days[-1] > split[1]:
        raise ValueError("days must be given and lie inside the split")
    sealed_from = splits.SEALED_FROM.date()
    if split[1] >= sealed_from:
        raise ValueError(f"the split ends {split[1]}, inside the sealed period (from {sealed_from})")
    effect.check(client, sealed, split)
    link_sql, singleton_sql = ((Path(core_dir) / n).read_text() for n in (LINK, SINGLETON))
    query = tier_b.build_query(coded=True)
    reads_only_keys(query, tier_b.COUNTS, link_sql, singleton_sql)
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise ValueError(f"{root} is not empty: an extract is written once, into a new directory")
    client.query_retries = 0
    duplicate_keys = client.query(tier_b.GEOMETRY_KEYS).result_rows[0][1]
    if duplicate_keys:
        raise RuntimeError(f"wspr.path_geometry has {duplicate_keys} duplicate square pairs")
    prov = tier_b.core_provenance(core_dir, LINK, SINGLETON)
    databases = {"silver_db": _out(work), "wd_db": work, "link_db": work}
    prepare_work(client, work)
    files, per_day = {}, {}
    for day in days:
        removed = load_day(client, sealed, day, link_sql, singleton_sql, work)
        left = check_inputs(client, work)
        if any(left):
            raise RuntimeError(f"{day}: sealed rows left in the working copies (silver, wd): {left}")
        path, rows, counts = tier_b.extract_day(client, root, day, databases, coded=True)
        forbidden = check_spots(path, sealed, site_group)
        if any(forbidden):
            path.unlink()
            raise RuntimeError(f"{day}: spots with a sealed transmitter, receiver or path, or no station: {forbidden}")
        files[path] = rows
        per_day[str(day)] = {**counts, **removed, "written": rows}
    cut = today - dt.timedelta(days=tier_b.SETTLE_DAYS)
    keys = ("silver_rows_before", "removed", "removed_with_a_sealed_duplicate", "mode_unknown", "segment_unresolved",
            "no_station_code", "written")
    info = {"days": [str(d) for d in days], "split": [str(split[0]), str(split[1])],
            "totals": {k: sum(c[k] for c in per_day.values()) for k in keys}, "per_day": per_day,
            "settling": {"window_days": tier_b.SETTLE_DAYS, "as_of": str(today),
                         "days_still_settling": [str(d) for d in days if d > cut]},
            "sealed_exclusions": {"spec_sha256": sealed.checksum, "seed": sealed.seed, "stations": len(sealed.groups),
                                  "path_blocks": len(sealed.blocks),
                                  "applied": "upstream: rows removed, then crowding, the WsprDaemon links and is_singleton made again"},
            "registry_check": effect.manifest(), **prov}
    return manifest.write(root, part="tier_b", spec_version=spec_version,
                          silver={"wspr.silver": info["totals"]["silver_rows_before"]},
                          query_sha256=hashlib.sha256((query + tier_b.COUNTS).encode()).hexdigest(), files=files, extra=info)
