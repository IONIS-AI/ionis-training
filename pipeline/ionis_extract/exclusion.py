"""Tier A with the sealed stations and paths removed upstream (E2 contract, "Sealed stations and paths excluded
upstream"; SPLITS.md §3).

For each UTC day, the inputs the trials are built from are copied into a working database **with every sealed row
deleted**: a spot (WSPRnet or WsprDaemon) with either end a sealed station or on a sealed path, a noise row of a
sealed receiver, and a WsprDaemon link that no longer joins two kept spots. That day's transmission evidence is then
rebuilt from the copies by silver's own build (ionis-core scripts/silver/wspr.transmission_evidence/build.sql), and
the trials, receiver health, frequency and the receiver's own spots all read the copies. So a sealed station or
path can't create, change or remove a training trial: its rows are gone before anything is computed from them.
That is the deletion test's property, held by construction, and checked twice per day: the copies hold no sealed
row, and the trials hold no sealed end or path.

A station is sealed by callsign **identity**, decided in Python by ionis_eval.grouping.identities (never a SQL
re-implementation that could drift) against the frozen specification: an identity in a registry group is sealed
with its group; an identity no registry site has is its own group, assigned by the same seeded rule
(SPLITS.md §3, "new groups first seen after the freeze"). Deciding by identity, not by registry site, also covers a
row whose site lookup fails: its callsign still carries its identity.

The working database (`e2_work_` and a new suffix at every start) holds one day at a time and nothing else; it is never
a silver table. It is dropped when the last day is done, or by the next start if a run ends early.

**Known second-order effects, left as they are** (Codex review, 2026-12-30; none can carry a sealed station's outcome
into a training trial, only move a little allowed evidence): silver's `receiver_multi_field` and
`in_reporting_view` flags and WsprDaemon's `selected` link were decided in production with sealed rows present, so a
sealed report can still have suppressed an allowed one; and the gap register's feed coverage counts all of an hour's
rows. A callsign first seen after registry v2 is its own group (the seeded rule), which can't happen inside
training data: v2 is built from the whole history.
"""

import hashlib
import json
from pathlib import Path

from ionis_eval import grouping, splits

from . import guard, manifest, resume, tier_a
from .registry_effect import reads_only_keys

WORK = "e2_work"
# every table the trial, health and evidence queries read through wd_db, ev_db, silver_db and link_db (checked
# against the queries' {..._db:Identifier} references); station_db and dm_db hold labels and coverage, not rows
COPIED = ("wsprdaemon_silver", "wsprdaemon_silver_rejects", "wsprdaemon_noise_silver", "silver", "wsprdaemon_link",
          "transmission_evidence")
SOURCE = dict.fromkeys(COPIED, "wspr")
EVIDENCE = "scripts/silver/wspr.transmission_evidence/build.sql"
# the production tables a day is copied from and the column its UTC day is taken by; spots and noise are read a day each
# side. A reject's cycle is its own 2-minute interval's start (silver's build), so its day is its time's
BY_DAY = {"wspr.wsprdaemon_silver": ("time", 1), "wspr.wsprdaemon_noise_silver": ("time", 1), "wspr.silver": ("timestamp", 0),
          "wspr.wsprdaemon_link": ("time", 0), "wspr.wsprdaemon_silver_rejects": ("time", 0)}


def block_code(a, b):
    """A path block as one integer: each end's field block as lon//2 * 9 + lat//2, the smaller end first. The same
    canonical pair as splits.unit_key, in a form SQL can compute (BLOCK_SQL)."""
    ea, eb = a[0] * 9 + a[1], b[0] * 9 + b[1]
    return min(ea, eb) * 81 + max(ea, eb)


def _end(g):
    return (f"(intDiv(ascii(upper(substring({g}, 1, 1))) - 65, 2) * 9"
            f" + intDiv(ascii(upper(substring({g}, 2, 1))) - 65, 2))")


def BLOCK_SQL(tx, rx):
    a, b = _end(tx), _end(rx)
    return f"(least({a}, {b}) * 81 + greatest({a}, {b}))"


class Sealed:
    """The frozen sealed set, read once: which callsigns and path blocks are sealed."""

    def __init__(self, spec_path, site_group, site_calls, seed):
        self.spec = splits.read_spec(spec_path)
        self.checksum = splits.spec_checksum(self.spec)
        if self.spec["meta"]["seed"] != seed:
            raise ValueError(f"the sealed specification's seed is {self.spec['meta']['seed']}, not {seed}")
        self.seed = seed
        self.groups = set(self.spec["stations"])
        self.blocks = {block_code(*splits.unit_key("path", p)) for p in self.spec["paths"]}
        self.identity_group = {}
        for site, call in site_calls.items():
            g = site_group.get(site)
            if g is None:
                continue
            for i in grouping.identities(call):
                self.identity_group.setdefault(i, g)
        self._cache = {}

    def fingerprint(self):
        """One hash of everything `call` and `blocks` decide by: the specification and the names' groups."""
        return hashlib.sha256(manifest.canonical([self.checksum, self.seed, sorted(self.identity_group.items())])).hexdigest()

    def call(self, call):
        """Whether a reported callsign belongs to a sealed station."""
        if call in self._cache:
            return self._cache[call]
        try:
            ids = grouping.identities(call)
        except ValueError:
            ids = set()
        sealed = False
        for i in ids:
            g = self.identity_group.get(i)
            if g is None:                     # first seen after the registry: its own group, by the seeded rule
                if splits.in_sealed("station", i, self.seed):
                    sealed = True
            elif g in self.groups:
                sealed = True
        self._cache[call] = sealed
        return sealed


def _statements(sql):
    """The build script's statements, split at the semicolons that end them (none occurs inside a statement)."""
    out, cur = [], []
    for line in sql.splitlines():
        cur.append(line)
        if line.rstrip().endswith(";"):
            stmt = "\n".join(cur).strip().rstrip(";")
            if stmt and not all(l.strip().startswith("--") or not l.strip() for l in stmt.splitlines()):
                out.append(stmt)
            cur = []
    if any(l.strip() and not l.strip().startswith("--") for l in cur):
        raise ValueError("the build script's last statement has no terminating semicolon")
    return out


def prepare_work(client, unplaced=(), work=WORK):
    """The working database and its tables, each the same shape as its source (empty clones), and the receivers the
    registry check found no place for."""
    client.command(f"CREATE DATABASE IF NOT EXISTS {work}")
    for t in COPIED:
        client.command(f"CREATE TABLE IF NOT EXISTS {work}.{t} AS {SOURCE[t]}.{t}")
    client.command(f"CREATE TABLE IF NOT EXISTS {work}.sealed_calls (call String) ENGINE = Memory")
    client.command(f"CREATE TABLE IF NOT EXISTS {work}.sealed_blocks (code UInt16) ENGINE = Memory")
    client.command(f"CREATE TABLE IF NOT EXISTS {work}.unplaced_devices (device UInt32) ENGINE = Memory")
    client.command(f"TRUNCATE TABLE {work}.unplaced_devices")
    if unplaced:
        client.insert(f"{work}.unplaced_devices", [[d] for d in sorted(unplaced)], column_names=["device"])


def load_day(client, sealed, day, split, evidence_sql, work=WORK):
    """Fill the working database with `day`'s inputs, every sealed row removed, and rebuild its evidence.

    WsprDaemon spots and noise span the day plus a day each side (receiver health's ±24 h), clipped to the split;
    WSPRnet spots and the links, the day. Returns what was removed."""
    import datetime as dt
    for t in COPIED + ("sealed_calls", "sealed_blocks", "transmission_decodes"):
        client.command(f"TRUNCATE TABLE IF EXISTS {work}.{t}")
    lo = max(day - dt.timedelta(days=1), split[0])
    hi = min(day + dt.timedelta(days=1), split[1])
    p = {"d": day, "lo": lo, "hi": hi}
    calls = client.query(
        "SELECT DISTINCT c FROM ("
        " SELECT toString(tx_call) AS c FROM wspr.wsprdaemon_silver WHERE toDate(time) BETWEEN {lo:Date} AND {hi:Date}"
        " UNION ALL SELECT toString(rx_sign) FROM wspr.wsprdaemon_silver WHERE toDate(time) BETWEEN {lo:Date} AND {hi:Date}"
        " UNION ALL SELECT toString(rx_sign) FROM wspr.wsprdaemon_noise_silver WHERE toDate(time) BETWEEN {lo:Date} AND {hi:Date}"
        " UNION ALL SELECT toString(tx_call) FROM wspr.silver WHERE toDate(timestamp) = {d:Date}"
        " UNION ALL SELECT toString(rx_call) FROM wspr.silver WHERE toDate(timestamp) = {d:Date}"
        " UNION ALL SELECT toString(tx_call) FROM wspr.wsprdaemon_silver_rejects WHERE toDate(cycle) = {d:Date}"
        " UNION ALL SELECT toString(rx_sign) FROM wspr.wsprdaemon_silver_rejects WHERE toDate(cycle) = {d:Date})",
        parameters=p
    ).result_rows
    bad = sorted(c for (c,) in calls if sealed.call(c))
    if bad:
        client.insert(f"{work}.sealed_calls", [[c] for c in bad], column_names=["call"])
    client.insert(f"{work}.sealed_blocks", [[b] for b in sorted(sealed.blocks)], column_names=["code"])
    keep_wd = (f"toString(tx_call) NOT IN {work}.sealed_calls AND toString(rx_sign) NOT IN {work}.sealed_calls"
               f" AND (tx_grid IS NULL OR rx_grid IS NULL"
               f" OR {BLOCK_SQL('toString(tx_grid)', 'toString(rx_grid)')} NOT IN {work}.sealed_blocks)")
    keep_silver = (f"toString(tx_call) NOT IN {work}.sealed_calls AND toString(rx_call) NOT IN {work}.sealed_calls"
                   f" AND {BLOCK_SQL('toString(tx_grid)', 'toString(rx_grid)')} NOT IN {work}.sealed_blocks")
    client.command(f"INSERT INTO {work}.wsprdaemon_silver SELECT * FROM wspr.wsprdaemon_silver "
                   f"WHERE toDate(time) BETWEEN {{lo:Date}} AND {{hi:Date}} AND {keep_wd}", parameters=p)
    client.command(f"INSERT INTO {work}.wsprdaemon_silver_rejects SELECT * FROM wspr.wsprdaemon_silver_rejects "
                   f"WHERE toDate(time) = {{d:Date}} AND toDate(cycle) = {{d:Date}} AND toString(tx_call) NOT IN {work}.sealed_calls "
                   f"AND toString(rx_sign) NOT IN {work}.sealed_calls", parameters=p)
    client.command(f"INSERT INTO {work}.wsprdaemon_noise_silver SELECT * FROM wspr.wsprdaemon_noise_silver "
                   f"WHERE toDate(time) BETWEEN {{lo:Date}} AND {{hi:Date}} "
                   f"AND toString(rx_sign) NOT IN {work}.sealed_calls", parameters=p)
    client.command(f"INSERT INTO {work}.silver SELECT * FROM wspr.silver "
                   f"WHERE toDate(timestamp) = {{d:Date}} AND {keep_silver}", parameters=p)
    # a link survives only while both its spots do
    client.command(
        f"INSERT INTO {work}.wsprdaemon_link SELECT * FROM wspr.wsprdaemon_link "
        f"WHERE toDate(time) = {{d:Date}} "
        f"AND (spot_id IS NULL OR spot_id IN (SELECT spot_id FROM {work}.silver)) "
        f"AND (time, rx_sign, rx_id, tx_sign, wd_band) IN "
        f"(SELECT time, rx_sign, rx_id, tx_sign, wd_band FROM {work}.wsprdaemon_silver)", parameters=p)
    params = {"db": work, "wd_db": work, "silver_db": work, "link_db": work, "day_from": day, "day_to": day}
    for stmt in _statements(evidence_sql):
        client.command(stmt, parameters=params)
    return {"sealed_calls_seen": len(bad), "calls_seen": len(calls)}


def check_inputs(client, work=WORK):
    """No sealed row in the working copies: (WD spots, noise, WSPRnet spots, evidence transmitters) still sealed."""
    q = (f"SELECT"
         f" (SELECT count() FROM {work}.wsprdaemon_silver WHERE toString(tx_call) IN {work}.sealed_calls"
         f"  OR toString(rx_sign) IN {work}.sealed_calls OR (tx_grid IS NOT NULL AND rx_grid IS NOT NULL"
         f"  AND {BLOCK_SQL('toString(tx_grid)', 'toString(rx_grid)')} IN {work}.sealed_blocks)),"
         f" (SELECT count() FROM {work}.wsprdaemon_noise_silver WHERE toString(rx_sign) IN {work}.sealed_calls),"
         f" (SELECT count() FROM {work}.silver WHERE toString(tx_call) IN {work}.sealed_calls"
         f"  OR toString(rx_call) IN {work}.sealed_calls"
         f"  OR {BLOCK_SQL('toString(tx_grid)', 'toString(rx_grid)')} IN {work}.sealed_blocks),"
         f" (SELECT count() FROM {work}.transmission_evidence WHERE toString(tx_call) IN {work}.sealed_calls),"
         f" (SELECT count() FROM {work}.wsprdaemon_silver_rejects WHERE toString(tx_call) IN {work}.sealed_calls"
         f"  OR toString(rx_sign) IN {work}.sealed_calls)")
    return client.query(q).result_rows[0]


def check_trials(path, sealed, site_group, device_site, unplaced=frozenset()):
    """Trials in the written file with a sealed transmitter, a sealed receiver, on a sealed path, or at a receiver the
    registry check found no place for (must be none)."""
    import duckdb
    con = duckdb.connect()
    try:
        rows = con.execute("SELECT tx_code, rx_device, tx_grid, rx_grid, count(*) FROM read_parquet(?) GROUP BY ALL",
                           [str(path)]).fetchall()
    finally:
        con.close()
    tx = rx = path_n = no_place = 0
    for tx_code, rx_device, tg, rg, n in rows:
        if tx_code is not None and site_group.get(int(tx_code)) in sealed.groups:
            tx += n
        site = device_site.get(int(rx_device)) if rx_device is not None else None
        if site is not None and site_group.get(site) in sealed.groups:
            rx += n
        if tg and rg and block_code(*splits.path_block(tg, rg)) in sealed.blocks:
            path_n += n
        if rx_device is not None and int(rx_device) in unplaced:
            no_place += n
    return tx, rx, path_n, no_place


def inputs(client, days, split):
    """What every table the extract reads holds now: per day for the spots, noise, links and rejects; whole for the
    station registry and the gap-register builds these days use; and the server's version and geometry functions."""
    out = {t: resume.day_content(client, t, column, resume.span(days, split, side)) for t, (column, side) in BY_DAY.items()}
    first = {d.year: d for d in reversed(days)}
    builds = {str(y): int(client.query(tier_a.GAP_BUILD, parameters={"day": d}).result_rows[0][0]) for y, d in sorted(first.items())}
    out["gap_build_per_year"] = builds
    out["data_mgmt.gap_register"] = {str(b): resume.content(client, "data_mgmt.gap_register", "build_id = {b:UInt32}", b=b)
                                     for b in sorted(set(builds.values()))}
    for t in ("station.site", "station.device"):
        out[t] = resume.content(client, t)
    out["server"] = resume.server(client)
    return out


def extract(client, root, days, split, core_dir, spec_version, sealed, site_group, device_site, effect, work=WORK):
    """Training/development Tier A for `days` inside `split`, sealed rows removed upstream; return the checksum.

    Each finished day is saved: the same call again picks up after the last one, and is refused if anything it is
    built from has changed (resume.py). `client` is a guard.Guard: its limits go with every query, its floors are checked
    ahead of each day, and its run name stays the same across resumes, so a query of an earlier start is found first.

    `effect` is this materialisation's registry check (registry_effect.RegistryEffect): required, so no training
    extract is built on a registry whose dependence on the excluded data wasn't measured."""
    days = sorted(set(days))
    if not days or days[0] < split[0] or days[-1] > split[1]:
        raise ValueError("days must be given and lie inside the split")
    import datetime as dt
    sealed_from = splits.SEALED_FROM.date()
    if split[1] >= sealed_from:
        # a training or development split must end before the sealed period, or a window (receiver health's ±24 h)
        # at its last day could read sealed-period rows
        raise ValueError(f"the split ends {split[1]}, inside the sealed period (from {sealed_from})")
    guard.required(client)
    effect.check(client, sealed, split)
    root = Path(root)
    opp, health, prov = tier_a.load_queries(core_dir)
    evidence_sql = (Path(core_dir) / EVIDENCE).read_text()
    prov["queries"][EVIDENCE] = hashlib.sha256(evidence_sql.encode()).hexdigest()
    reads_only_keys(opp, health, evidence_sql)
    # candidate pairs (contract): a transmitter heard on allowed paths still pairs with every listening receiver, so
    # a pair on a sealed path is dropped here, before it is a trial; a pair whose square is unknown can't be shown
    # to be off a sealed path, so it is dropped too (it is unknown for scoring anyway)
    # and a pair with an end no station can be named for (no transmitter code, no receiver device) can't be shown to
    # be unsealed by the output check, so it is dropped as well; a receiver the registry only knows from excluded data
    # would have no device either, had the registry been built without it (registry_effect.py)
    def trial_query(db):
        pairs = (f"o.tx_code IS NOT NULL AND o.rx_device IS NOT NULL AND o.tx_grid IS NOT NULL AND o.rx_grid IS NOT NULL AND "
                 f"{BLOCK_SQL('assumeNotNull(o.tx_grid)', 'assumeNotNull(o.rx_grid)')} NOT IN {db}.sealed_blocks "
                 f"AND assumeNotNull(o.rx_device) NOT IN {db}.unplaced_devices")
        return tier_a.build_query(opp, health, where=pairs)

    # each start works in a database of its own name (resume.Journal.scratch); the hash recorded is of the query as
    # written for `work`, which is the same at every start
    query_sha256 = hashlib.sha256(trial_query(work).encode()).hexdigest()
    lookup = hashlib.sha256(manifest.canonical([sorted(site_group.items()), sorted(device_site.items())])).hexdigest()
    with resume.Journal(root) as journal:
        held = inputs(client, days, split)
        done = journal.begin({
            "part": "tier_a", "run": client.run, "spec_version": spec_version, "days": [str(d) for d in days], "split": [str(d) for d in split],
            "query_sha256": query_sha256, "code_sha256": resume.code_sha256(), **prov,
            "sealed_sha256": sealed.fingerprint(), "registry_check": effect.manifest(),
            "unplaced_sha256": hashlib.sha256(manifest.canonical(sorted(effect.unplaced))).hexdigest(),
            "station_lookup_sha256": lookup, "inputs": held}, [tier_a.day_path(root, d) for d in days])
        db, earlier = journal.scratch(work)
        for old in earlier:                                 # what an earlier start left; this extract's own names
            client.command(f"DROP DATABASE IF EXISTS {old}")
        if len(done) < len(days):
            prepare_work(client, effect.unplaced, db)
        query = trial_query(db)
        databases = dict(tier_a.DATABASES, wd_db=db, ev_db=db, silver_db=db, link_db=db)
        for day in days:
            if str(day) in done:
                continue
            client.before(day, root)
            removed = load_day(client, sealed, day, split, evidence_sql, db)
            left = check_inputs(client, db)
            if any(left):
                raise RuntimeError(f"{day}: sealed rows left in the working copies "
                                   f"(wd, noise, silver, evidence, wd rejects): {left}")
            path, rows, counts = tier_a.extract_day(client, root, day, split, query, databases)
            forbidden = check_trials(path, sealed, site_group, device_site, effect.unplaced)
            if any(forbidden):
                path.unlink()
                raise RuntimeError(f"{day}: trials with a sealed transmitter, receiver or path, or an unplaced receiver: {forbidden}")
            changed = resume.moved(held, inputs(client, [day], split))
            if changed:
                path.unlink()
                raise RuntimeError(f"{day}: the inputs changed while it was built, so it is not kept: {', '.join(changed[:8])}")
            journal.record(str(day), path, rows, dict(counts, **removed))
        client.command(f"DROP DATABASE IF EXISTS {db}")
        changed = resume.moved(held, inputs(client, days, split))
        if changed:
            raise RuntimeError(f"the inputs changed during the build, so it is not frozen: {', '.join(changed[:8])}")
        per_day = {str(d): journal.units[str(d)]["counts"] for d in days}
        totals = {k: sum(c[k] for c in per_day.values()) for k in ("decoded", "not_decoded", "unknown",
                                                                    "no_health_row", "frequency_missing")}
        info = {"days": [str(d) for d in days], "split": [str(split[0]), str(split[1])], "trials": totals,
                "per_day": per_day, "sealed_exclusions": {"spec_sha256": sealed.checksum, "seed": sealed.seed,
                                                           "stations": len(sealed.groups), "path_blocks": len(sealed.blocks),
                                                           "applied": "upstream: rows removed before evidence and trials"},
                "registry_check": effect.manifest(), "inputs": held,
                **prov}
        return manifest.write(root, part="tier_a", spec_version=spec_version, silver={},
                              query_sha256=query_sha256, files=journal.files(), extra=info)
