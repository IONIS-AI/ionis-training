"""The station registry's invariance check (E2 contract, "The station registry").

Would the whole-history registry (station.site, station.device) group, key, place or grade its training stations
differently if it had been built without a materialisation's exclusions: the sealed stations and paths, and
everything after its time boundary?

**The registry's own code answers it.** ionis-core's scripts/silver/station.site/evidence.sql and build.sql run here
word for word; no rule is written again. What differs from production is only what is stored between them: production
keeps one evidence row per station end per spot (35 billion), and this keeps, per UTC day, the first and last time of
each distinct evidence row (source, end, callsign, locator, receiver id, flags). build.sql reads nothing from the
evidence but those fields, the distinct days and the first and last times, so every column it writes is the same
except `n_rows` (and `ref` in its end codes), which are not compared.

Two builds, each in its own scratch database:

- **control**: the whole history, nothing removed, seeded from the version before. It must equal the published
  registry, ids included (`control_diff`). Until it does, the other build proves nothing.
- **masked**: evidence only up to the cutoff, read through views that leave out every spot with a sealed end or on a
  sealed path, both ends of it, as exclusion.load_day does. `compare` sets it against the published registry.

Known second-order effect, as in exclusion.py: wspr.silver's stored flags (`receiver_multi_field`) were decided with
sealed rows present.

Every statement is memory-capped, one day at a time, and a build resumes at the first day not done. Run this on
another machine than the database's: the comparison holds the whole registry in memory.
"""

import collections
import datetime as dt
import hashlib
import json
import os
import re
from pathlib import Path

from ionis_eval import grouping, splits

from .exclusion import BLOCK_SQL

SCRIPTS = "scripts/silver/station.site"
SETTINGS = {"max_memory_usage": 16_000_000_000, "max_threads": 8, "max_bytes_before_external_group_by": 6_000_000_000,
            "max_bytes_before_external_sort": 6_000_000_000}
FIRST_DAY = dt.date(2008, 3, 1)
FLAGS = "in_silver, placeholder_receiver, receiver_multi_field, rx_grid_from_tx, tx_hashed, linked_to_hashed"
KEY = f"source, role, callsign, locator, rx_id, {FLAGS}"
SITE = "site_id, callsign, square, locator, locators, status, first_seen, last_seen, n_days, sources"
DEVICE = "device_id, site_id, rx_sign, rx_id, status, first_seen, last_seen, n_days"

_TOKEN = re.compile(r"'(?:[^'\\]|\\.)*'|--[^\n]*|;|[^';-]+|-")


def statements(sql):
    """A script's statements: split at each semicolon outside a string or comment, comments dropped."""
    out, cur = [], []
    for tok in _TOKEN.findall(sql):
        if tok == ";":
            out.append("".join(cur).strip())
            cur = []
        elif not tok.startswith("--"):
            cur.append(tok)
    if "".join(cur).strip():
        raise ValueError("the script's last statement has no terminating semicolon")
    return [s for s in out if s]


def _name(db):
    """A database name, checked before it is written into SQL (a view's definition can't take a parameter)."""
    if type(db) is not str or not re.fullmatch(r"[a-z][a-z0-9_]*", db):
        raise ValueError(f"not a database name: {db!r}")
    return db


class Build:
    """One registry build in scratch database `work` (and `work`_feed, which holds one day at a time)."""

    def __init__(self, client, core_dir, work, src="wspr", settings=None):
        if not re.fullmatch(r"e2_[a-z0-9_]+", work):
            raise ValueError(f"the scratch database must be named e2_...: {work!r}")
        self.c, self.work, self.feed, self.src = client, work, work + "_feed", _name(src)
        self.settings = {**SETTINGS, **(settings or {})}
        self.sql = {n: (Path(core_dir) / SCRIPTS / f"{n}.sql").read_text() for n in ("ddl", "evidence", "build")}
        self.sha256 = {n: hashlib.sha256(s.encode()).hexdigest() for n, s in self.sql.items()}

    def _do(self, q, **params):
        self.c.command(q, parameters=params or None, settings=self.settings)

    def _rows(self, q, **params):
        return self.c.query(q, parameters=params or None, settings=self.settings).result_rows

    def _script(self, name, **params):
        for s in statements(self.sql[name]):
            self._do(s, **params)

    def prepare(self, sealed=None):
        """The scratch tables. `sealed` (exclusion.Sealed) makes the inputs views without its spots."""
        w, f, src = self.work, self.feed, self.src
        self.sealed = sealed
        for d in (w, f):
            self._do(f"CREATE DATABASE IF NOT EXISTS {d}")
        # what this scratch database is, settled before anything else is made: a resume with other scripts, other
        # inputs or another sealed set is refused
        want = [("source", src), ("sealed", sealed.checksum if sealed else "")] + sorted(self.sha256.items())
        self._do(f"CREATE TABLE IF NOT EXISTS {w}.made_from (what String, value String) ENGINE = MergeTree ORDER BY what")
        have = sorted(map(tuple, self._rows(f"SELECT what, value FROM {w}.made_from")))
        if not have:
            self.c.insert(f"{w}.made_from", want, column_names=["what", "value"])
        elif have != sorted(want):
            raise ValueError(f"{w} was started with other scripts, inputs or another sealed set: drop it first")
        self._script("ddl", db=w)
        self._do(f"CREATE TABLE IF NOT EXISTS {w}.days_done (day Date, ends UInt64) ENGINE = MergeTree ORDER BY day")
        # evidence.sql writes into a table that keeps nothing; the view keeps each block's distinct rows
        self._do(f"CREATE TABLE IF NOT EXISTS {f}.site_evidence AS {w}.site_evidence ENGINE = Null")
        self._do(f"CREATE TABLE IF NOT EXISTS {f}.ends ENGINE = MergeTree ORDER BY (source, role, callsign) EMPTY AS "
                 f"SELECT {KEY}, min(time) AS t0, max(time) AS t1, count() AS n FROM {w}.site_evidence GROUP BY {KEY}")
        self._do(f"CREATE MATERIALIZED VIEW IF NOT EXISTS {f}.to_ends TO {f}.ends AS "
                 f"SELECT {KEY}, min(time) AS t0, max(time) AS t1, count() AS n FROM {f}.site_evidence GROUP BY {KEY}")
        silver = wd = "true"
        if sealed:
            self._do(f"CREATE TABLE IF NOT EXISTS {f}.sealed_calls (call String) ENGINE = MergeTree ORDER BY call")
            self._do(f"CREATE TABLE IF NOT EXISTS {f}.sealed_blocks (code UInt16) ENGINE = MergeTree ORDER BY code")
            self._do(f"TRUNCATE TABLE {f}.sealed_calls")
            self._do(f"TRUNCATE TABLE {f}.sealed_blocks")
            if sealed.blocks:
                self.c.insert(f"{f}.sealed_blocks", [[b] for b in sorted(sealed.blocks)], column_names=["code"])
            self._known = set()
            path = f"{BLOCK_SQL('toString(tx_grid)', 'toString(rx_grid)')} NOT IN {f}.sealed_blocks"
            silver, wd = (f"toString(tx_call) NOT IN {f}.sealed_calls AND toString({rx}) NOT IN {f}.sealed_calls AND {path}"
                          for rx in ("rx_call", "rx_sign"))
        self._do(f"CREATE OR REPLACE VIEW {f}.silver AS SELECT * FROM {src}.silver WHERE {silver}")
        self._do(f"CREATE OR REPLACE VIEW {f}.wsprdaemon_silver AS SELECT * FROM {src}.wsprdaemon_silver WHERE {wd}")

    def _seal(self, day):
        """Every name reported on `day`, judged by the frozen set in Python, as exclusion.load_day judges it."""
        names = {r[0] for r in self._rows(
            f"SELECT DISTINCT c FROM (SELECT toString(tx_call) AS c FROM {self.src}.silver WHERE toDate(timestamp) = {{d:Date}}"
            f" UNION ALL SELECT toString(rx_call) FROM {self.src}.silver WHERE toDate(timestamp) = {{d:Date}}"
            f" UNION ALL SELECT toString(tx_call) FROM {self.src}.wsprdaemon_silver WHERE toDate(time) = {{d:Date}}"
            f" UNION ALL SELECT toString(rx_sign) FROM {self.src}.wsprdaemon_silver WHERE toDate(time) = {{d:Date}})", d=day)}
        new = names - self._known
        bad = sorted(n for n in new if self.sealed.call(n))
        if bad:
            self.c.insert(f"{self.feed}.sealed_calls", [[n] for n in bad], column_names=["call"])
        self._known |= new

    def day(self, day):
        """One UTC day's evidence, summarised. Returns the station ends it read."""
        w, f = self.work, self.feed
        if self._rows(f"SELECT count() FROM {w}.days_done WHERE day = {{d:Date}}", d=day)[0][0]:
            return None
        if self.sealed:
            self._seal(day)
        self._do(f"TRUNCATE TABLE {f}.ends")
        self._script("evidence", db=f, src=self.src, silver_db=f, wd_db=f, link_db=self.src, day_from=day, day_to=day)
        got = self._rows(f"SELECT sum(n) FROM {f}.ends")[0][0]
        want = 2 * self._rows(f"SELECT (SELECT count() FROM {f}.silver WHERE toDate(timestamp) = {{d:Date}})"
                              f" + (SELECT count() FROM {f}.wsprdaemon_silver WHERE toDate(time) = {{d:Date}})", d=day)[0][0]
        if got != want:                  # production's own check: one evidence row per end of every accepted row
            raise RuntimeError(f"{day}: {got} evidence rows for {want} silver ends")
        # a day stopped between its rows and its record is taken back out first
        if self._rows(f"SELECT count() FROM {w}.site_evidence WHERE toDate(time) = {{d:Date}}", d=day)[0][0]:
            self.c.command(f"ALTER TABLE {w}.site_evidence DELETE WHERE toDate(time) = {{d:Date}}", parameters={"d": day},
                           settings={**self.settings, "mutations_sync": 2})
        self._do(f"INSERT INTO {w}.site_evidence (ref, time, {KEY}) "
                 f"SELECT 0, arrayJoin(arrayDistinct([min(t0), max(t1)])), {KEY} FROM {f}.ends GROUP BY {KEY}")
        self.c.insert(f"{w}.days_done", [[day, got]], column_names=["day", "ends"])
        return got

    def build(self, last, first=FIRST_DAY, seed_version=0, station="station"):
        """build.sql over the days first..last, every one of which must be done."""
        w, n = self.work, (last - first).days + 1
        days = self._rows(f"SELECT count(), uniqExact(day), min(day), max(day) FROM {w}.days_done")[0]
        if tuple(days) != (n, n, first, last):
            raise ValueError(f"{w} holds {days[1]} days, {days[2]} to {days[3]}, not the {n} from {first} to {last}")
        # build.sql reads every evidence row, so none may be from a day stopped before its record
        stray = self._rows(f"SELECT groupUniqArray(toDate(time)) FROM {w}.site_evidence "
                           f"WHERE toDate(time) NOT IN (SELECT day FROM {w}.days_done)")[0][0]
        if stray:
            raise ValueError(f"{w} holds evidence of days not recorded as done: {sorted(stray)[:5]}; run those days again")
        station = _name(station)
        for t in ("site", "device", "site_end_code"):
            self._do(f"TRUNCATE TABLE {w}.{t}")
        if seed_version:
            for t in ("site", "device"):
                self._do(f"INSERT INTO {w}.{t} SELECT * FROM {station}.{t} WHERE registry_version = {{v:UInt32}}", v=seed_version)
                if not self._rows(f"SELECT count() FROM {w}.{t}")[0][0]:
                    raise ValueError(f"{station}.{t} no longer holds version {seed_version}: the control can't be seeded")
        version = seed_version + 1
        for s in statements(self.sql["build"]):
            self.c.command(s, parameters={"db": w, "version": version, "built_at": "2000-01-01 00:00:00"},
                           settings={**self.settings, "max_partitions_per_insert_block": 0})
        return version

    def control_diff(self, version, station="station"):
        """Rows of this build and of the published registry's `version` that the other doesn't hold, every column
        but n_rows and built_at: all zero, or the control has failed."""
        out, station = {}, _name(station)
        for t, cols in (("site", SITE), ("device", DEVICE)):
            a, b = (f"SELECT {cols} FROM {d}.{t} WHERE registry_version = {{v:UInt32}}" for d in (self.work, station))
            out[t] = {"built": self._rows(f"SELECT count() FROM ({a})", v=version)[0][0],
                      "published": self._rows(f"SELECT count() FROM ({b})", v=version)[0][0],
                      "only_built": self._rows(f"SELECT count() FROM ({a} EXCEPT {b})", v=version)[0][0],
                      "only_published": self._rows(f"SELECT count() FROM ({b} EXCEPT {a})", v=version)[0][0]}
        return out

    def drop(self):
        for d in (self.feed, self.work):
            self._do(f"DROP DATABASE IF EXISTS {d}")


def read_registry(client, db, version, settings=None):
    """({(callsign, square): (locators, status)}, {(rx_sign, rx_id, square)}) of a registry's live sites and devices."""
    s, db = settings or SETTINGS, _name(db)
    sites = {(c, q): (tuple(l), st) for c, q, l, st in client.query(
        f"SELECT callsign, toString(square), locators, toString(status) FROM {db}.site "
        f"WHERE registry_version = {{v:UInt32}} AND status != 'withdrawn'", parameters={"v": version}, settings=s).result_rows}
    devs = {tuple(r) for r in client.query(
        f"SELECT d.rx_sign, d.rx_id, toString(s.square), s.callsign FROM {db}.device AS d ALL INNER JOIN {db}.site AS s "
        f"ON s.site_id = d.site_id AND s.registry_version = d.registry_version "
        f"WHERE d.registry_version = {{v:UInt32}} AND d.status = 'active'", parameters={"v": version}, settings=s).result_rows}
    return sites, devs


def groups_of(sites):
    """{(callsign, square): group}, by ionis_eval.grouping as the splits use it."""
    keys = sorted(sites)
    g = grouping.build_groups([{"site_id": i, "callsign": k[0], "square": k[1], "locators": sites[k][0], "status": sites[k][1]}
                               for i, k in enumerate(keys, start=1)])["group"]
    return {keys[i - 1]: grp for i, grp in g.items()}


def partition_diff(a, b, keys):
    """The `keys` whose group in `a`, restricted to `keys`, has other members than in `b`: the partitions compared
    up to relabelling."""
    canon = {}

    def members(m):
        out = collections.defaultdict(set)
        for k in keys:
            if k in m:
                out[m[k]].add(k)
        # one set per group, shared by its members and interned across both partitions: a set per key is quadratic
        # in group size, and took the database host out of memory on 2026-12-30
        sets = {g: canon.setdefault(fs, fs) for g, fs in ((g, frozenset(s)) for g, s in out.items())}
        return {k: sets[m[k]] for k in keys if k in m}
    ma, mb = members(a), members(b)
    return {k for k in keys if ma.get(k) is not mb.get(k)}


def _assignment(group, seed):
    return splits.in_sealed("station", group, seed), splits.fold_of("station", group, seed)


def compare(masked, published, seed):
    """What the exclusions change for the training stations (the masked registry's sites): each a set or a count, so
    the extract can act on the stations and not only on a total.

    `reassigned` is apart from `grouped_differently`: a group is named by its smallest identity, and that name decides
    the sealed set and the folds (splits.in_sealed, splits.fold_of), so a group that only changes its name can move.
    `devices_without_site` are published receivers whose whole site the masked registry lacks: seen only in excluded
    or later spots. One that has noise rows in the training period would still make trials there, so the extract
    must look for them among its listening receivers."""
    (ms, md), (ps, pd) = masked, published
    keys = set(ms)
    gm, gp = groups_of(ms), groups_of(ps)
    both = keys & set(ps)
    renamed = {k for k in both if gm[k] != gp[k]}
    status = collections.Counter((ms[k][1], ps[k][1]) for k in both if ms[k][1] != ps[k][1])
    return {"training_sites": len(keys), "sites_not_published": keys - set(ps),
            "grouped_differently": partition_diff(gm, gp, keys),
            "reassigned": {k for k in renamed if _assignment(gm[k], seed) != _assignment(gp[k], seed)},
            "status_changed": dict(status),
            "locators_changed": {k for k in both if ms[k][0] != ps[k][0]},
            "devices_only_masked": md - pd,
            "devices_only_published": {d for d in pd - md if (d[3], d[2]) in keys},
            "devices_without_site": {d for d in pd if (d[3], d[2]) not in keys}}


def write_result(path, diff, *, published_version, spec_sha256, first, last):
    """`compare`'s result as registry_effect.py reads it, with what it is a result of: the published registry's
    version, the sealed set and the evidence days. Private (0600, never replacing a file): it names sealed
    receivers. Returns the file's checksum."""
    out = {k: sorted(map(list, v)) if isinstance(v, (set, frozenset)) else v for k, v in diff.items()}
    out["status_changed"] = {f"{a} -> {b}": n for (a, b), n in sorted(diff["status_changed"].items())}
    out.update(published_version=published_version, spec_sha256=spec_sha256, days=[str(first), str(last)])
    data = json.dumps(out, sort_keys=True).encode()
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as f:
        f.write(data)
    return hashlib.sha256(data).hexdigest()
