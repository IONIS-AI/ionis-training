"""An extract that saves each finished file and picks up where it stopped (V28 first-run plan, step 2).

Beside the extract's directory `root` stands its journal, `root` + `.journal`, never inside it (the manifest lists
every file under `root`). It holds `run.json`, what the extract is being built from, and one record per finished
unit (a day of Tier A, a month of solar): the file, its SHA-256, its rows and its counts. A unit is finished only when
its file has passed its checks, been flushed to disk and then been recorded, in that order.

Calling the same extract again resumes it:
- `run.json` must be exactly what this call would build from: the same days, queries, code, exclusions and registry
  check, **and the same content of every input table, day by day** (`day_content`). Anything else is refused and
  named, because files built from two different inputs would be frozen as one extract.
- a recorded file must still have its recorded checksum; if not, it is refused, not rebuilt over.
- a file with no record, at a path this extract writes, is what a kill left behind: it is deleted and built again. Any
  other file is not ours: it is named and refused, never deleted.

**The inputs are read again after every unit, before it is recorded**, and once more before the manifest is written, so
a unit built while an input changed is never kept, even if the change is later undone. What these reads can't see is a
change made and undone within the minutes one unit takes; silver is not written during a build (plan, rules 5 and 6).

A build's working database gets a new name at every start (`scratch`), so a query left on the server by a lost client
writes into a database nothing reads. One process at a time holds the journal's lock, which the operating system
releases when the process ends, however it ends.
"""

import datetime as dt
import fcntl
import hashlib
import json
import os
import secrets
from pathlib import Path

from . import manifest

CODE = Path(__file__).resolve().parents[1]


def code_sha256():
    """One hash of the pipeline code an extract is built by: every module of ionis_extract and ionis_eval."""
    h = hashlib.sha256()
    for p in sorted([*(CODE / "ionis_extract").glob("*.py"), *(CODE / "ionis_eval").glob("*.py")]):
        h.update(f"{p.relative_to(CODE).as_posix()}\0{manifest.sha256_file(p)}\n".encode())
    return h.hexdigest()


def _flush(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write(path, obj):
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        f.write(manifest.canonical(obj))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    _flush(path.parent)


def differences(old, new, at=""):
    """Where two run descriptions differ, as paths into them."""
    if isinstance(old, dict) and isinstance(new, dict):
        out = []
        for k in sorted(set(old) | set(new)):
            here = f"{at}/{k}"
            out += differences(old[k], new[k], here) if k in old and k in new else [f"{here} (in one only)"]
        return out
    return [] if old == new else [at]


class Journal:
    """The journal of the extract at `root`; use as a context manager, which holds its lock."""

    def __init__(self, root):
        self.root = Path(root)
        self.dir = self.root.with_name(self.root.name + ".journal")

    def __enter__(self):
        if not self.dir.exists() and (self.root / manifest.MANIFEST).exists():
            raise ValueError(f"{self.root} is already frozen: an extract is written once")
        if not self.dir.exists() and self.root.exists() and any(self.root.iterdir()):
            raise ValueError(f"{self.root} is not empty and has no journal: an extract is written into a new directory")
        self.dir.mkdir(parents=True, exist_ok=True)
        self._lock = open(self.dir / "lock", "w")
        try:
            fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self._lock.close()
            raise RuntimeError(f"another process is building {self.root}") from None
        if (self.root / manifest.MANIFEST).exists():
            self._lock.close()
            raise ValueError(f"{self.root} is already frozen: an extract is written once")
        return self

    def __exit__(self, *_):
        self._lock.close()

    def begin(self, run, paths):
        """Start, or resume if this is the same run; `run` is everything the extract is built from and `paths` every
        file it will write. Returns the finished units."""
        run = json.loads(manifest.canonical(run))
        path, units = self.dir / "run.json", self.dir / "units"
        if path.exists():
            diff = differences(json.loads(path.read_bytes()), run)
            if diff:
                raise ValueError(f"{self.root} was started from something else, so it can't be resumed; changed: "
                                 f"{', '.join(diff[:8])}{f' and {len(diff) - 8} more' if len(diff) > 8 else ''}")
        else:
            _write(path, run)
        units.mkdir(exist_ok=True)
        self.root.mkdir(parents=True, exist_ok=True)
        self.units = {p.stem: json.loads(p.read_bytes()) for p in sorted(units.glob("*.json"))}
        for name, u in self.units.items():
            f = self.root / u["path"]
            if not f.is_file() or manifest.sha256_file(f) != u["sha256"]:
                raise ValueError(f"{name}: {f} is missing or is not the file that was recorded")
        kept = {(self.root / u["path"]).resolve() for u in self.units.values()}
        ours = {Path(q) for p in paths for q in (p, Path(p).with_suffix(".parquet.tmp"))}
        ours |= {self.root / manifest.CHECKSUM, self.root / (manifest.MANIFEST + ".tmp")}      # a freeze cut short
        left = [p for p in self.root.rglob("*") if not p.is_dir() and p.resolve() not in kept]
        strange = [str(p.relative_to(self.root)) for p in left if p not in ours]
        if strange:
            raise ValueError(f"{self.root} holds files this extract didn't write: {', '.join(sorted(strange)[:5])}")
        for p in left:
            p.unlink()
        return self.units

    def scratch(self, prefix):
        """(a new working database's name, the names earlier starts used): recorded before anything is created."""
        path = self.dir / "scratch.json"
        earlier = json.loads(path.read_bytes()) if path.exists() else []
        name = f"{prefix}_{secrets.token_hex(4)}"
        _write(path, earlier + [name])
        return name, earlier

    def record(self, unit, path, rows, counts):
        """`unit` is finished: its file is flushed first, then the record is written."""
        path = Path(path)
        _flush(path)
        _flush(path.parent)
        u = {"path": path.relative_to(self.root).as_posix(), "sha256": manifest.sha256_file(path), "rows": int(rows),
             "counts": counts}
        _write(self.dir / "units" / f"{unit}.json", u)
        self.units[unit] = u

    def files(self):
        return {self.root / u["path"]: u["rows"] for u in self.units.values()}


# --- what the inputs hold --------------------------------------------------------------------------------------

# rows, and the sum (mod 2^64) of a hash of each row's every column. The row goes in as one tuple: given separate
# arguments, cityHash64 returns NULL for a row with any NULL in it, and the sum would skip the row
_HASH = "count(), toString(sum(cityHash64(tuple(*))))"


def _months(days):
    out = {}
    for d in sorted(set(days)):
        out.setdefault((d.year, d.month), []).append(d)
    return out.values()


def day_content(client, table, column, days):
    """{day: [rows, content]} of `table` for each of `days`, by the UTC day of `column`; a day with no rows is [0, "0"]."""
    out = {str(d): [0, "0"] for d in sorted(set(days))}
    for month in _months(days):
        for d, n, h in client.query(
                f"SELECT toString(toDate({column})) AS d, {_HASH} FROM {table} WHERE toDate({column}) IN {{days:Array(Date)}} "
                f"AND {column} >= toDateTime({{lo:Date}}, 'UTC') AND {column} < toDateTime({{hi:Date}}, 'UTC') + INTERVAL 1 DAY "
                f"GROUP BY d", parameters={"days": month, "lo": month[0], "hi": month[-1]}).result_rows:
            out[d] = [int(n), h]
    return out


def content(client, table, where="1", **parameters):
    """[rows, content] of the rows of `table` that `where` selects."""
    n, h = client.query(f"SELECT {_HASH} FROM {table} WHERE {where}", parameters=parameters).result_rows[0]
    return [int(n), h]


def server(client):
    """What on the server shapes an extract besides its tables: the version, and the SQL functions the queries call."""
    return {"clickhouse": client.query("SELECT version()").result_rows[0][0],
            "functions": {n: hashlib.sha256(q.encode()).hexdigest() for n, q in client.query(
                "SELECT name, create_query FROM system.functions WHERE origin = 'SQLUserDefined' AND name LIKE 'ionis%' "
                "ORDER BY name").result_rows}}


def moved(held, now):
    """Where `now`, the inputs read again for all or some of the days, differs from `held`."""
    return [f"{at}" for t in now for at in (
        [f"/{t}/{d}" for d in now[t] if held[t].get(d) != now[t][d]] if isinstance(now[t], dict) and t in held
        else differences(held.get(t), now[t], f"/{t}"))]


def span(days, split, each_side=1):
    """`days` and the days each side of them, inside the split."""
    out = {d + dt.timedelta(days=i) for d in days for i in range(-each_side, each_side + 1)}
    return sorted(d for d in out if split[0] <= d <= split[1])
