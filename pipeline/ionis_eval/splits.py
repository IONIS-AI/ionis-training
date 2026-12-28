"""The split primitives of the evaluation design (pipeline/ionis_eval/SPLITS.md).

Time roles, path blocks, seeded draws and the exclusion-specification file. The harness never labels rows of a
finished extract: it writes exclusion specifications, which E2 applies upstream (SPLITS.md, "The principle").
Station grouping, the DXpedition folds and the sealed guard build on these.

Threat model: the inputs come from this pipeline and from JSON files, so the checks guard against honest mistakes
(a wrong type, a reversed path, a reread file, a changed constant), with exact built-in types required wherever a
value reaches a hash. Hostile Python objects (metaclasses or subclasses overriding equality or arithmetic) are out
of scope: anyone who can pass those can edit this file.
"""

import datetime as dt
import hashlib
import json
import re

# ── Time roles (SPLITS.md §2; plan M0) ────────────────────────────────────────────────────────────────

# Exclusive UTC midnights, so no fraction of a second can fall between two roles.
BUFFER_FROM = dt.datetime(2025, 11, 16, tzinfo=dt.timezone.utc)     # training is everything before
DEV_FROM = dt.datetime(2025, 11, 30, tzinfo=dt.timezone.utc)
SEALED_FROM = dt.datetime(2026, 6, 1, tzinfo=dt.timezone.utc)


_PLAIN = (str, int, float, bool, type(None), list, tuple, dict, set, frozenset, dt.datetime)


def _plain(obj):
    """Every value that reaches a hash or a specification must be of an exact built-in type, checked once,
    recursively: a subclass can print, serialise or iterate differently from how it hashes."""
    if type(obj) not in _PLAIN:
        raise ValueError(f"plain built-in types only, not {type(obj).__name__}")
    if type(obj) is dict:
        for k, v in obj.items():
            _plain(k)
            _plain(v)
    elif type(obj) in (list, tuple, set, frozenset):
        for v in obj:
            _plain(v)
    return obj


def _utc(t):
    if type(t) is not dt.datetime or t.tzinfo is None or t.utcoffset() is None:
        raise ValueError("times must be timezone-aware datetimes (a zone with no offset would read as host-local)")
    return t.astimezone(dt.timezone.utc)


def time_role(t):
    """'training', 'buffer', 'development' or 'sealed' for a UTC time."""
    t = _utc(t)
    if t < BUFFER_FROM:
        return "training"
    if t < DEV_FROM:
        return "buffer"
    if t < SEALED_FROM:
        return "development"
    return "sealed"


def constants_checksum():
    """Checksum of the time constants, recorded in every specification so a changed date cannot pass unnoticed."""
    s = "|".join(x.isoformat() for x in (BUFFER_FROM, DEV_FROM, SEALED_FROM))
    return hashlib.sha256(s.encode()).hexdigest()


# ── Path blocks (SPLITS.md §3; workflow §11.2) ────────────────────────────────────────────────────────

_GRID = re.compile(r"^[A-R]{2}[0-9]{2}([A-X]{2})?$")


def field_block(grid):
    """The 2×2-field block of a Maidenhead locator: (longitude field // 2, latitude field // 2), 40° × 20°."""
    if type(grid) is not str or not _GRID.match(grid.upper()):
        raise ValueError(f"not a Maidenhead locator: {grid!r}")
    g = grid.upper()
    return ((ord(g[0]) - 65) // 2, (ord(g[1]) - 65) // 2)


def path_block(tx_grid, rx_grid):
    """The unordered pair of the two ends' 2×2-field blocks: A→B and B→A are one block."""
    a, b = field_block(tx_grid), field_block(rx_grid)
    return (a, b) if a <= b else (b, a)


# ── Seeded, deterministic draws (SPLITS.md §3–4) ───────────────────────────────────────────────────────

def _key_bytes(key):
    """One encoding for a key however it is held: a path block is the same key as a tuple or as the list JSON
    returns, so an assignment never changes on a round trip through a specification file."""
    _plain(key)
    return json.dumps(_canon(key), sort_keys=True, separators=(",", ":")).encode()


def _unit(key, seed, purpose):
    """A number in [0, 1) fixed by (purpose, seed, key): no ordering or Python hash randomness involved."""
    if type(seed) is not int:                 # a plain int: a subclass could print differently than it stores
        raise ValueError("the seed must be a plain integer")
    h = hashlib.sha256(f"{purpose}|{seed}|".encode() + _key_bytes(key)).digest()
    return int.from_bytes(h[:8], "big") / 2 ** 64


def unit_key(kind, key):
    """The one canonical form of a unit: a station group is a string; a path block is an unordered pair of
    field blocks, its ends sorted, however it was written or stored."""
    if type(kind) is not str:                 # plain types only: a str or int subclass (an enum) can print
        raise ValueError("the unit kind must be a plain string")   # one way and hash another
    if kind == "station":
        if type(key) is not str or not key:
            raise ValueError(f"a station group id is a non-empty string: {key!r}")
        return key
    if kind == "path":
        try:
            if type(key) not in (list, tuple) or len(key) != 2:
                raise TypeError
            for end in key:       # a field block: exactly two integers, each 0..8 (18 fields // 2)
                if type(end) not in (list, tuple) or len(end) != 2 or any(type(v) is not int or not 0 <= v <= 8 for v in end):
                    raise TypeError
            a, b = (tuple(end) for end in key)
        except (TypeError, ValueError):
            raise ValueError(f"a path block is a pair of field blocks: {key!r}") from None
        if len(a) != 2 or len(b) != 2:
            raise ValueError(f"a path block is a pair of field blocks: {key!r}")
        return (a, b) if a <= b else (b, a)
    raise ValueError(f"unit kind must be 'station' or 'path': {kind!r}")


def in_sealed(kind, key, seed, share=0.10):
    """Whether a unit (a station group or path block) is in the sealed set: decided by the key alone, so a unit
    first seen later is assigned by the same rule (SPLITS.md §3)."""
    if type(share) is not float or not 0 < share < 1:
        raise ValueError("share must lie strictly between 0 and 1")
    return _unit(unit_key(kind, key), seed, f"sealed-{kind}") < share


def fold_of(kind, key, seed, k=5):
    """The development fold (0 … k−1) of a unit, by the same seeded rule."""
    if type(k) is not int or k < 2:
        raise ValueError("k must be an integer of at least 2")
    return min(int(_unit(unit_key(kind, key), seed, f"fold-{kind}") * k), k - 1)


# ── Time blocks for path and station folds (SPLITS.md §4) ─────────────────────────────────────────────

def time_blocks(start, end, n=10, buffer_days=14):
    """Cut [start, end] into n contiguous blocks; fold k holds out blocks k and k + n/2, each with its buffer.

    Returns, per fold, the held-out windows and the buffer windows (both removed from fitting; only the
    held-out windows are scored). Refuses a period too short to leave every block longer than its buffers.
    """
    start, end = _utc(start), _utc(end)
    if type(buffer_days) is not int or buffer_days < 1:
        raise ValueError("buffer_days must be a whole number of days, at least 1: the buffer separates fitting from scoring")
    if type(n) is not int or n % 2 or n < 4:
        raise ValueError("n must be an even number of at least 4 (with 2, a fold holds out everything)")
    span = (end - start) / n
    buf = dt.timedelta(days=buffer_days)
    if span <= 2 * buf:
        raise ValueError(f"blocks of {span} are not longer than two {buffer_days}-day buffers")
    edges = [start + i * span for i in range(n)] + [end]
    folds = []
    for k in range(n // 2):
        held, buffers = [], []
        for b in (k, k + n // 2):
            lo, hi = edges[b], edges[b + 1]
            held.append((lo, hi))
            buffers.append((max(start, lo - buf), lo))
            buffers.append((hi, min(end, hi + buf)))
        folds.append({"held_out": held, "buffers": [w for w in buffers if w[0] < w[1]]})
    return folds


# ── The exclusion specification (SPLITS.md, "The principle") ──────────────────────────────────────────

SPEC_FIELDS = ("name", "stations", "paths", "time", "time_blocks", "purge", "meta")
META_FIELDS = ("seed", "code_commit", "inputs", "created", "constants")


def _sorted(items):
    return sorted(items, key=lambda v: json.dumps(v, sort_keys=True, separators=(",", ":")))


def _canon(obj):
    if isinstance(obj, dt.datetime):
        return _utc(obj).isoformat()
    if isinstance(obj, (set, frozenset)):
        return _sorted(_canon(x) for x in obj)
    if isinstance(obj, (list, tuple)):
        return [_canon(x) for x in obj]
    if isinstance(obj, dict):
        if not all(isinstance(k, str) for k in obj):
            raise ValueError("dictionary keys must be strings (1 and '1' would otherwise collide)")
        return {k: _canon(v) for k, v in obj.items()}
    return obj


def _canon_spec(spec):
    """Stations and paths are sets whatever container holds them, and each path is an unordered pair."""
    out = _canon(spec)
    for f in ("stations", "paths"):
        if type(spec[f]) not in (list, tuple, set, frozenset):
            raise ValueError(f"{f} must be a list, tuple or set (a one-shot iterator would be emptied by reading)")
    out["stations"] = _sorted({unit_key("station", s) for s in spec["stations"]})
    out["paths"] = _sorted(_canon(sorted({unit_key("path", p) for p in spec["paths"]})))
    return out


def spec_bytes(spec):
    """The canonical bytes of a specification: sorted sets, sorted keys, UTC times, so the same content always
    has the same checksum."""
    _plain(spec)
    missing = [f for f in SPEC_FIELDS if f not in spec]
    extra = [f for f in spec if f not in SPEC_FIELDS]
    if missing or extra:
        raise ValueError(f"specification fields: missing {missing}, unexpected {extra}")
    meta = spec["meta"]
    missing = [f for f in META_FIELDS if f not in meta]
    if missing:
        raise ValueError(f"the specification's provenance is incomplete: {missing}")
    if type(meta["seed"]) is not int:
        raise ValueError("meta.seed must be an integer")
    for f in ("code_commit", "created", "constants"):
        if not isinstance(meta[f], str) or not meta[f]:
            raise ValueError(f"meta.{f} must be a non-empty string")
    try:
        _utc(dt.datetime.fromisoformat(meta["created"]))
    except ValueError:
        raise ValueError("meta.created must be an ISO time with its zone") from None
    if (not isinstance(meta["inputs"], dict) or not meta["inputs"]
            or not all(isinstance(v, str) and v for v in meta["inputs"].values())):
        raise ValueError("meta.inputs must name each input with a non-empty checksum")
    if meta["constants"] != constants_checksum():
        raise ValueError("the specification's time constants differ from this code's")
    return json.dumps(_canon_spec(spec), sort_keys=True, separators=(",", ":")).encode()


def spec_checksum(spec):
    return hashlib.sha256(spec_bytes(spec)).hexdigest()


def _publish(path, data):
    """Create `path` with `data` atomically and without ever replacing an existing file: a unique temporary
    file, then a hard link, which fails if the name exists. Returns False if the name was already taken."""
    import os
    import tempfile
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path) or ".", prefix=".spec-")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        try:
            os.link(tmp, path)
            return True
        except FileExistsError:
            return False
    finally:
        os.unlink(tmp)


def write_spec(path, spec):
    """Write a specification and its checksum file, never replacing a frozen one.

    If the specification exists (another writer won, or an earlier write stopped before its checksum file),
    its content must equal ours, and a missing checksum file is then completed; anything else is refused."""
    data = spec_bytes(spec)
    digest = hashlib.sha256(data).hexdigest()
    import os
    line = f"{digest}  {os.path.basename(path)}\n".encode()
    if os.path.exists(f"{path}.sha256"):              # checked first: never publish beside a foreign checksum
        with open(f"{path}.sha256", "rb") as f:
            if f.read() != line:
                raise ValueError(f"{path}.sha256 belongs to another specification")
    if not _publish(path, data):
        with open(path, "rb") as f:
            if hashlib.sha256(f.read()).hexdigest() != digest:
                raise ValueError(f"{path} exists with different content: a frozen specification is never rewritten")
    if not _publish(f"{path}.sha256", line):
        with open(f"{path}.sha256", "rb") as f:
            if f.read() != line:
                raise ValueError(f"{path}.sha256 does not match the specification")
    dfd = os.open(os.path.dirname(path) or ".", os.O_RDONLY)    # both names are durable before we return
    try:
        os.fsync(dfd)
    finally:
        os.close(dfd)
    return digest


def read_spec(path):
    """Read a specification, verifying it against its checksum file."""
    with open(path, "rb") as f:
        data = f.read()
    with open(f"{path}.sha256") as f:
        want = f.read().split()[0]
    if hashlib.sha256(data).hexdigest() != want:
        raise ValueError(f"{path} does not match its checksum")
    spec = json.loads(data)
    if spec_bytes(spec) != data:      # re-validated: provenance, units, and this code's time constants
        raise ValueError(f"{path} is not in canonical form, or was frozen under other time constants")
    return spec
