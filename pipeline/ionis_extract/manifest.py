"""The extract's manifest: what a frozen extract holds, and the check that it still holds it.

Implements the E2 contract's "Frozen and recorded": one directory per extract, Parquet files, and a manifest
naming the spec version, the silver tables read and their row counts, the settling cut, the split and its
exclusion checksums, and the SHA-256 and row count of every file. A run names its extract by the manifest's
own checksum (`MANIFEST.sha256`), and `verify` refuses an extract whose manifest or any file no longer matches.

Threat model, as in ionis_eval: honest inputs from this pipeline. The checksums catch a changed, truncated or
missing file and a run pointed at the wrong extract; they are not a defence against someone rewriting both a
file and the manifest.
"""

import datetime as dt
import hashlib
import json
import os
from pathlib import Path

FORMAT = "ionis-extract/1"
MANIFEST = "manifest.json"
CHECKSUM = "MANIFEST.sha256"
_CHUNK = 1 << 20
FINDER = ".DS_Store"      # macOS Finder writes one into any folder it shows. It is never data, so its presence isn't a change


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(_CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def canonical(obj):
    """The manifest's bytes: sorted keys, no whitespace, so the same content always has the same checksum."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def file_rows(path):
    """A Parquet file's row count from its own metadata; None for any other file."""
    if not str(path).endswith(".parquet"):
        return None
    import duckdb
    con = duckdb.connect()
    try:
        return con.execute("SELECT coalesce(sum(num_rows), 0) FROM parquet_file_metadata(?)", [str(path)]).fetchone()[0]
    finally:
        con.close()


def _relative(root, path):
    rel = Path(path).resolve().relative_to(Path(root).resolve())
    if rel.parts[0] in (MANIFEST, CHECKSUM):
        raise ValueError(f"{rel} is the manifest itself, not a data file")
    return rel.as_posix()


def write(root, *, part, spec_version, silver, query_sha256, files, extra=None):
    """Write `manifest.json` and `MANIFEST.sha256` into `root` and return the manifest's checksum.

    `files` maps each data file (inside root) to its row count; every file under root must be listed, so a
    stray file can't ride along unrecorded, and a Parquet file's count is read from the file itself, never taken
    on trust. `silver` maps table name to the row count read."""
    root = Path(root)
    listed = {_relative(root, p): int(n) for p, n in files.items()}
    present = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()} - {MANIFEST, CHECKSUM}
    if present != set(listed):
        raise ValueError(f"files under {root} and the files listed differ: "
                         f"unlisted {sorted(present - set(listed))[:5]}, missing {sorted(set(listed) - present)[:5]}")
    if not spec_version or not query_sha256:
        raise ValueError("spec_version and query_sha256 are required")
    for p, n in listed.items():
        actual = file_rows(root / p)
        if actual is not None and actual != n:
            raise ValueError(f"{p} holds {actual} rows, not the {n} given")
    m = {
        "format": FORMAT,
        "part": part,
        "spec_version": spec_version,
        "created_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "silver": dict(sorted(silver.items())),
        "query_sha256": query_sha256,
        "files": [{"path": p, "rows": listed[p], "sha256": sha256_file(root / p)} for p in sorted(listed)],
        "rows": sum(listed.values()),
    }
    if extra:
        clash = set(extra) & set(m)
        if clash:
            raise ValueError(f"extra fields may not replace {sorted(clash)}")
        m.update(extra)
    body = canonical(m)
    digest = hashlib.sha256(body).hexdigest()
    # manifest.json appears last, and whole: an extract that has one is frozen, and one cut short here has none
    tmp = root / (MANIFEST + ".tmp")
    for path, data in ((tmp, body + b"\n"), (root / CHECKSUM, (digest + "\n").encode())):
        with open(path, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
    os.replace(tmp, root / MANIFEST)
    fd = os.open(root, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    return digest


def verify(root, expected=None):
    """The manifest, if the extract under `root` is exactly what it records; otherwise ValueError.

    With `expected`, the manifest's checksum must also equal it: that is how a run refuses the wrong extract."""
    root = Path(root)
    body = (root / MANIFEST).read_bytes()
    m = json.loads(body)
    if m.get("format") != FORMAT:
        raise ValueError(f"not an {FORMAT} manifest: {m.get('format')!r}")
    digest = hashlib.sha256(canonical(m)).hexdigest()
    if body.rstrip(b"\n") != canonical(m):
        raise ValueError("manifest.json is not in canonical form: it was edited by hand")
    if (root / CHECKSUM).read_text().strip() != digest:
        raise ValueError("MANIFEST.sha256 does not match manifest.json")
    if expected is not None and digest != expected:
        raise ValueError(f"this extract is {digest}, not the {expected} the run names")
    listed = {f["path"] for f in m["files"]}
    present = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file() and p.name != FINDER} - {MANIFEST, CHECKSUM}
    if present != listed:
        raise ValueError(f"files differ from the manifest: unlisted {sorted(present - listed)[:5]}, "
                         f"missing {sorted(listed - present)[:5]}")
    for f in m["files"]:
        if sha256_file(root / f["path"]) != f["sha256"]:
            raise ValueError(f"{f['path']} has changed since the extract was frozen")
        actual = file_rows(root / f["path"])
        if actual is not None and actual != f["rows"]:
            raise ValueError(f"{f['path']} holds {actual} rows, not the {f['rows']} recorded")
    if sum(f["rows"] for f in m["files"]) != m["rows"]:
        raise ValueError("the manifest's row total does not equal its files' rows")
    return m
