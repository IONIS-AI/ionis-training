"""Known answers for ionis_extract.manifest: an extract verifies, and every way it can stop matching is refused.

Run from pipeline/:  uv run python tests/test_extract_manifest.py
"""

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ionis_extract import manifest as M  # noqa: E402

failures = []


def check(name, got, want):
    ok = got == want
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {got!r} (want {want!r})")
    if not ok:
        failures.append(name)


def refused(name, fn, needle):
    try:
        fn()
    except ValueError as e:
        ok = needle in str(e)
        print(f"{'PASS' if ok else 'FAIL'}  {name}: refused ({e})")
        if not ok:
            failures.append(name)
        return
    print(f"FAIL  {name}: not refused")
    failures.append(name)


def make(root):
    (root / "tier_b" / "2025").mkdir(parents=True)
    a, b = root / "tier_b" / "2025" / "a.bin", root / "tier_b" / "2025" / "b.bin"
    a.write_bytes(b"one")
    b.write_bytes(b"two")
    return M.write(root, part="tier_b", spec_version="ionis-core 77f1883", silver={"wspr.silver": 5},
                   query_sha256="q" * 64, files={a: 2, b: 3}), a, b


with tempfile.TemporaryDirectory() as d:
    root = Path(d) / "x"
    root.mkdir()
    digest, a, b = make(root)
    m = M.verify(root, digest)
    check("verifies, with its own checksum", m["rows"], 5)
    check("files sorted and hashed", [f["path"] for f in m["files"]], ["tier_b/2025/a.bin", "tier_b/2025/b.bin"])
    refused("the wrong extract named", lambda: M.verify(root, "0" * 64), "not the")
    a.write_bytes(b"ONE")
    refused("a changed file", lambda: M.verify(root, digest), "has changed")
    a.write_bytes(b"one")
    (root / "tier_b" / "stray.bin").write_bytes(b"x")
    refused("an unlisted file", lambda: M.verify(root, digest), "unlisted")
    (root / "tier_b" / "stray.bin").unlink()
    (root / "tier_b" / ".DS_Store").write_bytes(b"finder")
    check("a Finder file is no change", M.verify(root, digest)["rows"], 5)
    (root / "tier_b" / "x.DS_Store").write_bytes(b"x")
    refused("a file that only ends like one", lambda: M.verify(root, digest), "unlisted")
    (root / "tier_b" / "x.DS_Store").unlink()
    b.unlink()
    refused("a missing file", lambda: M.verify(root, digest), "missing")
    b.write_bytes(b"two")
    check("restored, verifies again", M.verify(root, digest)["rows"], 5)
    body = json.loads((root / M.MANIFEST).read_text())
    body["rows"] = 6
    (root / M.MANIFEST).write_text(json.dumps(body, sort_keys=True, separators=(",", ":")) + "\n")
    refused("a hand-edited manifest", lambda: M.verify(root), "MANIFEST.sha256 does not match")

with tempfile.TemporaryDirectory() as d:
    root = Path(d)
    (root / "a.bin").write_bytes(b"1")
    (root / "b.bin").write_bytes(b"2")
    refused("writing with a file left out", lambda: M.write(root, part="t", spec_version="s", silver={},
                                                             query_sha256="q", files={root / "a.bin": 1}),
            "unlisted")
    refused("an extra field replacing a recorded one", lambda: M.write(
        root, part="t", spec_version="s", silver={}, query_sha256="q",
        files={root / "a.bin": 1, root / "b.bin": 1}, extra={"rows": 99}), "may not replace")
    refused("no spec version", lambda: M.write(root, part="t", spec_version="", silver={}, query_sha256="q",
                                               files={root / "a.bin": 1, root / "b.bin": 1}), "required")

import duckdb  # noqa: E402

with tempfile.TemporaryDirectory() as d:
    root = Path(d)
    pq = root / "one.parquet"
    duckdb.connect().execute(f"COPY (SELECT 1 AS x) TO '{pq}' (FORMAT PARQUET)")
    refused("a Parquet file declared with more rows than it holds", lambda: M.write(
        root, part="t", spec_version="s", silver={}, query_sha256="q", files={pq: 2}), "holds 1 rows")
    digest = M.write(root, part="t", spec_version="s", silver={}, query_sha256="q", files={pq: 1})
    check("the true count freezes", M.verify(root, digest)["rows"], 1)

print(f"\n{len(failures)} failures" if failures else "\nall pass")
sys.exit(1 if failures else 0)
