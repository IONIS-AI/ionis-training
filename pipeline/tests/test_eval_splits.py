"""Known answers for ionis_eval.splits.

Run from pipeline/:  uv run python tests/test_eval_splits.py
"""

import datetime as dt
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ionis_eval import splits as S  # noqa: E402

failures = []
UTC = dt.timezone.utc


def check(name, got, want):
    ok = got == want
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {got!r} (want {want!r})")
    if not ok:
        failures.append(name)


def refuses(name, fn):
    try:
        fn()
    except ValueError:
        print(f"PASS  {name}: refused")
        return
    print(f"FAIL  {name}: accepted")
    failures.append(name)


def t(*a):
    return dt.datetime(*a, tzinfo=UTC)


# Time roles at every edge (plan M0)
check("last second of training", S.time_role(t(2025, 11, 15, 23, 59, 59)), "training")
check("first second of the buffer", S.time_role(t(2025, 11, 16)), "buffer")
check("last second of the buffer", S.time_role(t(2025, 11, 29, 23, 59, 59)), "buffer")
check("first second of development", S.time_role(t(2025, 11, 30)), "development")
check("last second of development", S.time_role(t(2026, 5, 31, 23, 59, 59)), "development")
check("first second of the sealed set", S.time_role(t(2026, 6, 1)), "sealed")
check("buffer is 14 whole days", (S.DEV_FROM - S.BUFFER_FROM).days, 14)
# review: a fraction of a second before midnight belongs to the day it is in
check("23:59:59.000001 on the cutoff day is training", S.time_role(dt.datetime(2025, 11, 15, 23, 59, 59, 1, tzinfo=UTC)), "training")
check("23:59:59.000001 on 2026-05-31 is development", S.time_role(dt.datetime(2026, 5, 31, 23, 59, 59, 1, tzinfo=UTC)), "development")
check("another zone, same instant", S.time_role(dt.datetime(2025, 11, 16, 0, 30, tzinfo=dt.timezone(dt.timedelta(hours=1)))), "training")
refuses("a naive time", lambda: S.time_role(dt.datetime(2025, 1, 1)))


class _NoOffset(dt.tzinfo):
    def utcoffset(self, d):
        return None


refuses("a zone with no offset (review round 5)", lambda: S.time_role(dt.datetime(2026, 6, 1, 0, 30, tzinfo=_NoOffset())))

# Path blocks: DN13 is field D (3) N (13) → (1, 6); JO31 is J (9) O (14) → (4, 7)
check("field block DN13", S.field_block("DN13"), (1, 6))
check("field block JO31", S.field_block("JO31"), (4, 7))
check("6-character locator, same block", S.field_block("dn13ab"), (1, 6))
check("neighbouring field in the same 2×2 block (CN13 is C=2, N=13)", S.field_block("CN13"), (1, 6))
check("path block is unordered", S.path_block("JO31", "DN13") == S.path_block("DN13", "JO31"), True)
check("path block value", S.path_block("JO31", "DN13"), ((1, 6), (4, 7)))
refuses("not a locator", lambda: S.field_block("ZZ99"))
refuses("too short", lambda: S.field_block("DN1"))

# Seeded draws: deterministic, the right share, independent of order and of purpose
keys = [f"group-{i}" for i in range(20000)]
share = sum(S.in_sealed("station", k, 1) for k in keys) / len(keys)
check("sealed share near 10 % (±1 %)", abs(share - 0.10) < 0.01, True)
check("same key, same seed, same answer", [S.in_sealed("station", k, 1) for k in keys[:50]] == [S.in_sealed("station", k, 1) for k in keys[:50]], True)
check("another seed, another draw", [S.in_sealed("station", k, 1) for k in keys[:200]] != [S.in_sealed("station", k, 2) for k in keys[:200]], True)
folds = [S.fold_of("station", k, 1) for k in keys]
check("folds cover 0..4", sorted(set(folds)), [0, 1, 2, 3, 4])
check("each fold near 20 % (±1.5 %)", all(abs(folds.count(f) / len(folds) - 0.2) < 0.015 for f in range(5)), True)
# review: purposes must be independent: the sealed share is ~10 % inside every fold
by_fold = [[k for k, f in zip(keys, folds) if f == j] for j in range(5)]
check("sealed share ~10 % within each fold (±2 %)", all(abs(sum(S.in_sealed("station", k, 1) for k in g) / len(g) - 0.10) < 0.02 for g in by_fold), True)
# known-answer pins: a changed hash construction changes every assignment, so it must fail here
check("pin: folds of group-0..29, seed 1", "".join(str(S.fold_of("station", f"group-{i}", 1)) for i in range(30)), "414004104110300141102132212130")
check("pin: sealed among group-0..199, seed 1", [i for i in range(200) if S.in_sealed("station", f"group-{i}", 1)], [15, 24, 26, 27, 45, 60, 66, 75, 77, 78, 101, 141, 155, 193, 196])
# review: a path block read back from JSON is the same key
import json as _json  # noqa: E402
pb = S.path_block("DN13", "JO31")
rt = _json.loads(_json.dumps(pb))
check("sealed draw survives a JSON round trip", all(S.in_sealed("path", pb, s) == S.in_sealed("path", rt, s) for s in range(50)), True)
check("fold survives a JSON round trip", all(S.fold_of("path", pb, s) == S.fold_of("path", rt, s) for s in range(50)), True)
rev = ((pb[1]), (pb[0]))
check("a reversed path block draws the same (review round 2)", all(S.in_sealed("path", rev, s) == S.in_sealed("path", pb, s) and S.fold_of("path", rev, s) == S.fold_of("path", pb, s) for s in range(50)), True)
refuses("a numeric station id", lambda: S.in_sealed("station", 1, 8))
refuses("an unknown unit kind", lambda: S.fold_of("antenna", "x", 1))
refuses("share 0", lambda: S.in_sealed("station", "x", 1, share=0))
refuses("one fold", lambda: S.fold_of("station", "x", 1, k=1))
import enum  # noqa: E402


class _Seed(enum.IntEnum):
    M0 = 1

    def __str__(self):
        return "M0"


refuses("an IntEnum seed (review round 6)", lambda: S.in_sealed("station", "group-13", _Seed.M0))


class _Kind(str, enum.Enum):
    STATION = "station"


class _Key(str):
    def __repr__(self):
        return "other"


refuses("a str-enum kind (review round 7)", lambda: S.in_sealed(_Kind.STATION, "group-4", 1))
refuses("a str-subclass station key", lambda: S.in_sealed("station", _Key("group-4"), 1))
refuses("a bool in a path block", lambda: S.in_sealed("path", ((True, 6), (4, 7)), 1))
refuses("a set as a field block (review round 10)", lambda: S.in_sealed("path", [{0, 8}, (4, 7)], 1))
refuses("a field block out of range", lambda: S.in_sealed("path", ((9, 6), (4, 7)), 1))
refuses("a field block of three numbers", lambda: S.in_sealed("path", ((1, 6, 0), (4, 7)), 1))


class _Grid(str):
    def upper(self):
        return "AA00"


class _Time(dt.datetime):
    def isoformat(self, *a, **k):
        return "x"


class _List(list):
    pass


refuses("a str-subclass locator (review round 8)", lambda: S.field_block(_Grid("DN13")))
refuses("a datetime subclass", lambda: S.time_role(_Time(2026, 6, 1, tzinfo=UTC)))

# Time blocks: 2023-01-16 to 2025-11-15 in 10 blocks; fold 0 holds out blocks 0 and 5
fb = S.time_blocks(t(2023, 1, 16), t(2025, 11, 15, 23, 59, 59))
check("five folds", len(fb), 5)
check("two held-out windows per fold", [len(f["held_out"]) for f in fb], [2] * 5)
check("fold 0 starts at the start", fb[0]["held_out"][0][0], t(2023, 1, 16))
check("fold 4's second block ends at the end", fb[4]["held_out"][1][1], t(2025, 11, 15, 23, 59, 59))
allheld = sorted(w for f in fb for w in f["held_out"])
check("held-out windows tile the period with no gap or overlap", all(a[1] == b[0] for a, b in zip(allheld, allheld[1:])), True)
hi = fb[0]["held_out"][0][1]
check("fold 0: no buffer before the start; 14 days after its first block", fb[0]["buffers"][0], (hi, hi + dt.timedelta(days=14)))
refuses("a month cannot hold 10 blocks with 14-day buffers", lambda: S.time_blocks(t(2025, 1, 1), t(2025, 2, 1)))
refuses("odd block count", lambda: S.time_blocks(t(2023, 1, 1), t(2025, 1, 1), n=9))
refuses("two blocks (a fold would hold out everything)", lambda: S.time_blocks(t(2025, 1, 1), t(2025, 3, 2), n=2))
refuses("a negative buffer (review round 3)", lambda: S.time_blocks(t(2023, 1, 16), t(2025, 11, 15), buffer_days=-14))
refuses("a zero buffer", lambda: S.time_blocks(t(2023, 1, 16), t(2025, 11, 15), buffer_days=0))
refuses("a buffer of 1e-12 days (review round 9)", lambda: S.time_blocks(t(2023, 1, 16), t(2025, 11, 15), buffer_days=1e-12))
fb4 = S.time_blocks(t(2023, 1, 16), t(2025, 11, 15, 23, 59, 59))
held = [w for f in fb4 for w in f["held_out"]]
def _overlaps(a, b):
    return a[0] < b[1] and b[0] < a[1]
check("no buffer overlaps its own fold's held-out window", all(not _overlaps(b, h) for f in fb4 for b in f["buffers"] for h in f["held_out"]), True)

# The specification: canonical, checksummed, never rewritten
META = {"seed": 1, "code_commit": "abc123", "inputs": {"extract": "sha256:00"}, "created": "2026-12-28T00:00:00+00:00",
        "constants": S.constants_checksum()}
spec = {"name": "sealed", "stations": {"g3", "g1", "g2"}, "paths": [((1, 6), (4, 7))], "time": None, "time_blocks": [],
        "purge": [], "meta": META}
spec2 = dict(spec, stations={"g2", "g1", "g3"})
check("set order does not change the checksum", S.spec_checksum(spec), S.spec_checksum(spec2))
check("content changes the checksum", S.spec_checksum(spec) != S.spec_checksum(dict(spec, stations={"g1"})), True)
refuses("missing field", lambda: S.spec_bytes({k: v for k, v in spec.items() if k != "purge"}))
refuses("unknown field", lambda: S.spec_bytes(dict(spec, extra=1)))
refuses("other time constants", lambda: S.spec_bytes(dict(spec, meta=dict(META, constants="x"))))
refuses("no code commit", lambda: S.spec_bytes(dict(spec, meta={k: v for k, v in META.items() if k != "code_commit"})))
refuses("no input checksums", lambda: S.spec_bytes(dict(spec, meta=dict(META, inputs={}))))
refuses("code_commit 0", lambda: S.spec_bytes(dict(spec, meta=dict(META, code_commit=0))))
refuses("created False", lambda: S.spec_bytes(dict(spec, meta=dict(META, created=False))))
refuses("created without a zone", lambda: S.spec_bytes(dict(spec, meta=dict(META, created="2026-12-28T00:00:00"))))
refuses("an input without a checksum", lambda: S.spec_bytes(dict(spec, meta=dict(META, inputs={"extract": None}))))
refuses("seed True", lambda: S.spec_bytes(dict(spec, meta=dict(META, seed=True))))
refuses("an IntEnum seed in meta", lambda: S.spec_bytes(dict(spec, meta=dict(META, seed=_Seed.M0))))
refuses("stations [1, '1']", lambda: S.spec_bytes(dict(spec, stations=[1, "1"])))
refuses("stations as a one-shot iterator (review round 3)", lambda: S.spec_bytes(dict(spec, stations=iter(["g1"]))))
refuses("paths as a generator", lambda: S.spec_bytes(dict(spec, paths=(p for p in [((1, 6), (4, 7))]))))
refuses("stations as a list subclass (review round 8)", lambda: S.spec_bytes(dict(spec, stations=_List(["g1"]))))
refuses("a datetime subclass anywhere in a specification", lambda: S.spec_bytes(dict(spec, time=[_Time(2026, 6, 1, tzinfo=UTC)])))
# review: 1 and "1" must not collide
refuses("non-string dictionary key", lambda: S.spec_bytes(dict(spec, meta=dict(META, inputs={1: "a", "1": "b"}))))
# review: the same exclusions in another container or order have one checksum
check("stations as a list in another order", S.spec_checksum(dict(spec, stations=["g2", "g3", "g1"])), S.spec_checksum(spec))
check("a path written the other way round", S.spec_checksum(dict(spec, paths=[((4, 7), (1, 6))])), S.spec_checksum(spec))
check("a path as JSON lists", S.spec_checksum(dict(spec, paths=[[[1, 6], [4, 7]]])), S.spec_checksum(spec))
with tempfile.TemporaryDirectory() as d:
    p = f"{d}/sealed.json"
    digest = S.write_spec(p, spec)
    check("written checksum = computed", digest, S.spec_checksum(spec))
    check("rewriting the same content is accepted", S.write_spec(p, spec2), digest)
    refuses("rewriting with other content", lambda: S.write_spec(p, dict(spec, stations={"g1"})))
    check("read back", sorted(S.read_spec(p)["stations"]), ["g1", "g2", "g3"])
    with open(p, "ab") as f:
        f.write(b" ")
    refuses("a tampered file", lambda: S.read_spec(p))
    # review: a write interrupted after the specification but before its checksum file is completed on retry
    q = f"{d}/fold0.json"
    S.write_spec(q, spec)
    import os  # noqa: E402
    os.unlink(f"{q}.sha256")
    check("retry completes a missing checksum file", S.write_spec(q, spec), S.spec_checksum(spec))
    check("and it reads back", sorted(S.read_spec(q)["stations"]), ["g1", "g2", "g3"])
    with open(f"{q}.sha256", "w") as f:
        f.write("0" * 64 + "  fold0.json\n")
    refuses("a wrong checksum file is refused, not overwritten", lambda: S.write_spec(q, spec))
    # review round 2: a surviving checksum of spec A must stop spec B being published beside it
    r = f"{d}/fold1.json"
    S.write_spec(r, spec)
    os.unlink(r)
    other = dict(spec, stations={"g9"})
    refuses("B beside A's checksum file", lambda: S.write_spec(r, other))
    check("B was not published", os.path.exists(r), False)
    check("A can still be restored", S.write_spec(r, spec), S.spec_checksum(spec))
    # review round 4: a specification frozen under other time constants is refused on read
    real = S.SEALED_FROM
    try:
        S.SEALED_FROM = dt.datetime(2026, 6, 2, tzinfo=UTC)
        refuses("read under changed time constants", lambda: S.read_spec(r))
    finally:
        S.SEALED_FROM = real
    check("and reads again under the real ones", sorted(S.read_spec(r)["stations"]), ["g1", "g2", "g3"])

print(f"\n{len(failures)} failures" if failures else "\nall pass")
sys.exit(1 if failures else 0)
