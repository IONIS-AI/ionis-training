"""Known answers for ionis_eval.sealed.

Run from pipeline/:  uv run python tests/test_eval_sealed.py
"""

import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ionis_eval import sealed as Z, splits as S  # noqa: E402

failures = []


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


META = {"code_commit": "abc123", "inputs": {"registry": "sha256:00"}, "created": "2026-12-28T00:00:00+00:00"}
groups = [f"G{i}" for i in range(20000)]

# The path universe: 81 blocks, 81·82/2 = 3,321 unordered pairs
check("3,321 path blocks", len(Z.ALL_PATH_BLOCKS), 3321)
st, pa = Z.draw(groups, 7)
check("about 10 % of groups sealed (±1 %)", abs(len(st) / len(groups) - 0.10) < 0.01, True)
check("about 10 % of path blocks sealed (±2 %)", abs(len(pa) / 3321 - 0.10) < 0.02, True)
check("the draw is the seeded rule", st == sorted(g for g in groups if S.in_sealed("station", g, 7)), True)
check("the same seed draws the same set", Z.draw(groups, 7) == (st, pa), True)
check("input order does not matter", Z.draw(list(reversed(groups)), 7) == (st, pa), True)

# Coverage: two pairs, one with both ends sealed, one on a sealed path, one clean
s0, s1 = st[0], st[1]
clean = [g for g in groups if g not in set(st)][:2]
sealed_pb = pa[0]
free_pb = next(p for p in Z.ALL_PATH_BLOCKS if p not in set(pa))
cov = Z.coverage([(s0, s1, free_pb, 10), (clean[0], clean[1], sealed_pb, 30), (clean[0], clean[1], free_pb, 60)], st, pa)
check("coverage: trials", cov["trials"], 100)
check("coverage: 40 % removed", cov["removed_share"], 0.4)
check("coverage: on sealed paths", cov["sealed_path_trials"], 30)
check("coverage: both ends sealed", cov["both_ends_sealed_trials"], 10)
check("a path written backwards counts the same", Z.coverage([(clean[0], clean[1], (sealed_pb[1], sealed_pb[0]), 5)], st, pa)["sealed_path_trials"], 5)
refuses("coverage of nothing", lambda: Z.coverage([], st, pa))
refuses("negative counts", lambda: Z.coverage([(s0, s1, free_pb, -1)], st, pa))
refuses("groups as a one-shot iterator", lambda: Z.draw(iter(["G36", "G42"]), 7))

with tempfile.TemporaryDirectory() as d:
    priv = os.path.join(d, "sealed")
    os.mkdir(priv, 0o700)
    open_dir = os.path.join(d, "open")
    os.mkdir(open_dir, 0o755)
    refuses("freezing into a directory others can read", lambda: Z.freeze_sealed(open_dir, groups, 7, META))
    digest = Z.freeze_sealed(priv, groups, 7, META)
    spec = S.read_spec(os.path.join(priv, "sealed.json"))
    check("the frozen stations are the draw", spec["stations"], st)
    check("the frozen paths are the draw", len(spec["paths"]), len(pa))
    check("the seed is recorded", spec["meta"]["seed"], 7)
    check("the share is recorded", spec["time"]["share"], 0.10)
    refuses("a second freeze with another seed", lambda: Z.freeze_sealed(priv, groups, 8, META))
    check("a repeat freeze of the same content is accepted", Z.freeze_sealed(priv, groups, 7, META), digest)

    # The guard
    prereg = os.path.join(d, "preregistration.json")
    with open(prereg, "w") as f:
        json.dump({"skill_criteria": "committed", "candidate": "sha256:11"}, f)
    h = hashlib.sha256(open(prereg, "rb").read()).hexdigest()
    refuses("opening with a different preregistration", lambda: Z.open_sealed(priv, prereg, "0" * 64, "watson", "run-1"))
    refuses("opening without a name", lambda: Z.open_sealed(priv, prereg, h, "", "run-1"))
    check("the refusals wrote no look", os.path.exists(os.path.join(priv, "look-log.jsonl")), False)
    os.chmod(priv, 0o750)
    refuses("opening while the directory is readable by the group (before any look)", lambda: Z.open_sealed(priv, prereg, h, "watson", "run-0"))
    os.chmod(priv, 0o700)
    check("and that refusal wrote no look", os.path.exists(os.path.join(priv, "look-log.jsonl")), False)
    p = Z.open_sealed(priv, prereg, h, "watson", "run-1")
    check("the opening returns the sealed extract's path", p, os.path.join(priv, "sealed-extract"))
    log = [json.loads(l) for l in open(os.path.join(priv, "look-log.jsonl"))]
    check("one look recorded", len(log), 1)
    check("the look names its run and preregistration", (log[0]["run_id"], log[0]["preregistration_sha256"]), ("run-1", h))
    check("the look log is private", oct(os.stat(os.path.join(priv, "look-log.jsonl")).st_mode & 0o777), "0o600")
    refuses("a second opening", lambda: Z.open_sealed(priv, prereg, h, "watson", "run-2"))
    # Codex round 2: a log whose last record has no newline is refused, not appended to
    priv3 = os.path.join(d, "sealed3")
    os.mkdir(priv3, 0o700)
    Z.freeze_sealed(priv3, groups, 7, META)
    with open(os.path.join(priv3, "look-log.jsonl"), "w") as f:
        f.write('{"event": "prior-exposure", "what": "registry metadata"}')
    refuses("a log with an incomplete last record", lambda: Z.open_sealed(priv3, prereg, h, "watson", "run-x"))
    # Codex: two openings at the same moment; exactly one may succeed
    import threading  # noqa: E402
    priv2 = os.path.join(d, "sealed2")
    os.mkdir(priv2, 0o700)
    Z.freeze_sealed(priv2, groups, 7, META)
    results, barrier = [], threading.Barrier(8)
    def race(i):
        barrier.wait()
        try:
            Z.open_sealed(priv2, prereg, h, "watson", f"race-{i}")
            results.append("opened")
        except ValueError:
            results.append("refused")
    ths = [threading.Thread(target=race, args=(i,)) for i in range(8)]
    [x.start() for x in ths]
    [x.join() for x in ths]
    check("8 simultaneous openings: exactly one succeeds", results.count("opened"), 1)
    check("and the log holds exactly one look", len(open(os.path.join(priv2, "look-log.jsonl")).readlines()), 1)

print(f"\n{len(failures)} failures" if failures else "\nall pass")
sys.exit(1 if failures else 0)
