"""Known answers for ionis_extract.exclusion's offline parts (the production run is checked against ClickHouse).

Run from pipeline/:  uv run python tests/test_extract_exclusion.py   (with IONIS_CORE pointing at an ionis-core checkout)
"""

import datetime as dt
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ionis_eval import splits  # noqa: E402
from ionis_extract import exclusion as X  # noqa: E402

failures = []


def check(name, got, want):
    ok = got == want
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {got!r} (want {want!r})")
    if not ok:
        failures.append(name)


# the integer block code is the same canonical pair as splits.path_block, for every pair of squares' field blocks
fields = [chr(65 + i) for i in range(18)]
squares = [f"{a}{b}00" for a in fields for b in fields]
codes = {}
mismatch = 0
for s in squares:
    for r in squares[::7]:
        pb = splits.path_block(s, r)
        c = X.block_code(*pb)
        if codes.setdefault(pb, c) != c:
            mismatch += 1
        codes[pb] = c
check("one code per path block", mismatch, 0)
check("distinct blocks, distinct codes", len(set(codes.values())), len(codes))
check("A→B and B→A share a code", X.block_code(*splits.path_block("FN31", "JO21")),
      X.block_code(*splits.path_block("JO21", "FN31")))
sql = X.BLOCK_SQL("'FN31'", "'JO21'")
check("the SQL encodes the same ends", "least(" in sql and "* 81 + greatest(" in sql, True)

core = os.environ.get("IONIS_CORE")
if core:
    stmts = X._statements((Path(core) / X.EVIDENCE).read_text())
    check("the evidence build splits into its statements", len(stmts), 3)
    check("each is a CREATE or an INSERT", all(s.lstrip("- \n").split()[0] in ("CREATE", "INSERT") or "INSERT INTO" in s
                                                or "CREATE TABLE" in s for s in stmts), True)
else:
    print("SKIP  the evidence build's statements (set IONIS_CORE)")

try:
    X.extract(None, "/nonexistent-unused", [dt.date(2026, 5, 31)], (dt.date(2026, 1, 1), dt.date(2026, 6, 1)),
              "core", "s", None, {}, {}, None)
    print("FAIL  a split reaching the sealed period: not refused")
    failures.append("split")
except ValueError as e:
    print(f"PASS  a split reaching the sealed period: refused ({e})")

print(f"\n{len(failures)} failures" if failures else "\nall pass")
sys.exit(1 if failures else 0)
