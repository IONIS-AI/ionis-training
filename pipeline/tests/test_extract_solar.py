"""Known answers for ionis_extract.solar's month split and its recorded policy (the values are checked against
ClickHouse when the extract runs).

Run from pipeline/:  uv run python tests/test_extract_solar.py
"""

import datetime as dt
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ionis_extract import solar as S  # noqa: E402

failures = []


def check(name, got, want):
    ok = got == want
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {got!r} (want {want!r})")
    if not ok:
        failures.append(name)


D = dt.date
check("one month", S._months(D(2024, 5, 9), D(2024, 5, 12)), [(D(2024, 5, 9), D(2024, 5, 12))])
check("across a year end, clipped at both ends", S._months(D(2025, 12, 30), D(2026, 2, 2)),
      [(D(2025, 12, 30), D(2025, 12, 31)), (D(2026, 1, 1), D(2026, 1, 31)), (D(2026, 2, 1), D(2026, 2, 2))])
check("a leap February", S._months(D(2024, 2, 1), D(2024, 2, 29)), [(D(2024, 2, 1), D(2024, 2, 29))])
check("every column the query returns has a recorded rule",
      all(f" AS {c}," in S.QUERY or f"AS {c}\n" in S.QUERY or f" {c}," in S.QUERY for c in S.COLUMNS), True)
check("density is the archive's only", S.COLUMNS["density"][1], "ncei-dscovr only")
check("density never falls back to the real-time feed", "if(series = 'density', NULL," in S.QUERY, True)
check("the source is chosen per minute, before the cycle's mean", S.QUERY.index("per_minute AS") < S.QUERY.index("minutes AS\n"), True)
check("SFI median averages the middle two", "quantileExactInclusiveIf(0.5)(value, series = 'sfi_observed'" in S.QUERY, True)
check("the policy is the hindcast", S.POLICY.startswith("hindcast"), True)

print(f"\n{len(failures)} failures" if failures else "\nall pass")
sys.exit(1 if failures else 0)
