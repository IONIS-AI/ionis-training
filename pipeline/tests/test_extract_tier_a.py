"""Known answers for ionis_extract.tier_a's query assembly (the production run is checked against ClickHouse).

Run from pipeline/:  uv run python tests/test_extract_tier_a.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ionis_extract import tier_a as A  # noqa: E402

failures = []


def check(name, got, want):
    ok = got == want
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {got!r} (want {want!r})")
    if not ok:
        failures.append(name)


body, settings = A._strip_settings("SELECT 1\nFROM t\nSETTINGS join_use_nulls = 0, join_algorithm = 'default';\n")
check("the final SETTINGS line comes off", body, "SELECT 1\nFROM t")
check("and is returned", settings, "SETTINGS join_use_nulls = 0, join_algorithm = 'default'")
check("a query with none is left whole", A._strip_settings("SELECT 1"), ("SELECT 1", ""))

opp = "WITH 1 AS x\nSELECT 1 AS cycle\nSETTINGS join_use_nulls = 0, join_algorithm = 'default'"
q = A.build_query(opp, "SELECT 1 AS cycle\nSETTINGS max_threads = 4")
check("the opportunity query stands inside as a subquery", "FROM (WITH 1 AS x\nSELECT 1 AS cycle) AS o" in q, True)
check("the join semantics opportunity needs are applied to the whole", "SETTINGS join_use_nulls = 0" in q, True)
outer = q[q.index("SELECT\n    cityHash64"):q.index("\nFROM (")]
check("no callsign column in the outer select", any(f"AS {c}," in outer for c in ("rx_sign", "rx_id", "tx_call")), False)
check("decodes_24h has the trial's own spots taken out", "h.decodes_24h - w.n" in outer, True)
check("the check-only columns are the ones dropped", set(A.DROP), {"trial_key", "_fo", "_own", "_own_any"})

try:
    A.build_query("SELECT 1\nSETTINGS join_use_nulls = 1", "SELECT 1")
    print("FAIL  changed opportunity settings: not refused")
    failures.append("settings")
except ValueError as e:
    print(f"PASS  changed opportunity settings: refused ({e})")

print(f"\n{len(failures)} failures" if failures else "\nall pass")
sys.exit(1 if failures else 0)
