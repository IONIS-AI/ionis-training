"""Known answers for ionis_m2.senders.   Run from pipeline/:  uv run python tests/test_m2_senders.py"""
import datetime as dt
import sys
import tempfile
from pathlib import Path

import duckdb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ionis_m2 import senders as S  # noqa: E402
from ionis_m2 import witness as W  # noqa: E402

failures = []


def check(name, got, want):
    ok = got == want
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {str(got)[:150]}" + ("" if ok else f" (want {want})"))
    if not ok:
        failures.append(name)


n = np.arange(W.SLOTS)
minute, hour, day = n % 30, n // 30 % 24, n // 720
height = 40 * np.cos((hour - 12) * np.pi / 12)
beacon = minute == 1
ask = lambda m: S.judge(n[m], height[m])[0]
check("always heard", ask(beacon), [])
check("a random fifth", ask(np.random.default_rng(1).random(W.SLOTS) < 0.2), ["no pattern in a half"])
check("lost one night in two hours", "under the rate in a class" in ask(beacon & ~((hour == 0) & (day % 2 == 0)) & ~((hour == 1) & (day % 3 == 0))), True)
check("7 misses in an odd half of 384 pass, 8 don't", [ask(beacon & ~np.isin(n, n[beacon & (day % 2 == 0) & (hour % 2 == 0)][:k * 9:9])) for k in (7, 8)], [[], ["under the rate in a half"]])

D = Path(tempfile.mkdtemp())
(D / "tier_a/2025/10").mkdir(parents=True)
t0 = W.T0
db = duckdb.connect()
db.execute("SET TimeZone = 'UTC'")
# tx, others hearing, km, decoded every k-th hour, a second power on the last day, no power on the first
cases = [(1, 5, 900, 2, False, False), (2, 1, 900, 2, False, False), (3, 5, 200, 2, False, False), (4, 5, 900, 0, False, False), (5, 5, 900, 2, True, False), (6, 5, 900, 2, False, True)]
db.execute("CREATE TABLE c (tx INT, others INT, km INT, k INT, two BOOL, none BOOL)")
db.executemany("INSERT INTO c VALUES (?, ?, ?, ?, ?, ?)", cases)
db.execute(f"""COPY (SELECT to_timestamp({t0} + 3600 * h + 120) AS cycle, tx::UINTEGER AS tx_code, 105 AS band, seg AS segment, 'WSPR-2' AS mode, CASE WHEN k > 0 AND h % k = 0 THEN 'decoded' ELSE 'not_decoded' END AS state,
  others::USMALLINT AS evidence_receivers, (40 * cos((h % 24 - 12) * pi() / 12))::FLOAT AS tx_elevation, CASE WHEN none AND h < 24 THEN NULL WHEN two AND h >= 720 THEN 30 ELSE 23 END::TINYINT AS tx_power_dbm, km::UINTEGER AS distance_km
  FROM c, range(744) t(h), (VALUES ('main'), ('eu')) s(seg)) TO '{D}/tier_a/2025/10/2025-10-01.parquet' (FORMAT parquet)""")
got = {x["tx"]: x for x in S.choose(S.read(D))}
check("who passes, and why not", {t: x["why"] for t, x in got.items()}, {1: [], 3: ["never decoded at 300 km"], 4: ["never decoded at 300 km"], 5: ["stated power changes"], 6: []})
check("counts, main segment only", {k: got[1][k] for k in ("slots", "missed", "decoded", "not_decoded", "no_power")}, {"slots": 744, "missed": 0, "decoded": 372, "not_decoded": 372, "no_power": 0})
check("trials without a power are counted, not held against the station", got[6]["no_power"], 24)
print("all pass" if not failures else f"{len(failures)} FAILED: {failures}")
sys.exit(bool(failures))
