"""Planted cases for ionis_extract.long_record's query, run through clickhouse-local on made-up spots.

Run from pipeline/:  uv run python tests/test_extract_long_record.py      (needs the clickhouse-local program)
"""

import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ionis_extract import device_senders as D
from ionis_extract import long_record as L

failures = []


def check(name, got, want):
    ok = got == want
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {got!r} (want {want!r})")
    if not ok:
        failures.append(name)


TABLES = """
CREATE TABLE silver (timestamp DateTime('UTC'), cycle DateTime('UTC') MATERIALIZED toStartOfInterval(timestamp, INTERVAL 2 MINUTE), band Int32 DEFAULT 107, tx_call String, rx_call String, tx_code Nullable(UInt32), rx_code Nullable(UInt32), tx_grid String, rx_grid String,
  snr Int8 DEFAULT -10, power_dbm Int8 DEFAULT 23, mode String DEFAULT 'WSPR-2', frequency_hz Nullable(UInt64) DEFAULT 14097100, frequency_precision String DEFAULT 'Hz', in_reporting_view Bool DEFAULT 1, placeholder_receiver Bool DEFAULT 0,
  receiver_multi_field Bool DEFAULT 0, rx_grid_from_tx Bool DEFAULT 0) ENGINE = Memory;
CREATE TABLE silver_rejects (timestamp DateTime('UTC'), cycle DateTime('UTC'), band Int32, rx_call String, tx_call String) ENGINE = Memory;
CREATE TABLE wsprdaemon_silver (time DateTime('UTC'), cycle DateTime('UTC'), band Int32, rx_sign String, tx_call String) ENGINE = Memory;
CREATE TABLE wsprdaemon_silver_rejects (time DateTime('UTC'), cycle DateTime('UTC'), band Int32, rx_sign String, tx_call String) ENGINE = Memory;
CREATE TABLE sealed_calls (call String) ENGINE = Memory; CREATE TABLE sealed_blocks (code UInt16) ENGINE = Memory;
CREATE TABLE rates (band Int32, rate Float64) ENGINE = Memory; INSERT INTO rates SELECT 102 + number, 1 FROM numbers(10);
"""
SQUARES = {"R1": "FN42", "R2": "IO91", "R3": "JN58", "R4": "DN13"}
CODES = {"T1": 1, "T2": 2, "K1A": 5, "VP2V/K1A": 55, "T3": 3, "K1A/P": 56, "R1": 11, "R2": 12, "R3": 13, "R4": 14}


def rows(spots, extra="", at="2025-07-09 12:10:00"):
    """{(receiver's square, sender's code): heard, or the whole row} for spots given as (sender, receiver, {column: SQL})."""
    sql = TABLES
    for tx, rx, over in spots:
        v = {"timestamp": f"'{at}'", "tx_call": f"'{tx}'", "rx_call": f"'{rx}'", "tx_code": str(CODES[tx]), "rx_code": str(CODES[rx]), "tx_grid": "'EM12'", "rx_grid": f"'{SQUARES[rx]}'", **over}
        sql += f"INSERT INTO silver ({', '.join(v)}) VALUES ({', '.join(v.values())});\n"
    sql += extra + L.PAIRS + "SELECT rx_grid, tx_code, toUInt8(heard), ifNull(toString(snr), '-'), receivers, outside, crowding, ifNull(toString(frequency_hz), '-') FROM r ORDER BY rx_grid, tx_code FORMAT TSV"
    with tempfile.TemporaryDirectory() as tmp:
        out = subprocess.run(["clickhouse-local", "--path", tmp, "--multiquery", f"--param_d={at[:10]}", "--param_db=default", "--param_spread=1", "--prefer_column_name_to_alias=1", "--query", sql], capture_output=True, text=True, check=False)
    if out.returncode:
        raise SystemExit(out.stderr[:2000])
    return {(a[0], int(a[1])): a[2:] for a in (x.split("\t") for x in out.stdout.splitlines())}


# T1 is heard by R1, R2 and R3; R4 hears only T2, so it was listening and didn't hear T1.
BASE = [("T1", r, {}) for r in ("R1", "R2", "R3")] + [("T2", r, {}) for r in ("R1", "R2", "R3", "R4")]
got = rows(BASE)
check("a listening receiver that didn't decode it is 'not heard'", got[("DN13", 1)], ["0", "-", "1", "3", "1", "14097100"])
check("a receiver that did is 'heard', with its SNR, and doesn't count as outside itself", got[("FN42", 1)], ["1", "-10", "1", "2", "1", "14097100"])
check("a receiver that decoded only the target makes no row for it", ("DN13", 2) in got, False)
check("heard by one outside receiver is not on the air", ("DN13", 1) in rows([s for s in BASE if s[:2] not in (("T1", "R1"), ("T1", "R2"))]), False)

# any other record of T1 at R4 makes it unknown
gone = lambda spots, extra="": ("DN13", 1) in rows(BASE + spots, extra)
check("unknown: a spot with no sender code", gone([("T1", "R4", {"tx_code": "NULL"})]), False)
check("unknown: a duplicate", gone([("T1", "R4", {"in_reporting_view": "0"})]), False)
check("unknown: another mode", gone([("T1", "R4", {"mode": "'FST4W-120'"})]), False)
check("unknown: a spot silver rejected", gone([], "INSERT INTO silver_rejects VALUES ('2025-07-09 12:10:00', '2025-07-09 12:10:00', 107, 'R4', 'T1');"), False)
check("unknown: WsprDaemon has it", gone([], "INSERT INTO wsprdaemon_silver VALUES ('2025-07-09 12:10:00', '2025-07-09 12:10:00', 107, 'R4', 'T1');"), False)
check("unknown: a spot WsprDaemon's silver rejected", gone([], "INSERT INTO wsprdaemon_silver_rejects VALUES ('2025-07-09 12:10:00', '2025-07-09 12:10:00', 107, 'R4', 'T1');"), False)
check("known: the record is of another cycle", gone([], "INSERT INTO wsprdaemon_silver VALUES ('2025-07-09 12:12:00', '2025-07-09 12:12:00', 107, 'R4', 'T1');"), True)
check("unknown: another form of the callsign", ("DN13", 5) in rows(BASE + [("K1A", r, {}) for r in ("R1", "R2", "R3")] + [("K1A/P", "R4", {})]), False)
check("known: that sender, with no such record", ("DN13", 5) in rows(BASE + [("K1A", r, {}) for r in ("R1", "R2", "R3")]), True)

check("unknown: a name whose longer part is the prefix", ("DN13", 5) in rows(BASE + [("K1A", r, {}) for r in ("R1", "R2", "R3")] + [("VP2V/K1A", "R4", {})]), False)
check("an unknown mode at an odd minute isn't WSPR-2", rows(unknown_mode := [(t, r, {"mode": "'unknown'"}) for t, r, _ in BASE], at="2009-06-10 12:11:00"), {})
check("a sealed sender makes no row", {k[1] for k in rows(BASE + [("T3", r, {}) for r in SQUARES], "INSERT INTO sealed_calls VALUES ('T1');")}, {2, 3})
check("a sealed receiver makes no row", {k[0] for k in rows(BASE, "INSERT INTO sealed_calls VALUES ('R4');")}, {"FN42", "IO91", "JN58"})
check("minutes WSPRnet lost make no row", rows(BASE, at="2024-03-13 12:08:00"), {})
check("the same cycle two minutes later does", ("DN13", 1) in rows(BASE, at="2024-03-13 12:10:00"), True)
check("unknown mode before FST4W shipped is WSPR-2", ("DN13", 1) in rows(unknown_mode, at="2014-02-12 12:10:00"), True)
check("unknown mode after it is left out", rows(unknown_mode, at="2020-10-01 12:10:00"), {})
check("the frequency never comes from the square's own receiver", rows([(t, r, {"frequency_hz": "14097999"} if r == "R1" else {}) for t, r, _ in BASE])[("FN42", 1)][5], "14097100")
check("the days counted for the correction", (len(D.DAYS), str(D.DAYS[0]), str(D.DAYS[-1])), (144, "2023-01-16", "2025-08-13"))

print(f"\n{len(failures)} failures" if failures else "\nall pass")
sys.exit(1 if failures else 0)
