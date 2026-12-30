"""Known answers for ionis_extract.registry_effect and its use in the extract: no production database.

Run from pipeline/:  uv run python tests/test_extract_registry_effect.py   (with IONIS_CORE pointing at an ionis-core
checkout, the silver queries themselves are checked too)
"""

import datetime as dt
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ionis_extract import guard  # noqa: E402
from ionis_extract import exclusion as X  # noqa: E402
from ionis_extract import registry_effect as E  # noqa: E402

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
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {e}")
    else:
        ok = False
        print(f"FAIL  {name}: not refused")
    if not ok:
        failures.append(name)


class Client(guard.Guard):                      # stands in for the run's client; nothing here reaches a server
    def __init__(self, version=2):
        self.version = version

    def query(self, q, parameters=None):
        return type("R", (), {"result_rows": [(self.version, self.version)]})


class Sealed:
    checksum = "spec"
    groups, blocks = {"K9SEA"}, set()


SITES = {("K1ABC", "FN42"): 1, ("W2XYZ", "FN42"): 2, ("G4AAA", "IO91"): 3, ("DL1ABC", "JO62"): 4, ("K9SEA", "EN52"): 5}
DEVICES = {("G4AAA", "0", "IO91"): 11, ("G4AAA", "1", "IO91"): 12, ("DL1ABC", "0", "JO62"): 13, ("K9SEA", "0", "EN52"): 14}
RESULT = {"published_version": 2, "spec_sha256": "spec", "days": ["2008-03-11", "2025-11-15"], "sites_not_published": [], "devices_only_masked": [],
          "grouped_differently": [["K1ABC", "FN42"], ["W2XYZ", "FN42"]], "reassigned": [["W2XYZ", "FN42"], ["G4AAA", "IO91"]],
          "devices_only_published": [["G4AAA", "1", "IO91", "G4AAA"]],
          "devices_without_site": [["DL1ABC", "0", "JO62", "DL1ABC"], ["K9SEA", "0", "EN52", "K9SEA"]]}
SPLIT = (dt.date(2023, 1, 1), dt.date(2025, 11, 15))
tmp = Path(tempfile.mkdtemp())


def effect(sha=None, **changes):
    data = json.dumps({**RESULT, **changes}).encode()
    p = tmp / "r.json"
    p.write_bytes(data)
    return E.RegistryEffect(p, sha or hashlib.sha256(data).hexdigest(), 2, SITES, DEVICES)


e = effect()
check("regrouped or reassigned sites are quarantined, once each", e.quarantined, {1, 2, 3})
check("receivers known only from excluded data are unplaced", e.unplaced, {12, 13, 14})
check("the matched one with another id at the same site is kept", 11 in e.unplaced, False)
m = e.manifest()
check("the manifest lists the quarantined sites", m["quarantined_from_strict_score"], [1, 2, 3])
check("the manifest names no callsign", [c for c, _ in SITES if c in json.dumps(m)], [])
check("the manifest gives the unplaced receivers as a count", m["unplaced_receivers_dropped"], 3)
refused("another file than the checksum names", lambda: effect(sha="0" * 64), "named by its checksum")
refused("a comparison with an older registry", lambda: effect(published_version=1), "with registry version 1, not 2")
refused("a comparison that names no registry version", lambda: effect(published_version=None), "with registry version None")
refused("a site the published registry lacks", lambda: effect(reassigned=[["N0NE", "AA00"]]), "aren't in the published")
refused("a masked registry with sites of its own", lambda: effect(sites_not_published=[["K1ABC", "FN42"]]), "can't stand in")

from ionis_extract import registry_check as R  # noqa: E402
sites = {("K1ABC", "FN42"): (("FN42AA",), "verified"), ("G4AAA", "IO91"): (("IO91",), "provisional")}
diff = R.compare((sites, set()), ({**sites, ("G4AAA", "IO91"): (("IO91",), "verified")}, {("G4AAA", "1", "IO91", "G4AAA")}), seed=28)
w = tmp / "written.json"
sha = R.write_result(w, diff, published_version=2, spec_sha256="spec", first=dt.date(2008, 3, 11), last=SPLIT[1])
check("the check's own file is read back", (E.RegistryEffect(w, sha, 2, SITES, DEVICES).unplaced, json.loads(w.read_text())["status_changed"]),
      ({12}, {"provisional -> verified": 1}))
check("it is private", oct(w.stat().st_mode & 0o777), "0o600")
try:
    R.write_result(w, diff, published_version=2, spec_sha256="spec", first=SPLIT[0], last=SPLIT[1])
    failures.append("rewrite")
    print("FAIL  a result file was overwritten")
except FileExistsError:
    print("PASS  a result file is never overwritten")

e.check(Client(), Sealed, SPLIT)
print("PASS  the extract's own exclusions are accepted")
refused("another sealed set", lambda: effect(spec_sha256="x").check(Client(), Sealed, SPLIT), "another sealed set")
refused("another time boundary", lambda: e.check(Client(), Sealed, (SPLIT[0], dt.date(2026, 5, 31))), "needs its own")
refused("a newer registry", lambda: e.check(Client(3), Sealed, SPLIT), "now at version")
refused("the extract itself refuses before writing anything", lambda: X.extract(
    Client(3), tmp / "never", [SPLIT[1]], SPLIT, "core", "s", Sealed, {}, {}, e), "now at version")
check("  and makes no directory", (tmp / "never").exists(), False)

E.reads_only_keys("SELECT site_id -- its status\nFROM t WHERE x = 'status'")
print("PASS  a column named only in a comment or string is allowed")
refused("a query reading the status", lambda: E.reads_only_keys("SELECT 1", "SELECT s.status FROM station.site s"), "status")
refused("a query reading the locators", lambda: E.reads_only_keys("SELECT any(s.locators)"), "locators")

import duckdb  # noqa: E402
f = str(tmp / "t.parquet")
duckdb.sql("SELECT * FROM (VALUES (1, 11, 'FN42', 'IO91'), (1, 12, 'FN42', 'IO91'), (1, 12, 'FN42', 'IO91'), (5, 11, 'EN52', 'IO91')) "
           "t(tx_code, rx_device, tx_grid, rx_grid)").write_parquet(f)
check("the written trials are checked for unplaced receivers", X.check_trials(
    f, Sealed, {5: "K9SEA", 3: "G4AAA"}, {11: 3, 12: 3}, e.unplaced), (1, 0, 0, 2))

core = os.environ.get("IONIS_CORE")
if core:
    from ionis_extract import tier_a as A
    E.reads_only_keys(*((Path(core) / q).read_text() for q in (A.OPPORTUNITY, A.HEALTH, X.EVIDENCE)))
    print("PASS  the silver queries read none of the registry's evidence-dependent columns")
else:
    print("SKIP  the silver queries' own columns (set IONIS_CORE)")

print(f"\n{len(failures)} failures" if failures else "\nall pass")
sys.exit(1 if failures else 0)
