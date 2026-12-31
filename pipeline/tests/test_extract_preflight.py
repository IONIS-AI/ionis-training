"""Known answers for ionis_extract.preflight: a true configuration passes, and each planted fault is refused for its own reason.

Run from pipeline/:  uv run python tests/test_extract_preflight.py
"""

import copy
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ionis_extract import manifest as M, preflight as P  # noqa: E402

failures = []
SEALED, CHECK, CORE = "a" * 64, "b" * 64, "c" * 40


def report(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name} {detail}")
    if not ok:
        failures.append(name)


def refused(name, cfg, needle, configs=None):
    try:
        P.check(cfg, configs or CONFIGS)
        report(name, False, "passed")
    except ValueError as e:
        report(name, needle in str(e), f"({str(e)[:160]})")


def part(root, name, first, cycles, step=1, extra=None, null=False):
    """An extract part of one file: a row per `step` cycles from `first`."""
    root.mkdir(parents=True)
    f = root / "x.parquet"
    c = duckdb.connect()
    c.execute("SET TimeZone = 'UTC'")
    c.execute(f"COPY (SELECT TIMESTAMPTZ '{first}+00' + to_minutes((2 * i * {step})::INT) AS cycle FROM range({cycles}) t(i)"
              + (" UNION ALL SELECT NULL" if null else "") + f") TO '{f}' (FORMAT PARQUET)")
    n = c.execute(f"SELECT count(*) FROM '{f}'").fetchone()[0]
    return M.write(root, part=name, spec_version="t", silver={}, query_sha256="q", files={f: n}, extra=extra)


def trials(**over):
    e = {"split": ["2020-06-01", "2025-11-15"], "ionis_core_commit": CORE, "registry_check": {"comparison_sha256": CHECK},
         "sealed_exclusions": {"spec_sha256": SEALED, "seed": 28, "applied": "upstream"}}
    return {**e, **over}


with tempfile.TemporaryDirectory() as d:
    W, CONFIGS = Path(d), Path(d) / "configs"
    CONFIGS.mkdir()
    metrics = (ROOT / "configs" / "ionis-metrics-v1.json").read_bytes()
    (CONFIGS / "m.json").write_bytes(metrics)
    a = part(W / "a", "tier_a", "2025-11-15 00:00:00", 720, extra=trials())
    s = part(W / "s", "solar", "2025-11-14 00:00:00", 1440)
    good = {"claim": "hindcast", "metrics": {"file": "m.json", "sha256": M.sha256_file(CONFIGS / "m.json")},
            "data": {"tier_a": {"root": str(W / "a"), "manifest": a}, "solar": {"root": str(W / "s"), "manifest": s},
                     "sealed_spec_sha256": SEALED, "registry_check_sha256": CHECK, "ionis_core_commit": CORE}}
    got = P.check(good, CONFIGS)
    report("a true configuration passes, with what it verified",
           (got["tier_a"]["rows"], got["tier_a"]["last_cycle"], got["solar"]["rows"]) == (720, "2025-11-15T23:58:00+00:00", 1440), str(got["tier_a"]))

    def but(**data):
        c = copy.deepcopy(good)
        c["data"].update(data)
        return c

    def other(name, *args, part_name="tier_a", **kw):
        return {"root": str(W / name), "manifest": part(W / name, part_name, *args, **kw)}

    for k in ("claim", "metrics"):
        c = copy.deepcopy(good)
        del c[k]
        refused(f"no {k}", c, "lacks")
    c = copy.deepcopy(good)
    del c["data"]["sealed_spec_sha256"]
    refused("no sealed specification named", c, "data.sealed_spec_sha256")
    refused("a nowcast claim", {**good, "claim": "nowcast"}, "hindcast")
    refused("a checksum that is none", but(tier_a={"root": str(W / "a"), "manifest": "d20c"}), "not a SHA-256")
    refused("no metrics file named", {**good, "metrics": {"sha256": "0" * 64}}, "metrics.file")
    refused("no folder named", but(solar={"manifest": s}), "data.solar.root")
    refused("an extract built for testing, nothing sealed removed", but(tier_a=other("a0", "2025-11-15 00:00:00", 720, extra={"split": ["2020-06-01", "2025-11-15"], "sealed_exclusions": "not applied (testing only)"})), "without the sealed exclusion")
    refused("another extract", but(tier_a={"root": str(W / "a"), "manifest": "0" * 64}), "not the")
    refused("no extract there", but(tier_a={"root": str(W / "none"), "manifest": a}), "tier_a")
    refused("solar given as the trials", but(tier_a={"root": str(W / "s"), "manifest": s}), "this is the part 'solar'")
    refused("another sealed specification", but(sealed_spec_sha256="d" * 64), "another sealed specification")
    refused("another registry check", but(registry_check_sha256="d" * 64), "another registry check")
    refused("another ionis-core commit", but(ionis_core_commit="d" * 40), "another ionis-core commit")
    refused("a split ending elsewhere", but(tier_a=other("a1", "2025-11-15 00:00:00", 720, extra=trials(split=["2020-06-01", "2026-05-31"]))), "split ending 2026-05-31")
    refused("one row in the buffer, though the manifest says otherwise", but(tier_a=other("a2", "2025-11-15 00:00:00", 721, extra=trials())), "after training ends")
    refused("a row without a cycle", but(tier_a=other("a3", "2025-11-15 00:00:00", 700, extra=trials(), null=True)), "without a cycle")
    refused("solar that ends early", but(solar=other("s1", "2025-11-14 00:00:00", 1439, part_name="solar")), "less than the trials do")
    refused("solar with every other cycle", but(solar=other("s3", "2025-11-13 23:58:00", 721, step=2, part_name="solar")), "rows for")
    (CONFIGS / "m.json").write_bytes(metrics + b" ")
    refused("a changed metrics file", good, "is not the one named")
    m = json.loads(metrics)
    del m["primary"][1]
    (CONFIGS / "m2.json").write_text(json.dumps(m))
    refused("a metrics file without a primary metric", {**good, "metrics": {"file": "m2.json", "sha256": M.sha256_file(CONFIGS / "m2.json")}}, "primary metrics are")
    refused("no metrics file", {**good, "metrics": {"file": "none.json", "sha256": "0" * 64}}, "no metrics file")
    (CONFIGS / "m.json").write_bytes(metrics)
    (W / "a" / "x.parquet").write_bytes((W / "a" / "x.parquet").read_bytes()[:-1] + b"!")
    refused("a changed data file", good, "has changed")

    # through the runner: what passes is recorded, what is refused leaves no manifest, and nothing trains on this data yet
    s_only = part(W / "b", "tier_a", "2025-11-15 00:00:00", 720, extra=trials())
    good["data"]["tier_a"] = {"root": str(W / "b"), "manifest": s_only}
    good["metrics"] = {"file": "ionis-metrics-v1.json", "sha256": M.sha256_file(ROOT / "configs" / "ionis-metrics-v1.json")}

    def runner(name, cfg, *flags, env=None):
        (W / f"{name}.json").write_text(json.dumps({"name": name, **cfg}))
        e = {**os.environ, "IONIS_GIT_COMMIT": "e" * 40, "IONIS_LOCK_SHA256": "f" * 64, **(env or {})}
        r = subprocess.run([sys.executable, str(ROOT / "ionis_run.py"), str(W / f"{name}.json"), "--runs-dir", str(W / "runs"), *flags],
                           capture_output=True, text=True, env=e)
        return r.returncode, r.stdout + r.stderr, list((W / "runs" / name).glob("*/manifest.json"))

    code, text, made = runner("yes", good, "--preflight-only")
    ok = code == 0 and len(made) == 1 and "RUN_DIR=" in text
    rec = json.loads(made[0].read_text()) if ok else {}
    report("the runner records a passed preflight", ok and rec["verified"]["tier_a"]["rows"] == 720 and rec["git_commit"] == "e" * 40 and not made[0].stat().st_mode & 0o222, "" if ok else text[-300:])
    code, text, made = runner("no", {**good, "claim": "forecast"}, "--preflight-only")
    report("the runner refuses, and leaves no manifest", code != 0 and not made and "Preflight refused" in text and "RUN_DIR=" not in text)
    code, text, made = runner("bare", good, "--preflight-only", env={"IONIS_GIT_COMMIT": ""})
    report("the runner refuses without the wrapper", code != 0 and not made and "IONIS_GIT_COMMIT not set" in text)
    code, text, made = runner("train", good)
    report("the runner refuses to train on it", code != 0 and not made and "no V28 run type yet" in text)

print(f"\n{len(failures)} failures" if failures else "\nall pass")
sys.exit(1 if failures else 0)
