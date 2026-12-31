"""The data half of a V28 run's preflight: refuse to start on anything but the frozen inputs the configuration names.

Implements the training protocol §3 (ionis-devel planning/IONIS-TRAINING-PROTOCOL.md) for what exists before the model does: the claim, the
extract and its solar part by manifest checksum, the training dates, the sealed exclusion and registry check it was built with, and the
metrics file. The model's constraints, the split file, and the sealed pass on the prepared rows belong to the run type.
"""

import datetime as dt
import json
import re
from pathlib import Path

import duckdb

from ionis_eval import splits

from . import manifest

UTC = dt.timezone.utc
CYCLE = dt.timedelta(minutes=2)
_SHA = re.compile(r"[0-9a-f]{64}")
METRICS = ("heard_brier_skill", "power_bias_rmse", "power_distribution")
_FIELDS = {"claim", "data", "metrics"}
_DATA = {"tier_a", "solar", "sealed_spec_sha256", "registry_check_sha256", "ionis_core_commit"}


def _day(s):
    return dt.date.fromisoformat(s)


def _span(root, files):
    """First and last cycle over the files, read from the rows' own statistics, not from the manifest or the file names."""
    con = duckdb.connect()
    try:
        con.execute("SET TimeZone = 'UTC'")
        lo, hi, n, null = con.execute("SELECT min(cycle), max(cycle), count(*), count(*) - count(cycle) FROM read_parquet(?)",
                                      [[str(root / f["path"]) for f in files]]).fetchone()
    finally:
        con.close()
    return lo, hi, n, null


def check(cfg, configs):
    """What was verified, as a record for the run's manifest; ValueError naming every problem found otherwise.

    `cfg` is the run's configuration, `configs` the directory its metrics file is named in."""
    problems = []
    data = cfg.get("data", {})
    missing = sorted(_FIELDS - set(cfg)) + [f"data.{k}" for k in sorted(_DATA - set(data))]
    missing += [f"{name}.{k}" for name, obj, keys in (("metrics", cfg.get("metrics"), ("file", "sha256")),
                                                      *((f"data.{p}", data.get(p), ("root", "manifest")) for p in ("tier_a", "solar")))
                if obj is not None for k in keys if type(obj) is not dict or type(obj.get(k)) is not str]
    if missing:
        raise ValueError(f"the configuration lacks {missing}")
    shas = {"data.sealed_spec_sha256": data["sealed_spec_sha256"], "data.registry_check_sha256": data["registry_check_sha256"],
            "metrics.sha256": cfg["metrics"].get("sha256"), **{f"data.{p}.manifest": data[p].get("manifest") for p in ("tier_a", "solar")}}
    for name, v in shas.items():
        if type(v) is not str or not _SHA.fullmatch(v):
            problems.append(f"{name} is not a SHA-256: {v!r}")
    if cfg["claim"] != "hindcast":
        problems.append(f"the claim is {cfg['claim']!r}; V28's is 'hindcast'")
    if problems:
        raise ValueError("; ".join(problems))

    last_day = (splits.BUFFER_FROM - dt.timedelta(days=1)).date()
    out = {"claim": cfg["claim"]}

    path = Path(configs) / cfg["metrics"]["file"]
    if not path.is_file():
        problems.append(f"no metrics file {path}")
    elif manifest.sha256_file(path) != cfg["metrics"]["sha256"]:
        problems.append(f"the metrics file {path.name} is not the one named")
    else:
        m = json.loads(path.read_bytes())
        ids = [p.get("id") for p in m.get("primary", [])]
        if ids != list(METRICS):
            problems.append(f"the metrics file's primary metrics are {ids}, not {list(METRICS)}")
        out["metrics"] = {"file": path.name, "sha256": cfg["metrics"]["sha256"], "version": m.get("version")}

    parts = {}
    for part in ("tier_a", "solar"):
        root = Path(data[part]["root"]).expanduser()
        try:
            m = manifest.verify(root, data[part]["manifest"])
            if m["part"] != part:
                raise ValueError(f"this is the part {m['part']!r}")
            lo, hi, n, null = _span(root, m["files"])
            if n != m["rows"] or n == 0 or null:
                raise ValueError(f"{n} rows, {null} without a cycle; the manifest records {m['rows']}")
            if hi >= splits.BUFFER_FROM:
                raise ValueError(f"it holds a row of {hi.isoformat()}, after training ends")
        except (ValueError, OSError) as e:
            problems.append(f"{part}: {e}")
            continue
        parts[part] = m
        out[part] = {"manifest": data[part]["manifest"], "files": len(m["files"]), "rows": n, "first_cycle": lo.isoformat(), "last_cycle": hi.isoformat()}

    a, s = parts.get("tier_a"), parts.get("solar")
    if a and not (type(a.get("sealed_exclusions")) is dict and type(a.get("registry_check")) is dict):
        problems.append(f"tier_a was built without the sealed exclusion or the registry check: {a.get('sealed_exclusions')!r}"[:200])
        a = None
    if a:
        if _day(a["split"][1]) != last_day:
            problems.append(f"tier_a was built for a split ending {a['split'][1]}, not {last_day}")
        for what, got, want in (("sealed specification", a["sealed_exclusions"]["spec_sha256"], data["sealed_spec_sha256"]),
                                ("registry check", a["registry_check"]["comparison_sha256"], data["registry_check_sha256"]),
                                ("ionis-core commit", a["ionis_core_commit"], data["ionis_core_commit"])):
            if got != want:
                problems.append(f"tier_a was built with another {what}: {got}, not {want}")
        out["sealed_exclusions"] = {k: a["sealed_exclusions"][k] for k in ("spec_sha256", "seed", "applied")}
    if a and s:
        t = {p: [dt.datetime.fromisoformat(out[p][k]) for k in ("first_cycle", "last_cycle")] for p in ("tier_a", "solar")}
        if t["solar"][0] > t["tier_a"][0] or t["solar"][1] < t["tier_a"][1]:
            problems.append(f"solar covers {out['solar']['first_cycle']} to {out['solar']['last_cycle']}, less than the trials do")
        days = (t["solar"][1] - t["solar"][0] + CYCLE) / CYCLE
        if out["solar"]["rows"] != days:
            problems.append(f"solar has {out['solar']['rows']} rows for {days:.0f} cycles")
    if problems:
        raise ValueError("; ".join(problems))
    return out
