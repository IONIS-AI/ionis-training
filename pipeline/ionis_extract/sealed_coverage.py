"""The coverage check before the sealed set is frozen (SPLITS.md §3): what the sealed exclusion would remove from
training, and how many sealed trials it would yield, from pre-cutoff counts only.

The station groups are built from the registry (station.site, the version named) by ionis_eval.grouping, and the
sealed set drawn by ionis_eval.sealed.draw from the seed given: by the seeded rule alone, without looking at any
outcome. The counts are Tier A trials of sampled pre-cutoff days, grouped by (transmitter group, receiver group,
path block); a trial's receiver is its device's site, its transmitter its station code (a site). A trial whose
transmitter has no code belongs to no group: it is counted, and no station exclusion can reach it.

`removed_share` counts the trials the exclusion drops directly (an end in a sealed group, or a sealed path). It is a
**lower bound**: excluding upstream also removes a trial whose only independent evidence came from a sealed
receiver, which only rebuilding the days with the exclusion applied can count (E2's deletion test). The yield
figures are per sampled day; scaled to the sealed period's days they give the expected sealed-period
yield. Nothing here freezes anything: a person reads the result first (SPLITS.md §3, KI7MT's sign-off).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ionis_eval import grouping, sealed, splits  # noqa: E402

SITES = """
SELECT site_id, callsign, toString(square) AS square, locators, toString(status) AS status
FROM station.site WHERE registry_version = {version:UInt32}
"""
DEVICES = "SELECT device_id, site_id FROM station.device WHERE registry_version = {version:UInt32}"


def groups_from_registry(client, version):
    """{site_id: group id} for every site of the registry version, and the audit build_groups returns."""
    rows = client.query(SITES, parameters={"version": version}).result_rows
    sites = [{"site_id": int(r[0]), "callsign": r[1], "square": r[2], "locators": list(r[3] or []), "status": r[4]}
             for r in rows]
    out = grouping.build_groups(sites)
    return out["group"], out["audit"], len(sites)


def counts_from_tier_a(files, site_group, device_site):
    """[(tx_group, rx_group, path_block, n)] from Tier A Parquet files, and the trials whose transmitter has no
    group (no code) or receiver has none (a device outside the registry version)."""
    import duckdb
    con = duckdb.connect()
    try:
        rows = con.execute(
            "SELECT tx_code, rx_device, tx_grid, rx_grid, count(*) FROM read_parquet(?) "
            "WHERE tx_grid IS NOT NULL AND rx_grid IS NOT NULL GROUP BY ALL", [[str(f) for f in files]]).fetchall()
        no_square = con.execute("SELECT count(*) FROM read_parquet(?) WHERE tx_grid IS NULL OR rx_grid IS NULL",
                                [[str(f) for f in files]]).fetchone()[0]
    finally:
        con.close()
    acc, no_tx, no_rx = {}, 0, 0
    for tx_code, rx_device, tx_grid, rx_grid, n in rows:
        txg = site_group.get(int(tx_code)) if tx_code is not None else None
        rx_site = device_site.get(int(rx_device)) if rx_device is not None else None
        rxg = site_group.get(rx_site) if rx_site is not None else None
        if txg is None:
            no_tx += n
        if rxg is None:
            no_rx += n
        key = (txg or "", rxg or "", splits.path_block(tx_grid, rx_grid))
        acc[key] = acc.get(key, 0) + int(n)
    return [(a, b, c, n) for (a, b, c), n in acc.items()], {"tx_no_group": no_tx, "rx_no_group": no_rx,
                                                            "no_square": int(no_square)}


def run(client, version, seed, files, sampled_days, sealed_days):
    site_group, audit, n_sites = groups_from_registry(client, version)
    device_site = {int(d): int(s) for d, s in client.query(DEVICES, parameters={"version": version}).result_rows}
    groups = set(site_group.values())
    stations, paths = sealed.draw(groups, seed)
    counts, unplaced = counts_from_tier_a(files, site_group, device_site)
    cov = sealed.coverage(counts, stations, paths)
    scale = sealed_days / sampled_days
    return {"registry_version": version, "seed": seed, "sites": n_sites, "groups": len(groups),
            "sealed_groups": len(stations), "sealed_path_blocks": len(paths), "sampled_days": sampled_days,
            "coverage": cov, "removed_share_is": "a lower bound: direct exclusions only (see the module's note)",
            "unplaced": unplaced,
            "expected_sealed_period": {"days": sealed_days,
                                       "sealed_path_trials": round(cov["sealed_path_trials"] * scale),
                                       "both_ends_sealed_trials": round(cov["both_ends_sealed_trials"] * scale)},
            "largest_groups": audit.get("largest", [])[:5] if isinstance(audit, dict) else None}
