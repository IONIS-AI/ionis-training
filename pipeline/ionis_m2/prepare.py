"""The first run's rows: 40 m, October 2025, from the extract alone. Every trial of the chosen transmitters is kept or counted out under one reason, the first that applies.

    python -m ionis_m2.prepare OUT --extract DIR --health DIR --rx888 FILE        (OUT holds senders.json, from ionis_m2.senders)

- The slot was heard by two or more others (senders). The receiver passes all five checks of step 9 in that cycle; unknown never passes.
- **Lost uploads.** A receiver's cycle with no decode on any band, in a UTC hour in which it has one in 95 % or more of its cycles that month, is unknown, not "not heard": WsprDaemon's files were lost whole at times.
- The trial's state is known, and so is its stated power.
- 150 km or more: nearer is groundwave. No control point at 55 degrees or more of magnetic latitude, or within 20 of the magnetic equator at any hour (stricter than DC7, which says after sunset).
"""

import json
import math
from pathlib import Path

import numpy as np

from ionis_eval import grouping, strata
from ionis_extract import manifest

from . import health as H
from . import witness as W

BAND, NEAR_KM, HOP_KM, AURORAL, EQUATORIAL, USUAL = 105, 150, 3000, 55, 20, 0.95


def lost_uploads(here, heard):
    """Slots of the month with a record and no decode on any band, in a UTC hour in which the receiver nearly always has one."""
    hour = np.arange(W.SLOTS) // 30 % 24
    share = np.bincount(hour, here & heard, 24) / np.maximum(1, np.bincount(hour, here, 24))
    return here & ~heard & (share[hour] >= USUAL)


def magnetic(a, b):
    """(highest, lowest) absolute magnetic latitude of the path's hop control points, one a hop of 3,000 km or less."""
    p, q = (grouping.locator_centre(x) for x in (a, b))
    u, v = (np.array(grouping._unit_vector(*x)) for x in (p, q))
    n, turn, out = max(1, math.ceil(grouping.distance_km(p, q) / HOP_KM)), math.acos(float(np.clip(u @ v, -1, 1))), []
    for f in (np.arange(n) + 0.5) / n:
        w = (math.sin((1 - f) * turn) * u + math.sin(f * turn) * v) / math.sin(turn) if turn > 1e-6 else u
        out.append(abs(strata.magnetic_latitude(math.degrees(math.atan2(w[2], math.hypot(w[0], w[1]))), math.degrees(math.atan2(w[1], w[0])))))
    return max(out), min(out)


def receivers(db, health, rx888):
    """[receiver, slot, noise, state] of every receiver cycle on the band in the month; state 0 good, 1 fails or unknown, 2 lost upload."""
    files = [str(Path(health) / f"2025-{m:02d}.parquet") for m in range(6, 12)]            # the rules look up to 60 days back and 14 ahead
    lo, hi = H.epoch(W.T.FIRST), H.epoch(W.T.LAST)
    out = []
    for (d,) in db.execute("SELECT DISTINCT device FROM read_parquet(?) WHERE band = ? AND segment = 'main' AND time >= ? AND time < ? ORDER BY 1", [files, BAND, lo, hi]).fetchall():
        r = {k: np.ma.filled(v, np.nan) if k in ("rms", "dt") else np.asarray(v) for k, v in db.execute(
            "SELECT band, segment, time, rms, ov, dt, h24, heard FROM read_parquet(?) WHERE device = ? ORDER BY band, segment, time", [files, d]).fetchnumpy().items()}
        heard, known, day = r["heard"].astype(bool), np.isfinite(r["dt"]), r["time"] // H.DAY
        at, first = np.unique(r["time"][known], return_index=True)
        on = r["band"] == BAND
        k = np.flatnonzero(on & (r["segment"] == "main"))
        t, rms = r["time"][k], r["rms"][k].astype(float)
        days = H.daily(t, rms)
        state = np.stack([H.constant(rms), H.floor(*days)[np.searchsorted(days[0], t // H.DAY)], H.clock(t, at, r["dt"][known].astype(float)[first])[0],
                          H.overload(r["ov"][k], d in rx888, day[k], np.unique(day[r["ov"] > 0])), H.schedule(t, r["time"][on & heard], r["h24"][k])], 1)
        w = (r["time"] >= lo) & (r["time"] < hi)
        here, any_band = np.zeros(W.SLOTS, bool), np.zeros(W.SLOTS, bool)
        slot = (r["time"][w] - lo) // 120
        here[slot] = True
        any_band[slot[heard[w]]] = True
        lost, o = lost_uploads(here, any_band), (t >= lo) & (t < hi)
        s = (t[o] - lo) // 120
        out.append(np.stack([np.full(len(s), d), s, rms[o], np.where((state[o] != H.PASS).any(1), 1, np.where(lost[s], 2, 0))], 1))
    return np.concatenate(out)


REASONS = (("slot not heard by two others", "s.slot IS NULL"), ("receiver fails a check, or is unknown", "ifnull(k.bad, 1) = 1"), ("lost upload", "k.bad = 2"), ("state unknown", "e.state = 'unknown'"),
           ("no stated power", "e.tx_power_dbm IS NULL"), ("under 150 km", f"e.distance_km < {NEAR_KM}"), ("auroral control point", f"m.hi >= {AURORAL}"), ("equatorial control point", f"m.lo <= {EQUATORIAL}"))


def main(argv=None):
    import argparse

    import duckdb
    import pandas as pd
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("out")
    for a in ("--extract", "--health", "--rx888"):
        p.add_argument(a, required=True)
    a = p.parse_args(argv)
    out, db = Path(a.out), duckdb.connect()
    db.execute("SET TimeZone = 'UTC'")
    db.execute("SET memory_limit = '40GB'")
    senders = [x for x in json.loads((out / "senders.json").read_text()) if x["band"] == BAND]
    k = receivers(db, a.health, set(json.loads(Path(a.rx888).read_text())["receivers"]))
    db.register("s", pd.DataFrame(np.concatenate([np.stack([np.full(len(x["use"]), x["tx"]), x["use"]], 1) for x in senders]), columns=["tx", "slot"]))
    db.register("k", pd.DataFrame({"rx": k[:, 0].astype("i8"), "slot": k[:, 1].astype("i8"), "noise": k[:, 2], "bad": k[:, 3].astype("i8")}))
    db.register("chosen", pd.DataFrame({"tx": [x["tx"] for x in senders]}))
    db.execute(f"CREATE TABLE e AS SELECT *, (epoch(cycle)::BIGINT - {W.T0}) // 120 AS slot FROM read_parquet('{Path(a.extract)}/tier_a/2025/10/*.parquet') WHERE band = {BAND} AND segment = 'main' AND mode = 'WSPR-2' AND tx_code IN (SELECT tx FROM chosen)")
    db.register("m", pd.DataFrame([(x, y, *magnetic(x, y)) for x, y in db.execute("SELECT DISTINCT tx_grid, rx_grid FROM e").fetchall()], columns=["tx_grid", "rx_grid", "hi", "lo"]))
    db.execute(f"CREATE TABLE j AS SELECT e.tx_code::BIGINT AS tx, e.rx_device::BIGINT AS rx, e.slot, e.tx_grid, e.rx_grid, e.state = 'decoded' AS decoded, e.snr, e.tx_power_dbm AS power, k.noise, e.distance_km AS km, e.azimuth, e.crowding,"
               f" e.rx_generation AS generation, e.mid_solar_hour, e.mid_elevation, e.tx_elevation, e.rx_elevation, CASE {' '.join(f'WHEN {c} THEN {i}' for i, (_, c) in enumerate(REASONS, 1))} ELSE 0 END AS why"
               " FROM e LEFT JOIN s ON s.tx = e.tx_code AND s.slot = e.slot LEFT JOIN k ON k.rx = e.rx_device AND k.slot = e.slot LEFT JOIN m USING (tx_grid, rx_grid)")
    total, joined = db.execute("SELECT (SELECT count(*) FROM e), (SELECT count(*) FROM j)").fetchone()
    if total != joined:
        raise SystemExit(f"{joined} rows after the joins, {total} before")
    counts = dict(db.execute("SELECT why, count(*) FROM j GROUP BY 1").fetchall())
    f = out / "rows.parquet"
    db.execute(f"COPY (SELECT * EXCLUDE (why) FROM j WHERE why = 0 ORDER BY tx, rx, slot) TO '{f}' (FORMAT parquet)")
    kept = dict(zip(("rows", "decoded", "transmitters", "receivers", "paths"), db.execute("SELECT count(*), count(*) FILTER (decoded), count(DISTINCT tx), count(DISTINCT rx), count(DISTINCT (tx, rx)) FROM j WHERE why = 0").fetchone()))
    result = {"band": "40 m", "month": "2025-10", "trials_of_the_chosen_transmitters": total, "left_out": {r: counts.get(i, 0) for i, (r, _) in enumerate(REASONS, 1)}, "kept": kept,
              "receiver_cycles": {n: int((k[:, 3] == i).sum()) for i, n in enumerate(("good", "fail or unknown", "lost upload"))}, "sha256": manifest.sha256_file(f)}
    (out / "rows.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
