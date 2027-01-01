"""Step 10: which transmitters can be shown to have been sending, from the extract alone (October 2025, KI7MT 2027-01-01).

The witness is all other receivers together. Take the even minutes of the hour in which a station is heard in 90 % or more of the hours: N slots, fixed by the clock. It sent in T of them and others
decoded it in D, so N >= T >= D. If D is 98 % of N, it was sending in at least 98 % of them, and at most 2 % went unheard by everyone. Distance plays no part in that.

- A slot counts as heard only with TWO receivers or more besides the trial's own (`evidence_receivers`): one alone may be beside a transmitter whose signal never leaves the site.
- The station must also be decoded at 300 km or more by some receiver in the extract.
- Odd days are judged on the even days' minutes and the other way round; 98 % in each half, and in each class of sun height at the transmitter that has 90 slots; day and night must both have 90.
- One stated power all month. A trial without one (its evidence disagreed or gave none) is left out; it says nothing about the station.
- A trial is used only if its slot was heard. Nothing here looks at who didn't hear it.

    python -m ionis_m2.senders OUT --extract DIR
"""

import json
from pathlib import Path

import numpy as np

from . import bands
from . import witness as W

HEARD_BY, FAR_KM = 2, 300


def judge(slot, elevation, rate=W.RATE):
    """One transmitter and band: the slots in which it was heard, and the sun's height there. Returns (why not, the month's judged slots, which of them were heard)."""
    heard = np.zeros(W.SLOTS, bool)
    heard[slot] = True
    grid = heard.reshape(W.DAYS, W.HOURS, W.MINUTES)
    odd, even = W.patterns(grid)
    due = np.zeros_like(grid)
    due[W.ODD], due[~W.ODD] = even, odd
    if not odd.any() or not even.any():
        return ["no pattern in a half"], np.flatnonzero(due.reshape(-1)), heard
    under = lambda d, n: d < rate * n - 1e-9
    why = ["under the rate in a half"] if any(under((grid[h] & due[h]).sum(), due[h].sum()) for h in (W.ODD, ~W.ODD)) else []
    due = due.reshape(-1)
    order = np.argsort(slot)
    height = np.interp(np.arange(W.SLOTS), np.asarray(slot)[order], np.asarray(elevation)[order])
    kind = np.where(height > 6, 0, np.where(height < -6, 2, 1))
    n, d = (np.bincount(kind[m], minlength=3) for m in (due, due & heard))
    if n[0] < W.ENOUGH or n[2] < W.ENOUGH:
        why.append("too few day or night slots")
    if any(under(a, b) for a, b in zip(d, n) if b >= W.ENOUGH):
        why.append("under the rate in a class")
    return why, np.flatnonzero(due), heard


def read(extract):
    """One line a transmitter, band and slot; and one a transmitter and band, over all its trials."""
    import duckdb
    db = duckdb.connect()
    db.execute("SET TimeZone = 'UTC'")
    db.execute("SET memory_limit = '40GB'")
    at = f"read_parquet('{Path(extract)}/tier_a/2025/10/*.parquet') WHERE mode = 'WSPR-2' AND segment = 'main' AND tx_code IS NOT NULL AND band BETWEEN 102 AND 111"
    db.execute(f"CREATE TABLE slots AS SELECT tx_code, band, (epoch(cycle)::BIGINT - {W.T0}) // 120 AS slot, max(evidence_receivers) AS others, max(tx_elevation) AS height,"
               f" count(*) FILTER (state = 'decoded') AS decoded, count(*) FILTER (state = 'not_decoded') AS not_decoded, count(*) AS trials, count(*) - count(tx_power_dbm) AS no_power,"
               f" bool_or(state = 'decoded' AND distance_km >= {FAR_KM}) AS far FROM {at} GROUP BY ALL")
    db.execute(f"CREATE TABLE power AS SELECT tx_code, band, min(tx_power_dbm) AS low, max(tx_power_dbm) AS high FROM {at} GROUP BY ALL")
    return db


def choose(db, heard_by=HEARD_BY):
    """A line for each transmitter and band with a full month's possibility: why it fails, and its counts over the judged slots that were heard."""
    least = int(W.PATTERN * W.DAYS * W.HOURS)
    d = db.execute(f"SELECT * FROM slots SEMI JOIN (SELECT tx_code, band FROM slots WHERE others >= {heard_by} GROUP BY ALL HAVING count(*) >= {least}) USING (tx_code, band) ORDER BY tx_code, band, slot").fetchnumpy()
    power = {(t, b): (low, high) for t, b, low, high in db.execute("SELECT * FROM power").fetchall()}
    tx, band = d["tx_code"].astype("i8"), d["band"].astype("i8")
    edge = np.flatnonzero(np.r_[True, (tx[1:] != tx[:-1]) | (band[1:] != band[:-1]), True])
    out = []
    for a, b in zip(edge[:-1], edge[1:]):
        part = {k: np.asarray(v[a:b]) for k, v in d.items()}
        ok = part["others"] >= heard_by
        why, due, heard = judge(part["slot"][ok], part["height"][ok])
        low, high = power[int(tx[a]), int(band[a])]
        if low is None or low != high:
            why.append("stated power changes")
        use = ok & np.isin(part["slot"], due)
        far = float(part["far"][use].mean()) if use.any() else 0.0
        if far == 0:
            why.append("never decoded at 300 km")
        out.append({"tx": int(tx[a]), "band": int(band[a]), "why": why, "slots": len(due), "missed": int((~heard[due]).sum()), "far_share": round(far, 4), "_use": part["slot"][use],
                    **{k: int(part[k][use].sum()) for k in ("decoded", "not_decoded", "trials", "no_power")}})
    return out


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("out")
    p.add_argument("--extract", required=True)
    a = p.parse_args(argv)
    db, out = read(a.extract), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    report = {}
    for need in (1, 2, 3):
        got = choose(db, need)
        good = [x for x in got if not x["why"]]
        report[need] = {bands.name(b): {"transmitters": len(v), **{k: sum(x[k] for x in v) for k in ("slots", "missed", "decoded", "not_decoded")}} for b in sorted({x["band"] for x in good}) for v in [[x for x in good if x["band"] == b]]}
        if need == HEARD_BY:
            (out / "senders.json").write_text(json.dumps([{**{k: v for k, v in x.items() if k != "_use"}, "use": x["_use"].tolist()} for x in good]))
            lines = [{k: v for k, v in x.items() if k not in ("_use",)} for x in got if x["band"] == 105 and "no pattern in a half" not in x["why"]]
            (out / "lines-40m.json").write_text(json.dumps(lines, indent=0))
    (out / "senders-counts.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
