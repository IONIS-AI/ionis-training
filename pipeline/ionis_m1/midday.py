"""M1, the midday trough (V28 plan M1 and DC3; first-run plan step 8).

The study of missing decodes found that 10 m transmissions declaring 23 dBm were heard least around 13 UTC. Is that the band, or which
stations were on and how far apart? This repeats its query (PHASE-5-EMPIRICAL-NEGATIVES.md §5) by distance, corridor and solar time.

**The measure.** In each 2-minute slot the transmitters heard by a chosen receiver, and the chosen receivers that heard one, are the
stations known to be on. Every (transmitter, receiver) pair of them is a candidate; the measure is the share of candidates heard. The chosen
receivers have at least 300 spots and a lowest SNR of -30 dB or less on that band in that month. A station's square in a slot is the one it
was reported with most often there (ties: the first alphabetically).

It proves no receiver was listening and controls nobody's noise, so it says nothing about how often a band is open, or about the night.

**Sealed stations and paths** go before anything is computed, receivers included. A row with no usable square at both ends can't be checked
and goes too, as does one with a callsign that is empty or holds anything but letters, digits and / - _ . ('<K1ABC>' would not be known as K1ABC).
A candidate pair on a sealed path is no candidate: left in, it would count as never heard. Cycles whose reports are known to be
incomplete (`coverage_unknown`) are left out whole.

**Decided before any data was read:**
- Midday, by solar time at the path's midpoint, is 11-13 h; its shoulders are 8-10 h and 14-16 h. By UTC, around the 13 UTC minimum of the
  study: 12-14, 9-11 and 15-17 h.
- depth = midday's rate / the lower shoulder's. With a 95 % interval from resampling days: a **trough** if the interval lies below 0.95, **none**
  if above, else **unclear**. Fewer than 1,000 candidates or 30 heard in any of the three windows: **too few**.
- The *fixed mix* is the UTC curve every window would have with the month's own average mix of distance bins and corridors: composition removed.
  It uses the cells with candidates in all three windows. They must hold 95 % of all candidates, or it is **too few**, as with the minimums above.
- On 10 m, if the UTC curve has a trough, and still has one over the fixed mix's cells: **not removed by distance and corridor mix** if the fixed mix, 2,000-4,000 km or
  4,000-8,000 km (these two by solar time) has one; **removed by distance and corridor mix** if all three have none; otherwise **not settled**.
- The mix holds distance and corridor fixed, not which stations are on: weak stations joining at midday can still make a trough inside a bin. So
  "not removed" does not show that the band closes.
- Days are resampled one at a time, but conditions last several days, so the intervals are probably too narrow.
- 80 m is judged by what its plan expects: a midday trough at 100-500 and 500-1,500 km, none in groundwave.
- January 2025 is the result. January 2026 is a comparison that sets nothing, and its figures won't equal the study's: sealed stations and
  paths are gone and the archive has been corrected since.
"""

import datetime as dt
import json
import math
import os
import re
import resource
from pathlib import Path

import duckdb
import numpy as np

from ionis_eval import splits, strata
from ionis_eval.grouping import EARTH_KM
from ionis_extract import guard

UTC = dt.timezone.utc
BANDS = {10: 111, 80: 103}
# one scan each: source, first day, day after the last, bands
READS = {"silver-2025-01": ("silver", "2025-01-01", "2025-02-01", (10, 80)),
         "silver-2026-01": ("silver", "2026-01-01", "2026-02-01", (10, 80)),
         "bronze-2026-01": ("bronze", "2026-01-01", "2026-02-01", (10,))}
LIMITS = {"max_execution_time": 600, "max_memory_usage": 4_000_000_000, "max_threads": 8,
          "max_bytes_before_external_group_by": 1_000_000_000, "max_bytes_before_external_sort": 1_000_000_000}
ROW = np.dtype([("time", "<u4"), ("cycle", "<u4"), ("tx", "S16"), ("rx", "S16"), ("txg", "S4"), ("rxg", "S4"),
                ("snr", "i1"), ("dbm", "i1"), ("wspr2", "u1"), ("unknown", "u1"), ("band", "<i4")])
_COLS = {"silver": "toUnixTimestamp(timestamp), toUnixTimestamp(cycle), toFixedString(toString(tx_call), 16), toFixedString(toString(rx_call), 16),"
                   " tx_grid, rx_grid, snr, power_dbm, toUInt8(mode = 'WSPR-2'), toUInt8(coverage_unknown), band",
         # bronze has no cycle and no coverage flag; its WSPRnet mode code 1 stands for WSPR-2
         "bronze": "toUnixTimestamp(timestamp), toUInt32(intDiv(toUnixTimestamp(timestamp), 120) * 120), callsign, reporter,"
                   " toFixedString(substring(toString(grid), 1, 4), 4), toFixedString(substring(toString(reporter_grid), 1, 4), 4),"
                   " snr, power, toUInt8(code = 1), toUInt8(0), band"}
_CALL = re.compile(rb"[A-Za-z0-9/_.-]+")
CORRIDORS = ("EU-internal", "EU-NA", "NA-internal", "other")
LABELS = {10: ("0-150", "150-1,000", "1,000-2,000", "2,000-4,000", "4,000-8,000", "over 8,000"),
          80: ("0-100", "100-500", "500-1,500", "1,500-3,500", "over 3,500")}
SOLAR, BY_UTC = ((8, 9), (11, 12), (14, 15)), ((9, 10), (12, 13), (15, 16))      # shoulder, midday, shoulder
LIMIT, MIN_CANDIDATES, MIN_HEARD, DRAWS, SEED, COVERED = 0.95, 1000, 30, 2000, 28, 0.95


# ---- reading: unfiltered rows stay in this process's memory ----

def where(source, first, last, bands):
    if dt.datetime.fromisoformat(last).replace(tzinfo=UTC) > splits.SEALED_FROM:
        raise ValueError(f"{last} is past the start of the sealed period")
    return (f"FROM wspr.{source} WHERE band IN ({', '.join(str(BANDS[b]) for b in bands)})"
            f" AND timestamp >= toDateTime('{first} 00:00:00', 'UTC') AND timestamp < toDateTime('{last} 00:00:00', 'UTC')")


def _square(g):
    """Each value's square as lon_field*1800 + lat_field*100 + digits, or -1 where it is no usable square."""
    b = np.frombuffer(np.char.upper(g).astype("S4").tobytes(), "u1").reshape(-1, 4).astype("i4")
    ok = (b[:, :2] >= 65).all(1) & (b[:, :2] <= 82).all(1) & (b[:, 2:] >= 48).all(1) & (b[:, 2:] <= 57).all(1)
    return np.where(ok, (b[:, 0] - 65) * 1800 + (b[:, 1] - 65) * 100 + (b[:, 2] - 48) * 10 + b[:, 3] - 48, -1)


def _block(a, b):
    """A pair of squares' path block, exclusion.block_code's integer."""
    ea, eb = (a // 1800 // 2 * 9 + a // 100 % 18 // 2 for a in (a, b))
    return np.minimum(ea, eb) * 81 + np.maximum(ea, eb)


def keep(rows, sealed, blocks, lo, hi):
    """(the rows that may be used, the counts of what was dropped). `sealed` says whether a callsign is; `blocks` are sealed."""
    if len(rows) and not (rows["time"].min() >= lo and rows["time"].max() < hi):
        raise ValueError("a row outside the days asked for")
    a, b = _square(rows["txg"]), _square(rows["rxg"])
    square = (a >= 0) & (b >= 0)
    station, unreadable = np.zeros(len(rows), bool), np.zeros(len(rows), bool)
    for end in ("tx", "rx"):
        names, at = np.unique(rows[end], return_inverse=True)
        good = [bool(_CALL.fullmatch(n)) for n in names]
        unreadable |= ~np.array(good, bool)[at]
        station |= np.array([g and sealed(n.decode()) for n, g in zip(names, good)], bool)[at]
    path = square & np.isin(_block(a, b), blocks)
    ok = square & ~station & ~path & ~unreadable
    return rows[ok], {"read": len(rows), "sealed_station": int(station.sum()), "unreadable_callsign": int((unreadable & ~station).sum()),
                      "sealed_path_only": int((path & ~station & ~unreadable).sum()), "no_square_only": int((~square & ~station & ~unreadable).sum()), "kept": int(ok.sum())}


def fetch(client, name, sealed, blocks, out):
    """One scan, filtered as it arrives; the kept rows of each band go to `out`. Returns the counts."""
    source, first, last, bands = READS[name]
    w = where(source, first, last, bands)
    lo, hi = (int(dt.datetime.fromisoformat(d).replace(tzinfo=UTC).timestamp()) for d in (first, last))
    client.before(name, out)
    expected = client.query(f"SELECT count() {w}").result_rows[0][0]
    kept, total, left = [], {}, b""
    s = client.raw_stream(f"SELECT {_COLS[source]} {w}", fmt="RowBinary")
    try:
        while True:
            more = s.read(ROW.itemsize << 20)
            data = left + more
            n = len(data) // ROW.itemsize * ROW.itemsize
            left = data[n:]
            if n:
                rows, c = keep(np.frombuffer(data[:n], ROW), sealed, blocks, lo, hi)
                kept.append(rows.copy())
                total = {k: total.get(k, 0) + v for k, v in c.items()}
            if not more:
                break
    finally:
        s.close()
    if left or total.get("read", 0) != expected:
        raise ValueError(f"{name}: {total.get('read', 0)} whole rows arrived, {expected} expected")
    rows = np.concatenate(kept)
    check = keep(rows, sealed, blocks, lo, hi)[1]          # again, over what is about to be written
    if check["kept"] != len(rows):
        raise ValueError(f"{name}: the kept rows still hold {len(rows) - check['kept']} that may not be used")
    total["coverage_unknown_kept"] = int((rows["unknown"] != 0).sum())
    for b in bands:
        np.save(out / f"{name}-{b}m.npy", rows[rows["band"] == BANDS[b]])
    return total


def read_all(client, spec, out):
    """The registry, the sealed set (its copy deleted once read), and the three scans, one at a time."""
    from ionis_extract import exclusion, sealed_coverage
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    guard.required(client)
    out = Path(out)
    out.mkdir(mode=0o700)
    client.before("the registry", out)
    group, _, n = sealed_coverage.groups_from_registry(client, 2)
    calls = {int(i): s for i, s in client.query("SELECT site_id, callsign FROM station.site WHERE registry_version = 2").result_rows}
    s = exclusion.Sealed(str(spec), group, calls, 28)
    for p in Path(spec).parent.glob(Path(spec).name + "*"):
        p.unlink()
    report = {"registry": {"version": 2, "sites": n}, "sealed": {"spec_sha256": s.checksum, "decides_by_sha256": s.fingerprint()}, "reads": {}}
    print(f"registry: {n:,} sites; sealed copy deleted", flush=True)
    for name in READS:
        report["reads"][name] = fetch(client, name, s.call, np.array(sorted(s.blocks)), out)
        print(name, report["reads"][name], flush=True)
    np.save(out / "sealed-blocks.npy", np.array(sorted(s.blocks)))      # the pairs to leave out of the candidates; deleted by `finish`
    os.chmod(out / "sealed-blocks.npy", 0o600)
    (out / "reads.json").write_text(json.dumps(report, indent=1))
    return report


# ---- counting ----

def _centre(sq):
    return sq // 100 % 18 * 10 - 90 + sq % 10 + 0.5, sq // 1800 * 20 - 180 + sq // 10 % 10 * 2 + 1.0


def _region(lat, lon):
    """1 Europe, 2 North America, 0 elsewhere: boxes over the square's centre."""
    return np.where((lat >= 35) & (lat <= 72) & (lon >= -12) & (lon <= 40), 1,
                    np.where((lat >= 15) & (lat <= 75) & (lon >= -170) & (lon <= -50), 2, 0))


def geometry(a, b, band, blocks):
    """Per pair of squares: usable (no sealed path), distance bin, corridor, midpoint longitude."""
    (la, lo), (lb, lp) = _centre(a), _centre(b)
    p1, p2, l1, dl = np.radians(la), np.radians(lb), np.radians(lo), np.radians(lp - lo)
    h = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    km = 2 * EARTH_KM * np.arcsin(np.minimum(1, np.sqrt(h)))
    mid = np.degrees(l1 + np.arctan2(np.cos(p2) * np.sin(dl), np.cos(p1) + np.cos(p2) * np.cos(dl)))
    edges = strata.EDGES_80M if band in strata.LOW_BANDS else strata.EDGES_10M
    r = np.sort(np.stack([_region(la, lo), _region(lb, lp)]), axis=0)
    corridor = np.select([(r == 1).all(0), (r[0] == 1) & (r[1] == 2), (r == 2).all(0)], [0, 1, 2], 3)
    return ~np.isin(_block(a, b), blocks), np.searchsorted(edges, km, side="right"), corridor, mid


def equation_of_time_h(day):
    """Apparent minus mean solar time in hours, within about half a minute (Spencer's series, first terms)."""
    g = 2 * math.pi * (day.timetuple().tm_yday - 1) / 365
    return (229.18 / 60) * (0.000075 + 0.001868 * math.cos(g) - 0.032077 * math.sin(g) - 0.014615 * math.cos(2 * g) - 0.040849 * math.sin(2 * g))


def count(rows, band, blocks, wspr2_only=False):
    """(candidates, heard), each [day, UTC hour, solar hour, distance bin, corridor], and what went in."""
    info = {"rows": len(rows)}
    db = duckdb.connect()
    db.execute("SET temp_directory = ''")
    day0 = int(rows["time"].min()) // 86400
    names, at = np.unique(np.concatenate([rows["tx"], rows["rx"]]), return_inverse=True)
    import pandas as pd
    df = pd.DataFrame({"slot": rows["time"].astype("i8") // 120, "tx": at[:len(rows)], "rx": at[len(rows):], "txg": _square(rows["txg"]),
                       "rxg": _square(rows["rxg"]), "snr": rows["snr"], "dbm": rows["dbm"], "wspr2": rows["wspr2"], "unknown": rows["unknown"]})
    db.register("df", df)
    db.execute("CREATE TABLE r AS SELECT * FROM df WHERE slot NOT IN (SELECT slot FROM df WHERE unknown <> 0)" + (" AND wspr2 = 1" if wspr2_only else ""))
    db.execute("CREATE TABLE chosen AS SELECT rx FROM r GROUP BY rx HAVING count(*) >= 300 AND min(snr) <= -30")
    db.execute("CREATE TABLE p AS SELECT * FROM r WHERE dbm = 23 AND rx IN (SELECT rx FROM chosen)")
    for e in ("tx", "rx"):
        db.execute(f"CREATE TABLE {e}_at AS SELECT slot, {e}, arg_min({e}g, (-n, {e}g)) AS g FROM"
                   f" (SELECT slot, {e}, {e}g, count(*) AS n FROM p GROUP BY ALL) GROUP BY slot, {e}")
    a, b = (np.array([x[0] for x in db.execute(f"SELECT DISTINCT g FROM {e}_at ORDER BY g").fetchall()], "i8") for e in ("tx", "rx"))
    ga, gb = np.repeat(a, len(b)), np.tile(b, len(a))
    ok, bins, cor, mid = geometry(ga, gb, band, blocks)
    geo = pd.DataFrame({"a": ga, "b": gb, "bin": bins, "cor": cor, "mid": mid})[ok]
    db.register("geo_df", geo)
    db.execute("CREATE TABLE geo AS SELECT * FROM geo_df")
    days = int(rows["time"].max()) // 86400 - day0 + 1
    eot = pd.DataFrame({"day": range(days), "eot": [equation_of_time_h(dt.date(1970, 1, 1) + dt.timedelta(days=day0 + i)) for i in range(days)]})
    db.register("eot", eot)
    key = (f"slot // 720 - {day0} AS day, slot % 720 // 30 AS hour,"
           f" floor(((slot % 720) / 30.0 + 1 / 60.0 + mid / 15.0 + eot + 48) % 24)::INT AS solar, bin, cor")
    out = []
    for what, sql in (("candidates", f"SELECT {key}, sum(t.n * r.n) FROM (SELECT slot, g, count(*) AS n FROM tx_at GROUP BY ALL) t"
                                     " JOIN (SELECT slot, g, count(*) AS n FROM rx_at GROUP BY ALL) r USING (slot)"),
                      ("heard", f"SELECT {key}, count(*) FROM (SELECT DISTINCT slot, tx, rx FROM p) h JOIN tx_at t USING (slot, tx)"
                                " JOIN rx_at r USING (slot, rx)")):
        got = db.execute(f"{sql} JOIN geo ON geo.a = t.g AND geo.b = r.g JOIN eot ON eot.day = slot // 720 - {day0} GROUP BY ALL").fetchall()
        x = np.zeros((days, 24, 24, len(LABELS[band]), 4), "i8")
        for *k, n in got:
            x[tuple(k)] = n
        out.append(x)
        info[what] = int(x.sum())
    one = lambda s: db.execute(s).fetchone()[0]
    info.update(rows_used=one("SELECT count(*) FROM r"), slots_left_out_unknown=one("SELECT count(DISTINCT slot) FROM df WHERE unknown <> 0"),
                receivers=one("SELECT count(*) FROM chosen"), transmitters=one("SELECT count(DISTINCT tx) FROM p"), days=days,
                heard_pairs_left_out_sealed_path=one("SELECT count(*) FROM (SELECT DISTINCT slot, tx, rx FROM p)") - info["heard"])
    db.close()
    return out[0], out[1], info


# ---- judging ----

def trough(cand, heard, windows):
    """The depth of midday against the lower shoulder and its class, from [day, hour] counts; days are resampled."""
    c, h = (np.stack([x[:, list(w)].sum(1) for w in windows], 1).astype(float) for x in (cand, heard))
    if (c.sum(0) < MIN_CANDIDATES).any() or (h.sum(0) < MIN_HEARD).any():
        return {"class": "too few", "candidates": c.sum(0).astype(int).tolist(), "heard": h.sum(0).astype(int).tolist()}
    pick = np.random.default_rng(SEED).integers(0, len(c), (DRAWS, len(c)))
    return _classify(h.sum(0) / c.sum(0), h[pick].sum(1) / np.maximum(c[pick].sum(1), 1))


def _classify(rate, draws):
    depth = lambda r: r[..., 1] / np.maximum(np.minimum(r[..., 0], r[..., 2]), 1e-12)
    lo, hi = np.quantile(depth(draws), (0.025, 0.975))
    return {"class": "trough" if hi < LIMIT else "none" if lo > LIMIT else "unclear", "depth": round(float(depth(rate)), 4),
            "interval": [round(float(lo), 4), round(float(hi), 4)], "rates_pct": [round(100 * float(x), 3) for x in rate]}


def fixed_mix(cand, heard):
    """The UTC windows with every one given the month's average mix of bins and corridors, their class, and the same cells' class unmixed."""
    c, h = (x.sum(2).reshape(len(x), 24, -1).astype(float) for x in (cand, heard))      # day, hour, cell
    win = lambda x: np.stack([x[:, list(v)].sum(1) for v in BY_UTC], 1)                  # day, window, cell
    cw, hw = win(c), win(h)
    usable = (cw.sum(0) > 0).all(0)
    w = c.sum((0, 1)) * usable
    covered = float(w.sum() / c.sum()) if c.sum() else 0.0
    out = {"candidates_covered": round(covered, 4)}

    def curve(cc, hh):                       # a cell empty in one hour or draw gives its weight to the others there
        ww = w * (cc > 0)
        return (hh / np.maximum(cc, 1) * ww).sum(-1) / np.maximum(ww.sum(-1), 1e-12)

    out["by_hour_pct"] = [round(100 * float(x), 3) for x in curve(c.sum(0), h.sum(0))]
    out["same_cells_unmixed"] = trough(c[..., usable].sum(-1), h[..., usable].sum(-1), BY_UTC)
    if covered < COVERED or out["same_cells_unmixed"]["class"] == "too few":
        return {**out, "class": "too few"}
    pick = np.random.default_rng(SEED).integers(0, len(c), (DRAWS, len(c)))
    return {**out, **_classify(curve(cw.sum(0), hw.sum(0)), np.stack([curve(cw[p].sum(0), hw[p].sum(0)) for p in pick]))}


def judge(cand, heard, band):
    """Every curve and class, and the band's verdict by the rules at the top."""
    pct = lambda h, c: [round(100 * float(a / b), 3) if b else None for a, b in zip(h, c)]
    c, h = cand.sum((2, 3, 4)), heard.sum((2, 3, 4))
    out = {"by_utc": {**trough(c, h, BY_UTC), "by_hour_pct": pct(h.sum(0), c.sum(0)), "candidates": c.sum(0).tolist()},
           "fixed_mix": fixed_mix(cand, heard), "by_solar": {}, "candidate_share_by_utc_pct": {}}
    for i, label in enumerate(LABELS[band]):
        out["candidate_share_by_utc_pct"][label] = pct(cand[..., i, :].sum((0, 2, 3)), c.sum(0))
        for j, corridor in enumerate((*CORRIDORS, "all")):
            sel = slice(None) if corridor == "all" else slice(j, j + 1)
            x, y = (v[:, :, :, i, sel].sum((1, 3)) for v in (cand, heard))      # day, solar hour
            out["by_solar"][f"{label} km, {corridor}"] = {**trough(x, y, SOLAR), "by_hour_pct": pct(y.sum(0), x.sum(0)), "by_hour_candidates": x.sum(0).tolist()}
    cls = lambda k: out["by_solar"][f"{k} km, all"]["class"]
    if band == 10:
        start, same = out["by_utc"]["class"], out["fixed_mix"]["same_cells_unmixed"]["class"]
        rest = {out["fixed_mix"]["class"], cls("2,000-4,000"), cls("4,000-8,000")}
        out["verdict"] = ("no trough to begin with" if start == "none" else "not settled" if not start == same == "trough"
                          else "not removed by distance and corridor mix" if "trough" in rest else "removed by distance and corridor mix" if rest == {"none"} else "not settled")
    else:
        seen = {"0-100": cls("0-100"), "100-500": cls("100-500"), "500-1,500": cls("500-1,500")}
        out["verdict"] = "as the plan expects" if seen == {"0-100": "none", "100-500": "trough", "500-1,500": "trough"} else f"not as the plan expects: {seen}"
    return out


def analyse(out):
    """Counts and judgements for every read, band and variant, from the kept rows alone; the copy of the sealed blocks is deleted at the end."""
    out = Path(out)
    blocks = np.load(out / "sealed-blocks.npy")
    result = {"decided": re.sub(r"\s+", " ", __doc__.split("**Decided before any data was read:**")[1]).strip(), "intervals": "single days resampled; probably too narrow, because conditions last several days", "runs": {}}
    for name, (source, _, _, bands) in READS.items():
        for band in bands:
            rows = np.load(out / f"{name}-{band}m.npy")
            for variant in (("as the study", "WSPR-2 only") if source == "silver" else ("as the study",)):
                c, h, info = count(rows, band, blocks, variant == "WSPR-2 only")
                result["runs"][f"{name}, {band} m, {variant}"] = {"in": info, **judge(c, h, band)}
                print(name, band, variant, info, result["runs"][f"{name}, {band} m, {variant}"]["verdict"], flush=True)
    (out / "result.json").write_text(json.dumps(result, indent=1))
    (out / "sealed-blocks.npy").unlink()
    return result


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("step", choices=["read", "analyse"])
    p.add_argument("out")
    p.add_argument("--sealed", help="the sealed list's copy: deleted once read")
    p.add_argument("--host")
    p.add_argument("--end", help="hard end, ISO time with zone")
    a = p.parse_args(argv)
    if a.step == "analyse":
        return analyse(a.out)
    import clickhouse_connect
    try:
        c = guard.Guard(clickhouse_connect.get_client(host=a.host, port=8123, send_receive_timeout=660), "v28-step8",
                        dt.datetime.fromisoformat(a.end), LIMITS, Path(f"{a.out}.STOP"), local_disk_floor=100 * guard.GIB)
        read_all(c, a.sealed, a.out)
    finally:
        for f in Path(a.sealed).parent.glob(Path(a.sealed).name + "*"):
            f.unlink()


if __name__ == "__main__":
    main()
