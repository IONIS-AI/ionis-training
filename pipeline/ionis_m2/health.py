"""M2, receivers: which receiver-cycles of the extract pass DC4, up to 2025-11-15.

    python -m ionis_m2.health collect OUT --extract DIR --extract-sha256 HEX [--month YYYY-MM]
    python -m ionis_m2.health judge OUT --kept DIR

`collect` reduces the extract to one row for each receiver, band, segment and cycle, a file a month in OUT. `judge` reads those and the kept October files in DIR (which receivers are RX888s) and writes
OUT/health.json (counts) and OUT/passing.json (receivers by code, band and month). No server, no sealed list: the extract holds nothing sealed.
Limits: V28-M2-RECEIVERS-PLAN.md, "DC4 limits". A cycle in which no trial exists for a receiver isn't in the extract, so it isn't here.

Each check says 0 pass, 1 fail or 2 unknown. Unknown never counts as passed.

- An RX888 receiver is known by name only from October 2025's files. Any other receiver's `ov` of 0 while that fleet's count was stuck is unknown too, and counted apart.
- `decodes_24h` leaves a trial's own decode out, so it differs between trials of a cycle: the lowest is used here.
- A day's floor is judged from 360 readings or more. A day with fewer is unknown when its spread is under 3 dB, and never enters the baseline.
"""
import datetime as dt
import hashlib
import json
import os
from pathlib import Path

import duckdb
import numpy as np

from ionis_extract import manifest

from . import receivers as R

START, END = dt.date(2023, 1, 1), dt.date(2025, 11, 16)               # the training part: to 2025-11-15, both ends of a rule inside it
DAY, HOUR = 86400, 3600
RUN, SPREAD, DROP, BASE, NEED, READINGS = 30, 3.0, 6.0, 14, 7, 360
CLOCK, STEP = 1.0, 10.0
PASS, FAIL, UNKNOWN = 0, 1, 2
CHECKS = ("constant", "floor", "clock", "overload", "schedule")
epoch = lambda d: int(dt.datetime(d.year, d.month, d.day, tzinfo=dt.timezone.utc).timestamp())


# ---- the checks, each for one receiver ----
def constant(rms):
    out = np.where(np.isfinite(rms), PASS, UNKNOWN)
    out[R.repeated(rms, RUN)] = FAIL
    return out


def daily(time, rms):
    """(days since 1970, spread, median, readings) of one receiver, band and segment; a day without a reading has nan."""
    day, i = np.unique(time // DAY, return_inverse=True)
    spread, middle, n = np.full(len(day), np.nan), np.full(len(day), np.nan), np.zeros(len(day), "i8")
    for k, part in enumerate(np.split(rms, np.flatnonzero(np.diff(i)) + 1) if len(day) else []):
        v = part[np.isfinite(part)]
        n[k] = len(v)
        if len(v):
            spread[k], middle[k] = np.subtract(*np.quantile(v, (0.95, 0.05))), np.median(v)
    return day, spread, middle, n


def floor(day, spread, middle, n):
    """Each day's state. A failed day never enters the baseline, nor do the days either side of a failed spell, which are out too."""
    state, base = np.zeros(len(day), "i8"), []                          # base: (day, median) of days that count as normal
    failing = False
    for k in range(len(day)):
        if not n[k]:
            state[k] = UNKNOWN
            continue
        low = spread[k] < SPREAD
        if n[k] < READINGS:
            state[k] = UNKNOWN if low else PASS
            if failing and not low:
                state[k], failing = FAIL, False
            continue
        if low and len(base) >= NEED and middle[k] <= np.median([m for _, m in base[-BASE:]]) - DROP:
            state[k] = FAIL
            if not failing and k and day[k - 1] == day[k] - 1:
                state[k - 1] = FAIL
                if base and base[-1][0] == day[k - 1]:
                    base.pop()
            failing = True
            continue
        if low and len(base) < NEED:
            state[k] = UNKNOWN
        if failing:
            failing = False
            if day[k - 1] == day[k] - 1:
                state[k] = FAIL
                continue
        base.append((day[k], middle[k]))
    return state


def steps(day, spread, middle, n, state):
    """[(day, change)] where the median of up to 7 days before and after differ by 10 dB or more, 4 days or more on each side, none of them failed."""
    k = (state == PASS) & (n >= READINGS)
    d, m, out, last, sharp = day[k], middle[k], [], None, 0.0
    for i in range(1, len(d)):
        a, b = m[max(0, i - 7):i][d[max(0, i - 7):i] >= d[i] - 7], m[i:i + 7][d[i:i + 7] < d[i] + 7]
        if len(a) >= 4 and len(b) >= 4 and abs(c := np.median(b) - np.median(a)) >= STEP:
            jump = abs(m[i] - m[i - 1])                                 # several days in a row can qualify: the step is where the level itself jumps most
            if last is None or d[i] - last > 7:
                out.append((int(d[i]), float(c)))
                sharp = jump
            elif jump > sharp:
                out[-1], sharp = (int(d[i]), float(c)), jump
            last = d[i]
    return out


def clock(cycles, times, offsets):
    """(state, whether the 24-hour rule was needed) at `cycles`, from one receiver's `offsets` at `times` on any band, nan when nothing was decoded for an hour."""
    ok = np.isfinite(offsets)
    t, v = times[ok], np.abs(offsets[ok]) <= CLOCK + 1e-6
    b, a = np.searchsorted(t, cycles, side="right") - 1, np.searchsorted(t, cycles, side="left")
    has_b, has_a = b >= 0, a < len(t)
    has_b[has_b] = cycles[has_b] - t[b[has_b]] <= DAY
    has_a[has_a] = t[a[has_a]] - cycles[has_a] <= DAY
    good = lambda has, i: np.where(has, v[np.where(has, i, 0)] if len(t) else False, True)
    out = np.where(~good(has_b, b) | ~good(has_a, a), FAIL, np.where(has_b & has_a, PASS, UNKNOWN))
    exact = has_b & (t[np.where(has_b, b, 0)] == cycles) if len(t) else np.zeros(len(cycles), bool)
    return out, ~exact


def overload(ov, rx888, day, positive_days):
    return np.where(ov > 0, FAIL, np.where(R.ov_unknown(ov, np.full(len(ov), rx888), day, positive_days), UNKNOWN, PASS))


def schedule(cycles, decodes, decodes_24h):
    return np.where(R.scheduled(cycles, decodes, decodes_24h, (epoch(START), epoch(END))), PASS, UNKNOWN)


# ---- reading ----
def month_files(root, expected, first):
    """One month's files up to the end of the training part, each proved against the extract's own manifest."""
    m = json.loads((Path(root) / manifest.MANIFEST).read_bytes())
    if hashlib.sha256(manifest.canonical(m)).hexdigest() != expected:
        raise R.Refused("not the extract named")
    out = []
    for f in m["files"]:
        d = dt.date.fromisoformat(Path(f["path"]).stem)
        if (d.year, d.month) == (first.year, first.month) and START <= d < END:
            if manifest.sha256_file(Path(root) / f["path"]) != f["sha256"]:
                raise R.Refused(f"{d}: not the file the manifest records")
            out.append(str(Path(root) / f["path"]))
    return sorted(out)


def months():
    d = START
    while d < END:
        yield d
        d = (d + dt.timedelta(days=32)).replace(day=1)


def collect(out, root, expected, only=None):
    out = Path(out)
    out.mkdir(mode=0o700, exist_ok=True)
    for first in months():
        name = out / f"{first:%Y-%m}.parquet"
        if (only and f"{first:%Y-%m}" != only) or name.exists():
            continue
        files, began = month_files(root, expected, first), dt.datetime.now()
        if not files:
            continue
        db = duckdb.connect()
        db.execute("SET temp_directory = ''; SET memory_limit = '24GB'; SET threads = 12; SET TimeZone = 'UTC'; SET preserve_insertion_order = false")
        part = Path(f"{name}.part")
        # a day at a time: a cycle never spans two files
        db.execute("CREATE TABLE r (device UINTEGER, band SMALLINT, segment VARCHAR, time BIGINT, rms FLOAT, ov BIGINT, dt FLOAT, h24 BIGINT, heard BOOLEAN, square VARCHAR, differ BOOLEAN)")
        for f in files:
            db.execute("""INSERT INTO r SELECT rx_device, band, segment::VARCHAR, epoch(cycle)::BIGINT, min(rms_level), coalesce(max(ov)::BIGINT, -1), min(dt_recent_median), coalesce(min(decodes_24h)::BIGINT, -1),
                bool_or(state = 'decoded' AND mode = 'WSPR-2'), any_value(rx_grid)::VARCHAR, coalesce(min(rms_level) != max(rms_level) OR min(ov) != max(ov) OR min(dt_recent_median) != max(dt_recent_median), false)
                FROM read_parquet(?) WHERE rx_device IS NOT NULL GROUP BY rx_device, band, segment, cycle""", [f])
        n, differ = db.execute("SELECT count(*), count(*) FILTER (WHERE differ) FROM r").fetchone()
        db.execute(f"COPY (SELECT * EXCLUDE (differ) FROM r ORDER BY device, band, segment, time) TO '{part}' (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 200000)")
        db.close()
        if differ:
            raise R.Refused(f"{first:%Y-%m}: {differ} receiver-cycles hold more than one value of the same reading")
        os.replace(part, name)
        print(f"{first:%Y-%m}: {len(files)} days, {n:,} receiver-cycles, {(dt.datetime.now() - began).total_seconds():.0f} s", flush=True)


# ---- judging ----
def judge(out, kept):
    out, kept = Path(out), Path(kept)
    want = [f"{m:%Y-%m}" for m in months()]
    have = sorted(f.stem for f in out.glob("*.parquet"))
    gone = set(have) - set(want)
    if gone or not have:
        raise R.Refused("not the months of the training part")
    rx888, october = set(json.loads((kept / "places.json").read_text())["ka9q"]), set(np.unique(np.load(kept / "noise.npy", mmap_mode="r")["device"]).tolist())
    db = duckdb.connect()
    db.execute("SET temp_directory = ''; SET memory_limit = '24GB'")
    files = [str(out / f"{m}.parquet") for m in have]
    devices = [r[0] for r in db.execute("SELECT DISTINCT device FROM read_parquet(?) ORDER BY 1", [files]).fetchall()]
    count, passing, hours, by_receiver, jumps = {}, {}, {}, {}, []
    unknown = {k: {"receivers": 0, "every_cycle_unknown": 0, "some_unknown": 0, "none_unknown": 0} for k in ("rx888", "other", "not_known")}
    lo, hi = (((d - dt.date(1970, 1, 1)).days) for d in R.OV_LOST)
    for d in devices:
        r = {k: np.ma.filled(v, np.nan) if k in ("rms", "dt") else np.asarray(v) for k, v in db.execute(
            "SELECT band, segment, time, rms, ov, dt, h24, heard, square FROM read_parquet(?) WHERE device = ? ORDER BY band, segment, time", [files, d]).fetchnumpy().items()}
        kind = "rx888" if d in rx888 else "other" if d in october else "not_known"
        day = r["time"] // DAY
        positive = np.unique(day[r["ov"] > 0])
        at, first = np.unique(r["time"], return_index=True)
        offset = r["dt"].astype(float)[first]
        lon = R.locator_centre(str(r["square"][0]) + "mm")[1] if r["square"][0] else None
        date = r["time"].astype("datetime64[s]").astype("datetime64[M]").astype("i8")                   # months since 1970
        month = (1970 + date // 12) * 100 + date % 12 + 1
        state = np.zeros((len(day), len(CHECKS)), "i1")
        state[:, 3] = overload(r["ov"], kind != "other", day, positive)
        state[:, 2], far = clock(r["time"], at, offset)
        for b in np.unique(r["band"]):
            on = r["band"] == b
            heard = r["time"][on & r["heard"].astype(bool)]
            state[on, 4] = schedule(r["time"][on], heard, r["h24"][on])
            for s in np.unique(r["segment"][on]):
                k = np.flatnonzero(on & (r["segment"] == s))
                rms = r["rms"][k].astype(float)
                state[k, 0] = constant(rms)
                days = daily(r["time"][k], rms)
                f = floor(*days)
                state[k, 1] = f[np.searchsorted(days[0], day[k])]
                jumps += [{"device": int(d), "band": int(b), "segment": str(s), "day": str(dt.date(1970, 1, 1) + dt.timedelta(days=x)), "change_db": round(c, 1)} for x, c in steps(*days, f)]
                for m in np.unique(month[k]):
                    i = k[month[k] == m]
                    x, name = state[i], f"{b} {s} {m}"
                    c = count.setdefault(name, {"receivers": 0, "cycles": 0, "pass": 0, "receivers_passing": 0, "receivers_passing_without_overload_rule": 0, "receivers_passing_with_unknown_overload": 0,
                                                "pass_without_overload_rule": 0, "pass_with_unknown_overload": 0, "clock_by_24_hour_rule": 0, **{f"{q}_{w}": 0 for q in CHECKS for w in ("fail", "unknown", "alone")}})
                    ok = x == PASS
                    others = ok[:, [0, 1, 2, 4]].all(1)
                    full = ok.all(1)
                    c["receivers"] += 1
                    c["cycles"] += len(i)
                    c["clock_by_24_hour_rule"] += int(far[i].sum())
                    for key, v in (("", full), ("_without_overload_rule", others), ("_with_unknown_overload", others & (x[:, 3] != FAIL))):
                        c[f"pass{key}"] += int(v.sum())
                        c[f"receivers_passing{key}"] += bool(v.any())
                    for q, w in enumerate(CHECKS):
                        c[f"{w}_fail"] += int((x[:, q] == FAIL).sum())
                        c[f"{w}_unknown"] += int((x[:, q] == UNKNOWN).sum())
                        c[f"{w}_alone"] += int((~ok[:, q] & np.delete(ok, q, 1).all(1)).sum())     # lost to this check only
                    if full.any():
                        passing.setdefault(name, {})[int(d)] = [int(full.sum()), len(i)]
            if lon is not None:
                _, h = R.solar(r["time"][on], lon)
                q = hours.setdefault(f"{b} {kind}", np.zeros((24, 3), "i8"))
                for w in (PASS, FAIL, UNKNOWN):
                    q[:, w] += np.bincount(h[state[on, 3] == w], minlength=24)
        by_receiver[int(d)] = {"kind": kind, "cycles": len(day), "overload_share": round(float((r["ov"] > 0).mean()), 4)}
        lost = (day >= lo) & (day <= hi)
        if lost.any():
            u = state[lost, 3] == UNKNOWN
            unknown[kind]["receivers"] += 1
            unknown[kind]["every_cycle_unknown" if u.all() else "some_unknown" if u.any() else "none_unknown"] += 1
    result = {"limits": __doc__.split("Limits:")[1].strip(), "months": [have[0], have[-1], len(have)], "months_missing": sorted(set(want) - set(have)), "receivers": len(devices), "by_band_segment_month": count,
              "overload_by_solar_hour_pass_fail_unknown": {k: v.tolist() for k, v in sorted(hours.items())}, "overload_by_receiver": by_receiver,
              "overload_while_the_count_was_stuck": unknown, "steps_of_10_db": jumps}
    (out / "health.json").write_text(json.dumps(result))
    (out / "passing.json").write_text(json.dumps(passing))
    print("receivers", len(devices), "months", len(have), "overload while stuck", unknown, "steps", len(jumps), flush=True)
    return result


def main(argv=None):
    import argparse
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("step", choices=["collect", "judge"])
    a.add_argument("out", type=Path)
    for x in ("--extract", "--extract-sha256", "--month", "--kept"):
        a.add_argument(x)
    a = a.parse_args(argv)
    try:
        collect(a.out, a.extract, a.extract_sha256, a.month) if a.step == "collect" else judge(a.out, a.kept)
    except Exception as e:
        raise SystemExit(R.told(e)) from None


if __name__ == "__main__":
    main()
