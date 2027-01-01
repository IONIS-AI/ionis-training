"""M2, receivers: which receiver-cycles of the extract pass DC4, up to 2025-11-15.

    python -m ionis_m2.health collect OUT --extract DIR --extract-sha256 HEX [--month YYYY-MM]
    python -m ionis_m2.health judge OUT --kept DIR

`collect` reduces the extract to one row for each receiver, band, segment and cycle, a file a month in OUT. `judge` reads those and the kept October files in DIR (which receivers are RX888s) and writes
OUT/health.json (counts) and OUT/passing.json (receivers by code, band and month). No server, no sealed list: the extract holds nothing sealed.
Limits: V28-M2-RECEIVERS-PLAN.md, "DC4 limits". A cycle in which no trial exists for a receiver isn't in the extract, so it isn't here.

Each check says 0 pass, 1 fail or 2 unknown. Unknown never counts as passed.

- An RX888 receiver is known by name only from October 2025's files. Any other receiver's `ov` of 0 while that fleet's count was stuck is unknown too, and counted apart.
- `decodes_24h` leaves a trial's own decode out, so it differs between trials of a cycle: the lowest is used here.
- A day's floor is judged from 360 readings or more, by UTC day. With fewer it is unknown. A flag is a suspected fault, not a diagnosis.
- A day the extract has nothing for (all of October 2024 is one long loss) is named in the report, not counted as failed. The clock and the 14-day rules leave the cycles on either
  side of a long gap unknown.
- A clock value from before or after a silent hour is a stand-in, and counted apart.
"""
import datetime as dt
import hashlib
import json
import os
import resource
import sys
from pathlib import Path

import duckdb
import numpy as np

from ionis_extract import manifest

from . import bands
from . import receivers as R

START, END = dt.date(2023, 1, 16), dt.date(2025, 11, 16)              # the extract's training part, every day of it: both ends of a rule lie inside
PEAK_UNIT, MOST = 2**30 if sys.platform == "darwin" else 2**20, 48       # ru_maxrss is bytes on a Mac, KiB on Linux; the GiB at which `judge` stops
VERSION = 1                                                          # of what `collect` writes: a month written by another is refused
DAY, HOUR = 86400, 3600
RUN, SPREAD, DROP, BASE, NEED, OLD, READINGS = 30, 3.0, 6.0, 14, 7, 60, 360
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


def floor(day, spread, middle, n, limit=SPREAD):
    """Each day's state. A spell starts against the last 7 to 14 normal days, none over 60 days old, and keeps that baseline, however long it lasts, until a full day shows
    recovery: 3 dB of spread or more, or a level back within 6 dB. No day of it enters a baseline, nor do the days either side, which are out too. A short day is
    unknown and changes nothing. A full day unknown only for want of history does enter, or a site with steady local noise would never have one."""
    state, base = np.full(len(day), UNKNOWN), []                        # base: (day, median)
    held, last = None, None                                             # the spell's baseline; its last failed day
    for k in range(len(day)):
        if n[k] < READINGS:
            continue
        if held is None:
            use = [m for d, m in base[-BASE:] if d >= day[k] - OLD]
            ref = np.median(use) if len(use) >= NEED else None
        else:
            ref = held
        low = spread[k] < limit
        if low and ref is not None and middle[k] <= ref - DROP:
            state[k] = FAIL
            if held is None and k and day[k - 1] == day[k] - 1 and n[k - 1] >= READINGS:
                state[k - 1] = FAIL
                if base[-1][0] == day[k - 1]:                           # the day after another spell never went in
                    base.pop()
            held, last = ref, day[k]
            continue
        if held is not None:
            held = None
            if last == day[k] - 1:
                state[k] = FAIL
                continue
        state[k] = UNKNOWN if low and ref is None else PASS
        base.append((day[k], middle[k]))
    return state


def steps(day, spread, middle, n, state):
    """[(day, change)] where the median of up to 7 days before and after differ by 10 dB or more, 4 days or more on each side, all of them passed with 3 dB of spread or more."""
    k = (state == PASS) & (n >= READINGS) & (spread >= SPREAD)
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


def clock(cycles, times, offsets, near=DAY):
    """(state, whether a stand-in was needed) at `cycles`, from one receiver's `offsets` at `times` on any band, nan when nothing was decoded for an hour. A value covers the hour
    before it, so the later stand-in is over an hour after the cycle: any sooner and it could hold the cycle's own decodes."""
    ok = np.isfinite(offsets) & (times < epoch(END))
    t, v = times[ok], np.abs(offsets[ok]) <= CLOCK + 1e-6
    if not len(t):
        return np.full(len(cycles), UNKNOWN), np.ones(len(cycles), bool)
    b, a = np.searchsorted(t, cycles, side="right") - 1, np.searchsorted(t, cycles + HOUR, side="right")
    tb, ta = t[np.maximum(b, 0)], t[np.minimum(a, len(t) - 1)]
    has_b, has_a = (b >= 0) & (cycles - tb <= near), (a < len(t)) & (ta - cycles <= near)
    own = (b >= 0) & (tb == cycles)
    vb, va = v[np.maximum(b, 0)], v[np.minimum(a, len(t) - 1)]
    stand_in = np.where((has_b & ~vb) | (has_a & ~va), FAIL, np.where(has_b & has_a, PASS, UNKNOWN))
    return np.where(own, np.where(vb, PASS, FAIL), stand_in), ~own


def overload(ov, rx888, day, positive_days):
    return np.where(ov > 0, FAIL, np.where(R.ov_unknown(ov, np.full(len(ov), rx888), day, positive_days), UNKNOWN, PASS))


def schedule(cycles, decodes, decodes_24h):
    return np.where(R.scheduled(cycles, decodes, decodes_24h, (epoch(START), epoch(END))), PASS, UNKNOWN)


# ---- reading ----
def month_files(root, expected, first):
    """[(file, rows)] of one month up to the end of the training part, each proved against the extract's own manifest, which gives the rows."""
    m = json.loads((Path(root) / manifest.MANIFEST).read_bytes())
    if hashlib.sha256(manifest.canonical(m)).hexdigest() != expected:
        raise R.Refused("not the extract named")
    out = []
    for f in m["files"]:
        d = dt.date.fromisoformat(Path(f["path"]).stem)
        if (d.year, d.month) == (first.year, first.month) and START <= d < END:
            if manifest.sha256_file(Path(root) / f["path"]) != f["sha256"]:
                raise R.Refused(f"{d}: not the file the manifest records")
            out.append((str(Path(root) / f["path"]), f["rows"]))
    return sorted(out)


def months():
    d = START
    while d < END:
        yield d
        d = (d.replace(day=1) + dt.timedelta(days=32)).replace(day=1)


def days_of(first):
    """The days of the training part in `first`'s month."""
    return [str(d) for i in range((END - START).days) if ((d := START + dt.timedelta(days=i)).year, d.month) == (first.year, first.month)]


def kept_month(name, expected=None):
    """The note beside a month's file, if it is whole and the file is the one it was written with."""
    note = json.loads(Path(f"{name}.json").read_text())
    if note["version"] != VERSION or (expected and note["extract"] != expected) or note["sha256"] != manifest.sha256_file(name):
        raise R.Refused(f"{name.stem}: written from another extract, by other code, or changed since")
    return note


def collect(out, root, expected, only=None):
    out = Path(out)
    out.mkdir(mode=0o700, exist_ok=True)
    for first in months():
        name = out / f"{first:%Y-%m}.parquet"
        if only and f"{first:%Y-%m}" != only:
            continue
        if Path(f"{name}.json").exists():
            kept_month(name, expected)
            continue
        files, began = month_files(root, expected, first), dt.datetime.now()
        if [Path(f).stem for f, _ in files] != days_of(first):
            raise R.Refused(f"{first:%Y-%m}: the extract doesn't have every day of it")
        db = duckdb.connect()
        db.execute("SET temp_directory = ''; SET memory_limit = '24GB'; SET threads = 12; SET TimeZone = 'UTC'; SET preserve_insertion_order = false")
        part = Path(f"{name}.part")
        db.execute("CREATE TABLE r (device UINTEGER, band SMALLINT, segment VARCHAR, time BIGINT, rms FLOAT, ov BIGINT, dt FLOAT, h24 BIGINT, heard BOOLEAN, square VARCHAR, differ BOOLEAN)")
        had = 0
        for f, rows in files:                                           # a day at a time: a cycle never spans two files
            db.execute("""INSERT INTO r SELECT rx_device, band, segment::VARCHAR, epoch(cycle)::BIGINT, min(rms_level), coalesce(max(ov)::BIGINT, -1), min(dt_recent_median), coalesce(min(decodes_24h)::BIGINT, -1),
                bool_or(state = 'decoded' AND mode = 'WSPR-2'), any_value(rx_grid)::VARCHAR, coalesce(min(rms_level) != max(rms_level) OR min(ov) != max(ov) OR min(dt_recent_median) != max(dt_recent_median), false)
                FROM read_parquet(?) WHERE rx_device IS NOT NULL GROUP BY rx_device, band, segment, cycle""", [f])
            now = db.execute("SELECT count(*) FROM r").fetchone()[0]
            if (now > had) != (rows > 0):
                raise R.Refused(f"{Path(f).stem}: {rows:,} trials by the manifest, {now - had:,} receiver-cycles read")
            had = now
        n, differ, lo, hi = db.execute("SELECT count(*), count(*) FILTER (WHERE differ), min(time), max(time) FROM r").fetchone()
        if differ:
            raise R.Refused(f"{first:%Y-%m}: {differ} receiver-cycles hold more than one value of the same reading")
        if n and not epoch(first) <= lo <= hi < epoch(dt.date.fromisoformat(Path(files[-1][0]).stem)) + DAY:
            raise R.Refused(f"{first:%Y-%m}: a cycle outside the month's days")
        db.execute(f"COPY (SELECT * EXCLUDE (differ) FROM r ORDER BY device, band, segment, time) TO '{part}' (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 200000)")
        db.close()
        os.replace(part, name)
        note = {"version": VERSION, "extract": expected, "days": days_of(first), "receiver_cycles": n, "sha256": manifest.sha256_file(name)}
        Path(f"{name}.json.part").write_text(json.dumps(note))
        os.replace(f"{name}.json.part", f"{name}.json")                  # last: a month without its note is made again
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / PEAK_UNIT
        print(f"{first:%Y-%m}: {len(files)} days, {n:,} receiver-cycles, {(dt.datetime.now() - began).total_seconds():.0f} s, peak {peak:.1f} GiB", flush=True)


# ---- judging ----
def memory(done):
    """The process's peak so far in GiB; stops above the limit."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / PEAK_UNIT
    if peak > MOST:
        raise R.Refused(f"memory passed {MOST} GiB after {done} receivers")
    return peak


def judge(out, kept):
    out, kept = Path(out), Path(kept)
    names = [out / f"{m:%Y-%m}.parquet" for m in months()]
    if [n for n in names if not Path(f"{n}.json").exists()] or {f.name for f in out.glob("*.parquet")} != {n.name for n in names}:
        raise R.Refused("not exactly the months of the training part: every rule here looks into the months either side")
    notes = [kept_month(n) for n in names]
    if len({n["extract"] for n in notes}) != 1 or sum((n["days"] for n in notes), []) != [str(START + dt.timedelta(days=i)) for i in range((END - START).days)]:
        raise R.Refused("the months are from two extracts, or lack a day")
    p = json.loads((kept / "places.json").read_text())
    longitude, rough = {int(d): v for d, v in p["longitude"].items()}, 0
    rx888, october = set(p["ka9q"]), set(np.unique(np.load(kept / "noise.npy", mmap_mode="r")["device"]).tolist())
    db = duckdb.connect()
    db.execute("SET temp_directory = ''; SET memory_limit = '24GB'")
    files = [str(n) for n in names]
    if not epoch(START) <= (t := db.execute("SELECT min(time), max(time) FROM read_parquet(?)", [files]).fetchone())[0] <= t[1] < epoch(END):
        raise R.Refused("a cycle outside the training part")
    for m, n, note in zip(months(), files, notes):
        rows, lo, hi = db.execute("SELECT count(*), min(time), max(time) FROM read_parquet(?)", [n]).fetchone()
        if rows != note["receiver_cycles"]:
            raise R.Refused(f"{m:%Y-%m}: not the rows its note gives")
        if not rows:
            continue
        if not epoch(m) <= lo <= hi < epoch(dt.date.fromisoformat(note["days"][-1])) + DAY:
            raise R.Refused(f"{m:%Y-%m}: a cycle outside the month")
    devices = [r[0] for r in db.execute("SELECT DISTINCT device FROM read_parquet(?) ORDER BY 1", [files]).fetchall()]
    count, passing, hours, by_receiver, jumps, floors, lost_at = {}, {}, {}, {}, [], {}, {}
    unknown = {k: {"receivers": 0, "every_cycle_unknown": 0, "some_unknown": 0, "none_unknown": 0} for k in ("rx888", "other", "not_known")}
    lo, hi = (((d - dt.date(1970, 1, 1)).days) for d in R.OV_LOST)
    seen = {r[0] for r in db.execute(f"SELECT DISTINCT time // {DAY} FROM read_parquet(?)", [files]).fetchall()}
    silent = [d for d in sum((n["days"] for n in notes), []) if epoch(dt.date.fromisoformat(d)) // DAY not in seen]
    began = dt.datetime.now()
    for done, d in enumerate(devices):
        peak = memory(done)
        if done % 50 == 0:
            print(f"{done} of {len(devices)} receivers, {(dt.datetime.now() - began).total_seconds():.0f} s, peak {peak:.1f} GiB", flush=True)
        r = {k: np.ma.filled(v, np.nan) if k in ("rms", "dt") else np.asarray(v) for k, v in db.execute(
            "SELECT band, segment, time, rms, ov, dt, h24, heard, square FROM read_parquet(?) WHERE device = ? ORDER BY band, segment, time", [files, d]).fetchnumpy().items()}
        memory(done)
        kind = "rx888" if d in rx888 else "other" if d in october else "not_known"
        day = r["time"] // DAY
        positive = np.unique(day[r["ov"] > 0])
        known = np.isfinite(r["dt"])                                      # one band's row can lack what another's has: a value anywhere counts
        at, first = np.unique(r["time"][known], return_index=True)
        offset = r["dt"][known].astype(float)[first]
        if (r["dt"][known].astype(float) != offset[np.searchsorted(at, r["time"][known])]).any():
            raise R.Refused("a receiver has two clock readings in one cycle")
        lon = longitude.get(d)
        if lon is None and r["square"][0]:                                # only its 4-character square is known: its middle, up to 1 degree or 4 minutes out
            lon, rough = R.locator_centre(str(r["square"][0]) + "mm")[1], rough + 1
        date = r["time"].astype("datetime64[s]").astype("datetime64[M]").astype("i8")                   # months since 1970
        month = (1970 + date // 12) * 100 + date % 12 + 1
        state = np.zeros((len(day), len(CHECKS)), "i1")
        state[:, 3] = overload(r["ov"], kind != "other", day, positive)
        state[:, 2], far = clock(r["time"], at, offset)
        six = clock(r["time"], at, offset, 6 * HOUR)[0]
        hour = R.solar(r["time"], lon)[1] if lon is not None else None
        for b in np.unique(r["band"]):
            on = r["band"] == b
            heard = r["time"][on & r["heard"].astype(bool)]
            state[on, 4] = schedule(r["time"][on], heard, r["h24"][on])
            for s in np.unique(r["segment"][on]):
                k = np.flatnonzero(on & (r["segment"] == s))
                rms = r["rms"][k].astype(float)
                floors.setdefault(f"{b} {s}", {"2 dB": 0, "3 dB": 0, "4 dB": 0, "days": 0})
                state[k, 0] = constant(rms)
                days = daily(r["time"][k], rms)
                f = floor(*days)
                state[k, 1] = f[np.searchsorted(days[0], day[k])]
                for limit in (2.0, SPREAD, 4.0):
                    floors[f"{b} {s}"][f"{limit:g} dB"] += int((floor(*days, limit) == FAIL).sum())
                floors[f"{b} {s}"]["days"] += len(days[0])
                jumps += [{"device": int(d), "band": int(b), "segment": str(s), "day": str(dt.date(1970, 1, 1) + dt.timedelta(days=x)), "change_db": round(c, 1)} for x, c in steps(*days, f)]
                for m in np.unique(month[k]):
                    i = k[month[k] == m]
                    x, name = state[i], f"{b} {s} {m}"
                    c = count.setdefault(name, {"receivers": 0, "cycles": 0, "pass": 0, "receivers_passing": 0, "receivers_passing_without_overload_rule": 0, "receivers_passing_with_unknown_overload": 0,
                                                "pass_without_overload_rule": 0, "pass_with_unknown_overload": 0, "clock_stand_in": 0, "clock_stand_in_passed": 0, "clock_stand_in_passed_with_6_hours": 0, "lost_by_combination": {}, **{f"{q}_{w}": 0 for q in CHECKS for w in ("fail", "unknown", "alone")}})
                    ok = x == PASS
                    others = ok[:, [0, 1, 2, 4]].all(1)
                    full = ok.all(1)
                    c["receivers"] += 1
                    c["cycles"] += len(i)
                    c["clock_stand_in"] += int(far[i].sum())
                    c["clock_stand_in_passed"] += int((far[i] & ok[:, 2]).sum())
                    c["clock_stand_in_passed_with_6_hours"] += int((far[i] & (six[i] == PASS)).sum())
                    for mask, many in zip(*np.unique((~ok) @ (1 << np.arange(len(CHECKS))), return_counts=True)):
                        if mask:
                            w = "+".join(q for e, q in enumerate(CHECKS) if mask >> e & 1)
                            c["lost_by_combination"][w] = c["lost_by_combination"].get(w, 0) + int(many)
                    if hour is not None:                                   # by solar hour: all cycles, those that pass, then each check's fails and unknowns
                        g = lost_at.setdefault(name, np.zeros((2 + 2 * len(CHECKS), 24), "i8"))
                        for e, w in enumerate([np.ones(len(i), bool), full] + [x[:, q] == v for q in range(len(CHECKS)) for v in (FAIL, UNKNOWN)]):
                            g[e] += np.bincount(hour[i][w], minlength=24)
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
                h = hour[on]
                q = hours.setdefault(f"{b} {kind}", np.zeros((24, 3), "i8"))
                for w in (PASS, FAIL, UNKNOWN):
                    q[:, w] += np.bincount(h[state[on, 3] == w], minlength=24)
        c = np.bincount(state[:, 3], minlength=3).tolist()
        by_receiver[int(d)] = {"kind": kind, "pass_fail_unknown": c, "share_of_the_known": round(c[FAIL] / (c[PASS] + c[FAIL]), 4) if c[PASS] + c[FAIL] else None}
        lost = (day >= lo) & (day <= hi)
        if lost.any():
            u = state[lost, 3] == UNKNOWN
            unknown[kind]["receivers"] += 1
            unknown[kind]["every_cycle_unknown" if u.all() else "some_unknown" if u.any() else "none_unknown"] += 1
    memory(len(devices))                                                # the last one's work too, before anything is written
    result = {"limits": __doc__.split("Limits:")[1].strip(), "extract": notes[0]["extract"], "days": [str(START), str(END - dt.timedelta(days=1))], "months_without_data": [n.stem for n, x in zip(names, notes) if not x["receiver_cycles"]], "days_without_data": silent, "part_months": {n.stem: f"{x['days'][0]} to {x['days'][-1]}" for n, x in zip(names, notes) if len(x["days"]) < 28}, "receivers": len(devices), "receivers_with_longitude_from_the_square": rough, "by_band_segment_month": count,
              "overload_by_solar_hour_pass_fail_unknown": {k: v.tolist() for k, v in sorted(hours.items())}, "overload_by_receiver": by_receiver,
              "overload_while_the_count_was_stuck": unknown, "steps_of_10_db": jumps, "floor_days_failed_by_spread_limit": floors,
              "by_solar_hour_rows": ["cycles", "pass"] + [f"{q}_{w}" for q in CHECKS for w in ("fail", "unknown")], "by_solar_hour": {k: v.tolist() for k, v in lost_at.items()}}
    (out / "health.json").write_text(json.dumps(result))
    (out / "passing.json").write_text(json.dumps(passing))
    print("receivers", len(devices), "months", len(names), "overload while stuck", unknown, "steps", len(jumps), flush=True)
    return result


def table(count, codes=(103, 105, 107, 109, 111)):
    """The record's text by month, from the counts in health.json. Every band's name comes from `bands`."""
    got = lambda b, m: count.get(f"{b} main {m}")
    when = sorted({k.split()[2] for k in count if k.split()[1] == "main" and int(k.split()[0]) in codes})
    out = ["Receivers by month, main segment: all / rule as it is / unknown overload let in / no overload rule. A receiver counts with one passing cycle or more."]
    for m in when:
        out.append(m + "".join(f"  {bands.name(b)} " + "/".join(str(c[f"receivers{k}"]) for k in ("", "_passing", "_passing_with_unknown_overload", "_passing_without_overload_rule")) for b in codes if (c := got(b, m))))
    out += ["", "% of cycles by month, main segment: pass; each check failed/unknown"]
    for b in codes:
        for m in when:
            if c := got(b, m):
                p = lambda k: f"{100 * c[k] / c['cycles']:.1f}"
                out.append(f"{bands.name(b)} {m} {c['cycles']} pass {p('pass')} " + " ".join(f"{q} {p(q + '_fail')}/{p(q + '_unknown')}" for q in CHECKS) + f" stand-in {p('clock_stand_in')}")
    return "\n".join(out) + "\n"


def main(argv=None):
    import argparse
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("step", choices=["collect", "judge", "table"])
    a.add_argument("out", type=Path)
    for x in ("--extract", "--extract-sha256", "--month", "--kept"):
        a.add_argument(x)
    a = a.parse_args(argv)
    if a.step == "table":                                                # out is health.json
        print(table(json.loads(a.out.read_text())["by_band_segment_month"]), end="")
        return
    try:
        collect(a.out, a.extract, a.extract_sha256, a.month) if a.step == "collect" else judge(a.out, a.kept)
    except Exception as e:
        raise SystemExit(R.told(e)) from None


if __name__ == "__main__":
    main()
