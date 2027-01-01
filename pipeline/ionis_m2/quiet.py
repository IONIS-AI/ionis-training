"""Does the 14-day limit throw away days when nobody near was hearing 10 m? The check that step 9's plan asks for (its section 6), on files already on this machine.

The schedule rule (DC4) needs a decode on the band before and after a cycle, at most 14 days apart. If a shut band is what makes a receiver silent for longer, those days are lost and what is left leans towards "open".
Looked at here: every 10 m cycle that fails the schedule rule and passes the other four checks, by receiver, day and cause. **Only the cause "gap over 14 days" decides:** another limit could save no other.
The witnesses are other receivers within 500 km, over the hours of that day in which the receiver lost cycles.

- **Rule 1.** A witness has 360 or more cycles that day that pass all five checks. One of them decoded WSPR-2 on 10 m in those hours: "a neighbour heard". Two or more, and none did: "neighbours silent". Else "can't tell".
- **Rule 2** closes three gaps in rule 1. In a long closure every witness fails the schedule rule too, so here it needs only the other four checks, and a decode on 10 m in the 60 days before and the 60 after.
  A local station can be heard while the band is shut, so only a decode from over 200 km counts. Receivers on one antenna aren't two witnesses, so the silent ones must be in two squares or more.

These say what neighbours heard, not why: silence can also mean that nobody transmitted. Fixed before the data was looked at, for the whole period and for May to August and the other months apart: the limit goes back to
KI7MT if "neighbours silent" is over a tenth of the cycles that could be told, under either rule, or if rule 2 can't tell for over half. Otherwise it stays. All counts must equal step 9's in every month, or nothing is reported.

    python -m ionis_m2.quiet HEALTH_DIR OUT.json --extract DIR
"""

import datetime as dt
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import duckdb
import numpy as np

from ionis_eval.grouping import distance_km, locator_centre
from ionis_extract import manifest

from . import bands
from . import health as H
from . import receivers as R

BAND = bands.code("10 m")
NEAR_KM, FAR_KM, ENOUGH, AROUND = 500, 200, 360, 60
QUIET, THIS, UNSURE = "neighbours_silent", "a_neighbour_heard", "cannot_tell"
GAP = "gap over 14 days"
SUMMER = ("05", "06", "07", "08")


def states(r, settled):
    """(cycles on the band, their state under each check, whether WSPR-2 was decoded) of one receiver, as `health.judge` works them out. `settled`: known not to be an RX888."""
    day = r["time"] // H.DAY
    known = np.isfinite(r["dt"])
    at, first = np.unique(r["time"][known], return_index=True)
    if (r["dt"][known] != r["dt"][known][first][np.searchsorted(at, r["time"][known])]).any():
        raise R.Refused("a receiver has two clock readings in one cycle")
    on = np.flatnonzero((r["band"] == BAND) & (r["segment"] == "main"))
    t, rms, heard = r["time"][on], r["rms"][on].astype(float), r["heard"][on].astype(bool)
    days = H.daily(t, rms)
    state = np.stack([H.constant(rms), H.floor(*days)[np.searchsorted(days[0], day[on])], H.clock(t, at, r["dt"][known].astype(float)[first])[0],
                      H.overload(r["ov"], not settled, day, np.unique(day[r["ov"] > 0]))[on],
                      H.schedule(t, r["time"][(r["band"] == BAND) & r["heard"].astype(bool)], r["h24"][on])], 1)
    return on, t, state, heard


def causes(t, decodes, h24):
    """Why the schedule rule fails at each of `t`, if it does: the same decodes and the same limit as `receivers.scheduled`."""
    d = np.unique(decodes)
    d = d[(d >= H.epoch(H.START)) & (d < H.epoch(H.END))]
    b, a = np.searchsorted(d, t, side="left") - 1, np.searchsorted(d, t, side="right")
    both = (b >= 0) & (a < len(d))
    return np.where(h24 <= 0, "no decode on any band that day", np.where(both, GAP, "a decode on one side only, or none"))


def verdict(witnesses, squares=1):
    """`witnesses`: [(square, whether it decoded)]."""
    if any(h for _, h in witnesses):
        return THIS
    return QUIET if len(witnesses) >= 2 and len({s for s, _ in witnesses}) >= squares else UNSURE


def judge(lost, whole, other, heard, far, square):
    """{(receiver, day, cause): (rule 1, rule 2)} for `lost`: {(receiver, day, cause): hours}. `whole`, `other`: cycles that pass all five checks, or the four without the schedule, by receiver and day;
    `heard`, `far`: {receiver: hours with a decode, and with one from over 200 km}; `square`: by receiver and day. Hours and days are counted from 1970."""
    by_day, km = defaultdict(list), {}
    for (d, x), n in other.items():
        if n >= ENOUGH:
            by_day[x].append(d)
    days = {d: np.unique(np.array(sorted(v), "i8") // 24) for d, v in heard.items()}

    def near(a, b):
        k = (a, b) if a < b else (b, a)
        if k not in km:
            km[k] = distance_km(locator_centre(a + "mm"), locator_centre(b + "mm"))
        return km[k] <= NEAR_KM

    def active(d, x):
        v = days.get(d, np.array([], "i8"))
        return bool(((v >= x - AROUND) & (v < x)).any() and ((v > x) & (v <= x + AROUND)).any())
    out = {}
    for (d, x, why), hours in lost.items():
        by = [w for w in by_day[x] if w != d and near(square[d, x], square[w, x])]
        one = [(square[w, x], bool(hours & heard.get(w, set()))) for w in by if whole.get((w, x), 0) >= ENOUGH]
        two = [(square[w, x], bool(hours & far.get(w, set()))) for w in by if active(w, x)]
        out[d, x, why] = verdict(one), verdict(two, 2)
    return out


def decision(parts):
    """`parts`: {part of the year: {rule: {verdict: cycles}}}, of the losses another limit could save. A part without any says nothing."""
    why = []
    for part, total in parts.items():
        if not sum(total["rule_1"].values()):
            continue
        for rule, v in total.items():
            if v.get(QUIET, 0) > 0.1 * (v.get(QUIET, 0) + v.get(THIS, 0)):
                why.append(f"{part}, {rule}: neighbours silent for over a tenth")
        if total["rule_2"].get(UNSURE, 0) > 0.5 * sum(total["rule_2"].values()):
            why.append(f"{part}: rule 2 can't tell for over half")
    return "the limit goes back: " + "; ".join(why) if why else "the limit stays"


def month(x):
    return f"{dt.date(1970, 1, 1) + dt.timedelta(days=int(x)):%Y%m}"


def far_hours(root, expected):
    """{receiver: hours with a WSPR-2 decode on the band from over 200 km}, from the extract's days inside the training part."""
    m, out = json.loads((Path(root) / manifest.MANIFEST).read_bytes()), defaultdict(set)
    if hashlib.sha256(manifest.canonical(m)).hexdigest() != expected:
        raise R.Refused("not the extract that step 9 read")
    files = [str(Path(root) / f["path"]) for f in m["files"] if H.START <= dt.date.fromisoformat(Path(f["path"]).stem) < H.END]
    if not files:
        raise R.Refused("no day of the training part")
    db = duckdb.connect()
    db.execute("SET temp_directory = ''; SET memory_limit = '16GB'; SET threads = 12; SET TimeZone = 'UTC'")
    for d, x in db.execute(f"SELECT DISTINCT rx_device, epoch(cycle)::BIGINT // {H.HOUR} FROM read_parquet(?) WHERE band = {BAND} AND segment = 'main' AND state = 'decoded' AND mode = 'WSPR-2' AND rx_device IS NOT NULL"
                           f" AND distance_km > {FAR_KM}", [files]).fetchall():
        out[d].add(x)
    return out


def run(folder, out, root):
    folder = Path(folder)
    was = json.loads((folder / "health.json").read_text())
    names = [folder / f"{m:%Y-%m}.parquet" for m in H.months()]
    for n in names:
        H.kept_month(n, was["extract"])
    db = duckdb.connect()
    db.execute("SET temp_directory = ''; SET memory_limit = '24GB'")
    lost, whole, other, heard, square, cycles, alone, hours = Counter(), {}, {}, {}, {}, Counter(), Counter(), {}
    for done, d in enumerate(sorted(int(k) for k in was["overload_by_receiver"])):
        H.memory(done)
        r = {k: np.ma.filled(v, np.nan) if k in ("rms", "dt") else np.asarray(v) for k, v in db.execute(
            "SELECT band, segment, time, rms, ov, dt, h24, heard, square FROM read_parquet(?) WHERE device = ? ORDER BY band, segment, time", [[str(n) for n in names], d]).fetchnumpy().items()}
        on, t, state, h = states(r, was["overload_by_receiver"][str(d)]["kind"] == "other")
        ok, day = state == H.PASS, t // H.DAY
        four = ok[:, :4].all(1)
        heard[d] = set(np.unique(t[h] // H.HOUR).tolist())
        gone = four & ~ok[:, 4]
        why = causes(t, r["time"][(r["band"] == BAND) & r["heard"].astype(bool)], r["h24"][on])
        for x, i, n in zip(*np.unique(day, return_index=True, return_counts=True)):
            x, k = int(x), slice(i, i + n)
            square[d, x] = str(r["square"][on[i]])
            other[d, x], whole[d, x] = int(four[k].sum()), int((four[k] & ok[k, 4]).sum())
            cycles[month(x)] += int(n)
            for w in np.unique(why[k][gone[k]]):
                q = gone[k] & (why[k] == w)
                lost[d, x, str(w)], hours[d, x, str(w)] = int(q.sum()), set((t[k][q] // H.HOUR).tolist())
                alone[month(x)] += int(q.sum())
    for m in {k.split()[2] for k in was["by_band_segment_month"] if k.startswith(f"{BAND} main ")} | set(cycles):
        c = was["by_band_segment_month"].get(f"{BAND} main {m}", {"cycles": 0, "schedule_alone": 0})
        if (c["cycles"], c["schedule_alone"]) != (cycles[m], alone[m]):
            raise R.Refused(f"{m}: not step 9's counts")
    got = judge(hours, whole, other, heard, far_hours(root, was["extract"]), square)
    new = lambda: {"rule_1": Counter(), "rule_2": Counter()}
    by_cause, parts, by_month = defaultdict(new), {k: new() for k in ("whole period", "May to August", "the other months")}, defaultdict(new)
    for key, v in got.items():
        for rule, w in zip(("rule_1", "rule_2"), v):
            by_cause[key[2]][rule][w] += lost[key]
            if key[2] == GAP:
                m = month(key[1])
                for c in (parts["whole period"], parts["May to August" if m[4:] in SUMMER else "the other months"], by_month[m]):
                    c[rule][w] += lost[key]
    report = {"band": bands.name(BAND), "cycles": sum(cycles.values()), "lost_to_the_schedule_rule_alone": sum(lost.values()), "receivers": len({k[0] for k in lost}), "receiver_days": len({k[:2] for k in lost}),
              "by_cause": by_cause, "gap_over_14_days": parts, "decision": decision(parts),
              "by_month": {m: {"cycles": cycles[m], "lost": alone[m], **by_month[m]} for m in sorted(cycles)}}
    Path(out).write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "by_month"}, indent=1))
    return report


def main(argv=None):
    import argparse
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("folder", type=Path)
    a.add_argument("out", type=Path)
    a.add_argument("--extract", required=True)
    a = a.parse_args(argv)
    try:
        run(a.folder, a.out, a.extract)
    except Exception as e:
        raise SystemExit(R.told(e)) from None


if __name__ == "__main__":
    main()
