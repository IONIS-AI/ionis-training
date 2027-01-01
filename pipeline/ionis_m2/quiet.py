"""Does the schedule rule throw away days when 10 m was shut? The check that step 9's plan asks for, on files already on this machine.

The rule (DC4) needs a decode on the band before and after a cycle, at most 14 days apart. A band shut for longer loses those days, and what is left leans towards "open".
Looked at here: every 10 m cycle that fails the schedule rule and passes the other four checks. For its receiver and day, other receivers within 500 km are the witnesses.

- **Rule 1.** A witness has 360 or more cycles that day that pass all five checks. Any witness decoded WSPR-2 on 10 m that day: "this receiver". Two or more, and none decoded: "band quiet". Else "can't tell".
- **Rule 2** closes three gaps in rule 1. In a long closure every witness fails the schedule rule too, so here it needs only the other four checks, and a decode on 10 m in the 60 days before and the 60 after.
  A local station can be heard while the band is shut, so only a decode from over 200 km counts. Receivers on one antenna aren't two witnesses, so the silent ones must be in two squares or more.

Fixed before the data was looked at: if "band quiet" is more than a tenth of the lost cycles under **either** rule, or "can't tell" is more than half under **both**, the 14-day limit on 10 m goes back to
KI7MT with one recommendation. Otherwise it stays. The counts of cycles and of this loss must equal step 9's in every month, or nothing is reported.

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
QUIET, THIS, UNSURE = "band_quiet", "this_receiver", "cannot_tell"


def states(r, settled):
    """(cycles on the band, their state under each check, whether WSPR-2 was decoded) of one receiver, as `health.judge` works them out. `settled`: known not to be an RX888."""
    day = r["time"] // H.DAY
    known = np.isfinite(r["dt"])
    at, first = np.unique(r["time"][known], return_index=True)
    on = np.flatnonzero((r["band"] == BAND) & (r["segment"] == "main"))
    t, rms, heard = r["time"][on], r["rms"][on].astype(float), r["heard"][on].astype(bool)
    days = H.daily(t, rms)
    state = np.stack([H.constant(rms), H.floor(*days)[np.searchsorted(days[0], day[on])], H.clock(t, at, r["dt"][known].astype(float)[first])[0],
                      H.overload(r["ov"], not settled, day, np.unique(day[r["ov"] > 0]))[on],
                      H.schedule(t, r["time"][(r["band"] == BAND) & r["heard"].astype(bool)], r["h24"][on])], 1)
    return on, t, state, heard


def verdict(witnesses, squares=1):
    """`witnesses`: [(square, whether it decoded)]."""
    if any(h for _, h in witnesses):
        return THIS
    return QUIET if len(witnesses) >= 2 and len({s for s, _ in witnesses}) >= squares else UNSURE


def judge(lost, whole, other, heard, far, square):
    """{(receiver, day): (rule 1, rule 2)} for the days in `lost`. `whole`, `other`: cycles that pass all five checks, or the four without the schedule, by receiver and day;
    `heard`, `far`: {receiver: days with a decode, and with one from over 200 km}; `square`: by receiver and day."""
    by_day, km = defaultdict(list), {}
    for (d, x), n in other.items():
        if n >= ENOUGH:
            by_day[x].append(d)
    days = {d: np.array(sorted(v)) for d, v in heard.items()}

    def near(a, b):
        k = (a, b) if a < b else (b, a)
        if k not in km:
            km[k] = distance_km(locator_centre(a + "mm"), locator_centre(b + "mm"))
        return km[k] <= NEAR_KM

    def active(d, x):
        v = days.get(d, np.array([], "i8"))
        return bool(((v >= x - AROUND) & (v < x)).any() and ((v > x) & (v <= x + AROUND)).any())
    out = {}
    for d, x in lost:
        by = [w for w in by_day[x] if w != d and near(square[d, x], square[w, x])]
        one = [(square[w, x], x in heard.get(w, ())) for w in by if whole.get((w, x), 0) >= ENOUGH]
        two = [(square[w, x], x in far.get(w, ())) for w in by if active(w, x)]
        out[d, x] = verdict(one), verdict(two, 2)
    return out


def decision(total):
    """`total`: {rule: {verdict: cycles}}."""
    share = lambda r, v: total[r].get(v, 0) / max(1, sum(total[r].values()))
    if any(share(r, QUIET) > 0.1 for r in total):
        return "the limit goes back: the band was quiet for more than a tenth"
    if all(share(r, UNSURE) > 0.5 for r in total):
        return "the limit goes back: too little to tell"
    return "the limit stays"


def month(x):
    return f"{dt.date(1970, 1, 1) + dt.timedelta(days=int(x)):%Y%m}"


def far_days(root, expected):
    """{receiver: days with a WSPR-2 decode on the band from over 200 km}, from the extract's days inside the training part."""
    m, out = json.loads((Path(root) / manifest.MANIFEST).read_bytes()), defaultdict(set)
    if hashlib.sha256(manifest.canonical(m)).hexdigest() != expected:
        raise R.Refused("not the extract that step 9 read")
    files = [str(Path(root) / f["path"]) for f in m["files"] if H.START <= dt.date.fromisoformat(Path(f["path"]).stem) < H.END]
    if not files:
        raise R.Refused("no day of the training part")
    db = duckdb.connect()
    db.execute("SET temp_directory = ''; SET memory_limit = '16GB'; SET threads = 12; SET TimeZone = 'UTC'")
    for d, x in db.execute(f"SELECT DISTINCT rx_device, epoch(cycle)::BIGINT // {H.DAY} FROM read_parquet(?) WHERE band = {BAND} AND segment = 'main' AND state = 'decoded' AND mode = 'WSPR-2' AND rx_device IS NOT NULL"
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
    lost, whole, other, heard, square, cycles, alone = Counter(), {}, {}, {}, {}, Counter(), Counter()
    for done, d in enumerate(sorted(int(k) for k in was["overload_by_receiver"])):
        H.memory(done)
        r = {k: np.ma.filled(v, np.nan) if k in ("rms", "dt") else np.asarray(v) for k, v in db.execute(
            "SELECT band, segment, time, rms, ov, dt, h24, heard, square FROM read_parquet(?) WHERE device = ? ORDER BY band, segment, time", [[str(n) for n in names], d]).fetchnumpy().items()}
        on, t, state, h = states(r, was["overload_by_receiver"][str(d)]["kind"] == "other")
        ok, day = state == H.PASS, t // H.DAY
        four = ok[:, :4].all(1)
        heard[d] = set(np.unique(day[h]).tolist())
        for x, i, n in zip(*np.unique(day, return_index=True, return_counts=True)):
            x, k = int(x), slice(i, i + n)
            square[d, x] = str(r["square"][on[i]])
            other[d, x], whole[d, x] = int(four[k].sum()), int((four[k] & ok[k, 4]).sum())
            cycles[month(x)] += int(n)
            if gone := other[d, x] - whole[d, x]:
                lost[d, x] = gone
                alone[month(x)] += gone
    for m in {k.split()[2] for k in was["by_band_segment_month"] if k.startswith(f"{BAND} main ")} | set(cycles):
        c = was["by_band_segment_month"].get(f"{BAND} main {m}", {"cycles": 0, "schedule_alone": 0})
        if (c["cycles"], c["schedule_alone"]) != (cycles[m], alone[m]):
            raise R.Refused(f"{m}: not step 9's counts")
    got = judge(lost, whole, other, heard, far_days(root, was["extract"]), square)
    total, by_month = {"rule_1": Counter(), "rule_2": Counter()}, {}
    for key, v in got.items():
        for rule, w in zip(total, v):
            total[rule][w] += lost[key]
            by_month.setdefault(month(key[1]), {"rule_1": Counter(), "rule_2": Counter()})[rule][w] += lost[key]
    report = {"band": bands.name(BAND), "cycles": sum(cycles.values()), "lost_to_the_schedule_rule_alone": sum(lost.values()), "receivers": len({d for d, _ in lost}), "receiver_days": len(lost),
              "rules": total, "both_rules_together": Counter(" / ".join(v) for v in got.values()), "decision": decision(total),
              "by_month": {m: {"cycles": cycles[m], "lost": alone[m], **by_month[m]} for m in sorted(by_month)}}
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
