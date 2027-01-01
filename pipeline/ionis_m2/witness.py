"""Step 10, stage 1: which of the first look's pairs are a transmitter and a witness that proves it was sending? October 2025.

The rules are in ionis-devel, planning/V28-M2-TRANSMITTERS-PLAN.md, section 3, and were fixed before any of this was read. What passes is a *screened groundwave candidate*.

Reads, each with the first look's limits and one at a time:
  0  wspr.silver, the first look's query again at 670 hours. The look dropped lines as a station's own receiver by a rule that cut a name at its first "/"; they are judged again here. Every line
     the look kept must come back the same, or nothing is reported.
  1  wspr.bronze: the 6-character locators of the pairs' stations, by day, sending or receiving. Days 29 to 31 are left out: on them wspr.live gave the transmitter's subsquare as the receiver's (wspr.bronze SOURCE-19).
  2  wspr.wsprdaemon_noise: the same for WsprDaemon receivers, which report their locator there.
  3  station.site and station.device: groups and codes. The registry's locators only group names, as for the sealed list; none places a station.
  4  wspr.silver and wspr.wsprdaemon_silver: every WSPR-2 decode of the pairs still standing, on the main segment. WsprDaemon receives 80 and 60 m in two segments, and a decode in one proves
     nothing about a trial in the other, so the EU segment's (from 3,582,000 and 5,327,000 Hz, wspr.wsprdaemon_silver RULE-3) are left out at both sources.

Sealed stations and paths go as the lines arrive, before anything is added up. Names stay in the private folder (`private.json`, `decodes.npz`); `witness.json` holds codes and `stage1.json` counts.

    python -m ionis_m2.witness OUT --look PAIRS --beacons CSV --sealed SPEC --host HOST --end TIME
"""

import csv
import datetime as dt
import json
import math
import re
import resource
from collections import Counter
from pathlib import Path

import numpy as np
from ionis_eval import grouping
from ionis_extract import guard, manifest

from . import receivers as R
from . import transmitters as T
from .receivers import Refused

LOOK_SHA256 = "57b2f77eda702b35ec02b666c962a6bebadee30883d5337e84fd813937e9ed56"
COUNTS_SHA256 = "90dc55d4c8fbfbbd0811c000dc16850d0ef1574bbc2b80a4d2fc32386f52ac59"      # look.json, beside it: says which sealed list and groups decided what it left out
NEED = 670
DAYS, HOURS, MINUTES = 31, 24, 30                     # a slot is a day, an hour and one of the 30 even minutes
SLOTS = DAYS * HOURS * MINUTES
T0 = int(dt.datetime.combine(T.FIRST, dt.time(), dt.timezone.utc).timestamp())
LOCATOR_DAYS = 28                                     # wspr.bronze's locators are read on days 1 to 28
LEAST_DAYS, NEAR_KM, FAR_KM, APART_KM = 10, 5, 50, 3
PATTERN, RATE = 0.90, 0.98
ENOUGH, STEP_DB, SPREAD_DB, ODD_DAYS, NOISE_SHARE = 90, 3, 6, 2, 0.90
SLOPES = (0.8, 1.0, 1.2)
CLASSES = ("day", "twilight", "night")
DRAWS, SEED = 2000, 28
LINES = {"max_result_rows": 1_000_000}
LOCATORS = {"max_result_rows": 3_000_000}
DECODES = {"max_result_rows": 5_000_000}
WSPRNET, DAEMON = "wspr.silver", "wspr.wsprdaemon_silver"
_LOC = re.compile(r"[A-R]{2}[0-9]{2}([A-X]{2})?")


# ---- places ----

def where(lines):
    """{name: {6-character locator: its days}} from (name, locator, days as bits)."""
    out = {}
    for name, loc, days in lines:
        if len(loc) == 6:
            at = out.setdefault(name, {})
            at[loc] = at.get(loc, 0) | int(days)
    return out


def location(name, at):
    """(the station's one locator, None), or (None, why not)."""
    if grouping.is_portable(name):
        return None, "portable"
    if not at:
        return None, "no 6-character locator"
    if len(at) > 1:
        return None, "two or more locators"
    (loc, days), = at.items()
    return (loc, None) if days.bit_count() >= LEAST_DAYS else (None, "locator on too few days")


def gap_km(a, b):
    """The distance between the nearest points of two subsquares: the smallest over 101 latitudes of each, 46 m apart, at their nearest longitudes."""
    (la, lo), (lb, lp) = grouping.locator_centre(a), grouping.locator_centre(b)
    d = abs(lo - lp)
    x = math.radians(max(0.0, min(d, 360 - d) - 5 / 60))
    p, q = (np.radians(c + np.linspace(-1.25, 1.25, 101) / 60) for c in (la, lb))
    h = np.sin((p[:, None] - q) / 2) ** 2 + np.cos(p)[:, None] * np.cos(q) * math.sin(x / 2) ** 2
    return float(2 * grouping.EARTH_KM * np.arcsin(np.sqrt(h.min())))


centres_km = lambda a, b: grouping.distance_km(grouping.locator_centre(a), grouping.locator_centre(b))


def apart(a, b):
    """Why two locators are the wrong distance apart, or None."""
    km = centres_km(a, b)
    return "over 50 km" if km > FAR_KM else "under 5 km" if km < NEAR_KM else "subsquares under 3 km apart" if gap_km(a, b) < APART_KM else None


# ---- the sun ----

def elevation(unix, lat, lon):
    """The sun's height in degrees, without refraction: the low-precision formula of the Astronomical Almanac, good to about 0.01 degree of position."""
    n = np.asarray(unix, float) / 86400 - 10957.5
    g, q = np.radians((357.528 + 0.9856003 * n) % 360), (280.460 + 0.9856474 * n) % 360
    lam, eps = np.radians(q + 1.915 * np.sin(g) + 0.020 * np.sin(2 * g)), np.radians(23.439 - 4e-7 * n)
    ra, dec = np.arctan2(np.cos(eps) * np.sin(lam), np.cos(lam)), np.arcsin(np.sin(eps) * np.sin(lam))
    turn = np.radians((280.46062 + 360.98564737 * n + lon) % 360) - ra
    p = math.radians(lat)
    return np.degrees(np.arcsin(np.clip(math.sin(p) * np.sin(dec) + math.cos(p) * np.cos(dec) * np.cos(turn), -1, 1)))


def sun_class(a, b):
    """The class of each slot of the month, 0 day, 1 twilight, 2 night, at the middle of the path and of the two minutes."""
    u, v = (grouping._unit_vector(*grouping.locator_centre(x)) for x in (a, b))
    x, y, z = (i + j for i, j in zip(u, v))
    h = elevation(T0 + 120 * np.arange(SLOTS) + 60, math.degrees(math.atan2(z, math.hypot(x, y))), math.degrees(math.atan2(y, x)))
    return np.where(h > 6, 0, np.where(h < -6, 2, 1))


# ---- the judgement ----

ODD = np.arange(DAYS) % 2 == 0                         # the 1st, 3rd ... of the month


def one_each(slot, snr, power, noise):
    """One decode a slot, the strongest, with its own noise. Where several are equally strong and their noise differs, there is no one reading."""
    order = np.lexsort((-snr, slot))
    slot, snr, noise = slot[order], snr[order], noise[order]
    first = np.r_[True, slot[1:] != slot[:-1]] if len(slot) else np.zeros(0, bool)
    at = np.cumsum(first) - 1
    n, same = noise[first], np.ones(int(first.sum()), bool)
    np.logical_and.at(same, at, (noise == n[at]) | (snr < snr[first][at]))       # no reading is nan, which equals nothing
    return slot[first], snr[first], np.where(same, n, np.nan)


def patterns(heard):
    """The minutes of each half's pattern, as (odd days', even days'): decoded in 90 % or more of the half's hours."""
    return tuple(heard[half].sum((0, 1)) >= PATTERN * half.sum() * HOURS - 1e-9 for half in (ODD, ~ODD))


def steady(level, usable, slot, got, kind, tested):
    """'steady', 'not steady' or 'unverified' for one level. `level` and `usable` are by decoded judged slot, `got` the decodes of each day in those slots."""
    day = slot // (HOURS * MINUTES)
    if usable.mean() < NOISE_SHARE or any((usable & (kind == c)).sum() < ENOUGH for c in tested):
        return "unverified"
    with_level = np.bincount(day[usable], minlength=DAYS)
    if ((got > 0) & (with_level == 0)).sum() > ODD_DAYS:
        return "unverified"
    by = [level[usable & (kind == c)] for c in tested]
    middle = [np.median(v) for v in by]
    month = np.median(level[usable])
    moved = sum(1 for d in range(DAYS) if not got[d] or (with_level[d] and abs(np.median(level[usable & (day == d)]) - month) > STEP_DB))
    ok = max(middle) - min(middle) <= STEP_DB and all(np.subtract(*np.percentile(v, (90, 10))) <= SPREAD_DB for v in by) and moved <= ODD_DAYS
    return "steady" if ok else "not steady"


def interval(hit, due):
    """95 % of the share of slots decoded, from resampling days. `hit` and `due` are counts by day."""
    d = np.flatnonzero(due)
    i = d[np.random.default_rng(SEED).integers(0, len(d), (DRAWS, len(d)))]
    return [round(float(x), 5) for x in np.quantile(hit[i].sum(1) / due[i].sum(1), (0.025, 0.975))]


def noise_slope(snr, noise, slot):
    """SNR on measured noise over the decoded slots, least squares, with 95 % from resampling days. Reported for step 14; it decides nothing."""
    ok = np.isfinite(noise)
    x, y, day = noise[ok].astype(float), snr[ok].astype(float), slot[ok] // (HOURS * MINUTES)
    if len(x) < ENOUGH or np.ptp(x) == 0:
        return None
    x, y = x - x.mean(), y - y.mean()
    s = np.stack([np.bincount(day, w, DAYS) for w in (np.ones(len(x)), x, y, x * x, x * y)])
    f = lambda v: (v[4] - v[1] * v[2] / v[0]) / (v[3] - v[1] ** 2 / v[0])
    d = np.flatnonzero(s[0])
    i = d[np.random.default_rng(SEED).integers(0, len(d), (DRAWS, len(d)))]
    with np.errstate(divide="ignore", invalid="ignore"):
        draws = f(s[:, i].sum(2))
    return {"slope": float(f(s.sum(1))), "interval": [float(v) for v in np.nanquantile(draws, (0.025, 0.975))], "noise_sd_db": float(x.std()), "slots": len(x)}


def judge(slot, snr, power, noise, kind, recorded, rate=RATE):
    """One transmitter, witness and band over the month. `kind` is the sun's class of every slot; `recorded` says the witness has its own noise record.
    `why` lists every rule it fails; it passes if the list is empty."""
    stated = np.unique(power)
    slot, snr, noise = one_each(slot, snr, power, noise)
    heard = np.zeros(SLOTS, bool)
    heard[slot] = True
    grid = heard.reshape(DAYS, HOURS, MINUTES)
    odd, even = patterns(grid)
    due = np.zeros_like(grid)
    due[ODD], due[~ODD] = even, odd                    # each half is judged on the other's pattern
    due = due.reshape(-1)
    out = {"pattern": {"odd_days": np.flatnonzero(odd).tolist(), "even_days": np.flatnonzero(even).tolist()}, "why": []}
    why = out["why"]
    if len(stated) != 1:
        why.append("stated power changes")
    if not odd.any() or not even.any():
        why.append("no pattern in a half")
        return out
    by_day = lambda m: m.reshape(DAYS, -1).sum(1)
    half = {n: due & np.repeat(h, HOURS * MINUTES) for n, h in (("odd_days", ODD), ("even_days", ~ODD))}
    share = lambda m: {"slots": int(m.sum()), "decoded": int((m & heard).sum()), "share": float((m & heard).sum() / m.sum()), "interval": interval(by_day(m & heard), by_day(m))}
    out["halves"] = {n: share(m) for n, m in half.items()}
    out["classes"] = {c: share(m) if m.any() else {"slots": 0, "decoded": 0} for c, m in ((c, due & (kind == i)) for i, c in enumerate(CLASSES))}
    tested = [i for i, c in enumerate(CLASSES) if out["classes"][c]["slots"] >= ENOUGH]
    for i, c in enumerate(CLASSES):
        out["classes"][c]["enough"] = i in tested
    under = lambda x: x["decoded"] < rate * x["slots"] - 1e-9
    if any(under(x) for x in out["halves"].values()):
        why.append("under the rate in a half")
    if 0 not in tested or 2 not in tested:
        why.append("too few day or night slots")
    if any(under(out["classes"][CLASSES[i]]) for i in tested):
        why.append("under the rate in a class")
    out["sending"] = not {"no pattern in a half", "under the rate in a half", "too few day or night slots", "under the rate in a class"} & set(why)
    use = due[slot]
    s, v, n, k = slot[use], snr[use].astype(float), noise[use].astype(float), kind[slot[use]]
    got = np.bincount(s // (HOURS * MINUTES), minlength=DAYS)
    if tested and len(s):
        every = np.ones(len(s), bool)
        out["snr"] = steady(v, every, s, got, k, tested)
        if recorded:
            out["level"] = {str(b): steady(v + n / b, np.isfinite(n), s, got, k, tested) for b in SLOPES}
            said = set(out["level"].values())
            verdict = said.pop() if len(said) == 1 else "unverified"
            if out["sending"]:
                out["slope"] = noise_slope(v, n, s)
        else:
            verdict = out["snr"]
        if verdict != "steady":
            why.append(f"level {verdict}")
    elif "too few day or night slots" not in why:
        why.append("level unverified")
    out["_due"] = np.flatnonzero(due)
    out["_heard"] = heard
    return out


# ---- the reads ----

def _month(t, last=T.LAST):
    return f"{t} >= toDateTime('{T.FIRST} 00:00:00', 'UTC') AND {t} < toDateTime('{last} 00:00:00', 'UTC')"


def _bare(column):
    return f"upper(trimRight(toString({column}), '\\0'))"


PLACES = (f"SELECT {_bare('callsign')} AS tx, {_bare('grid')} AS tx_loc, {_bare('reporter')} AS rx, {_bare('reporter_grid')} AS rx_loc,"
          f" groupBitOr(bitShiftLeft(toUInt32(1), toDayOfMonth(timestamp, 'UTC') - 1)) AS days FROM wspr.bronze"
          f" WHERE {_month('timestamp', T.FIRST + dt.timedelta(days=LOCATOR_DAYS))} AND (tx IN {{tx:Array(String)}} OR rx IN {{rx:Array(String)}}) GROUP BY tx, tx_loc, rx, rx_loc")
NOISE_PLACES = (f"SELECT toString(site) AS name, toString(receiver) AS id, upper(toString(rx_loc)) AS loc, groupBitOr(bitShiftLeft(toUInt32(1), toDayOfMonth(time, 'UTC') - 1)) AS days"
                f" FROM wspr.wsprdaemon_noise WHERE {_month('time')} AND name IN {{rx:Array(String)}} GROUP BY name, id, loc")
DEVICES = "SELECT device_id, site_id, toString(rx_sign), toString(rx_id) FROM station.device WHERE registry_version = {version:UInt32} AND toString(rx_sign) IN {rx:Array(String)}"


def _decodes(table):
    t, rx, rx2, who, _ = T.SOURCES[table]
    key = f"concat(toString(tx_call), '|', toString({rx}), '|', toString({rx2}), '|', toString(tx_grid), '|', toString(rx_grid), '|', toString(band))"
    main = "segment = 'main'" if table == DAEMON else "NOT (band = 103 AND ifNull(frequency_hz, 0) >= 3582000 OR band = 104 AND ifNull(frequency_hz, 0) >= 5327000)"
    return key, (f"FROM {table} WHERE {T._where(t)} AND {who} AND {main} AND toString(tx_call) IN {{tx:Array(String)}} AND toString({rx}) IN {{rx:Array(String)}} AND {key} IN {{keys:Array(String)}}")


def decodes_sql(table):
    t = T.SOURCES[table][0]
    key, rest = _decodes(table)
    noise = "ifNull(toFloat64(rms_noise), nan)" if table == DAEMON else "nan"
    return f"SELECT {key} AS pair, intDiv(toUnixTimestamp({t}) - {T0}, 120) AS slot, toInt32(snr) AS snr, toInt32(power_dbm) AS power, {noise} AS noise {rest}"


def count_sql(table):
    return f"SELECT count() {_decodes(table)[1]}"


def clean(lines, sealed):
    """The lines of read 1 that may be used, and what went. Sealed first."""
    from ionis_extract.exclusion import block_code
    from ionis_eval.splits import field_block
    kept, gone = [], {k: 0 for k in ("returned", "sealed_station", "unreadable", "sealed_path", "kept")}
    for tx, a, rx, b, days in lines:
        gone["returned"] += 1
        if sealed.call(tx) or sealed.call(rx):
            why = "sealed_station"
        elif not (_LOC.fullmatch(a) and _LOC.fullmatch(b) and R._CALL.fullmatch(tx.encode()) and R._CALL.fullmatch(rx.encode())):
            why = "unreadable"
        elif block_code(field_block(a[:4]), field_block(b[:4])) in sealed.blocks:
            why = "sealed_path"
        else:
            why = "kept"
            kept.append((tx, a, rx, b, int(days)))
        gone[why] += 1
    return kept, gone


_line = lambda x: (x["tx"], x["rx"], x["rx2"], x["tx_square"], x["rx_square"], x["band"], x["minute"], x["hours"])
_pair = lambda x: (x["tx"], x["rx"], x["rx2"], x["tx_square"], x["rx_square"], x["band"])


def again(before, now):
    """The look's lines at 670 hours that still stand under the newer rule for names must all be there, and equal. Returns how many are new."""
    was = {_line(x) for x in before if x["hours"] >= NEED and not T.same_station(x["tx"], x["rx"])}
    new = {_line(x) for x in now}
    if was - new:
        raise Refused(f"{len(was - new)} lines of the first look have changed or gone")
    return len(new - was)


def place_pairs(pairs, known, daemon_at, groups):
    """({pair: (transmitter's locator, witness's locator)}, {pair: why not})."""
    good, bad = {}, {}
    for p in pairs:
        table, (tx, rx, rx2, a, b, _) = p
        at, why = location(tx, known.get(tx.upper()))
        to, whom = location(rx, daemon_at.get((rx, rx2)) if table == DAEMON else known.get(rx.upper()))
        why = why and f"transmitter: {why}" or whom and f"witness: {whom}"
        if not why and (at[:4] != a or to[:4] != b):
            why = "locator in another square"
        if not why and groups(tx) & groups(rx):
            why = "one station group"
        why = why or apart(at, to)
        if why:
            bad[p] = why
        else:
            good[p] = (at, to)
    return good, bad


TIMETABLE = {103: {1, 11, 21}, 105: {3, 13, 23}, 107: {5, 15, 25}, 109: {7, 17, 27}, 111: {9, 19, 29}}       # the beacon project's, as even minutes: 80 m at :02 :22 :42


def beacons(path):
    """{call: locator} of the published beacon list."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        return {r["Call"].strip().upper(): (r.get("Locator") or "").strip().upper() for r in csv.DictReader(f) if (r.get("Call") or "").strip()}


def beacon_report(listed, kept, known, placed):
    """Of the listed beacons: how many were heard at all, have one locator, and were heard by any receiver with one locator at 5 to 50 km."""
    met = {}
    for t, _, r, _, _ in kept:
        if t in listed:
            met.setdefault(t, set()).add(r)
    at = {t: location(t, known.get(t))[0] for t in met}
    spot = {r: location(r, known.get(r))[0] for r in set().union(*met.values())} if met else {}
    near = {t for t in met if at[t] and any(spot[r] and not T.same_station(t, r) and NEAR_KM <= centres_km(at[t], spot[r]) <= FAR_KM for r in met[t])}
    return {"listed": len(listed), "heard": len(met), "one_locator": sum(1 for v in at.values() if v), "that_is_the_listed_one": sum(1 for t, v in at.items() if v and v == listed[t]), "heard_by_a_receiver_at_5_to_50_km": len(near), "among_the_placed_pairs": len({p[1][0] for p in placed} & set(listed))}


def slots(due, heard, kind, classes):
    """The slots that may give trials and those missed, by class. A class with too few slots gives none: its slots are kept apart, for the count."""
    out = {"decoded": {}, "missed": {}, "too_few_to_use": {}}
    for i, c in enumerate(CLASSES):
        d, m = ([int(x) for x in due if heard[x] == h and kind[x] == i] for h in (True, False))
        if classes[c]["enough"]:
            out["decoded"][c], out["missed"][c] = d, m
        else:
            out["too_few_to_use"][c] = {"decoded": d, "missed": m}
    return out


def run(client, look, csv_path, spec, out):
    """The reads and the judgement. The sealed copy is deleted however this ends, and nothing half-made is left."""
    from ionis_extract import exclusion
    out, done, made = Path(out), False, ("private.json", "decodes.npz", "witness.json", "stage1.json")
    try:
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        guard.required(client)
        if manifest.sha256_file(look) != LOOK_SHA256:
            raise Refused("not the first look's lines")
        counts = Path(look).with_name("look.json")
        if manifest.sha256_file(counts) != COUNTS_SHA256:
            raise Refused("not the first look's counts")
        ledger, before, listed = [], json.loads(Path(look).read_text()), beacons(csv_path)
        out.mkdir(mode=0o700)
        group, calls, site = T.registry(client, out, ledger)
        s = exclusion.Sealed(str(spec), group, calls, 28)
        R.forget(spec)
        print("registry read; sealed copy deleted", flush=True)
        if json.loads(counts.read_text())["sealed"]["decides_by_sha256"] != s.fingerprint():
            raise Refused("the sealed list or the station groups have changed since the first look: its WsprDaemon lines can't be used again")
        groups = lambda name: {s.identity_group.get(i, i) for i in grouping.identities(name)}
        report = {"month": "2025-10", "reads": ledger, "sealed": {"spec_sha256": s.checksum, "decides_by_sha256": s.fingerprint()}}

        kept, gone, unchecked = T.screen(T.ask(client, "the look's lines again", out, T.pairs_sql(WSPRNET, NEED), ledger=ledger, **T.LINES), s)
        report["look_again"] = {"lines": gone, "names_that_cannot_be_checked": len({u[0] for u in unchecked}), "new_lines": again(before[WSPRNET], kept)}
        reused, gone, _ = T.screen([tuple(x[k] for k in ("tx", "band", "minute", "rx", "rx2", "tx_square", "rx_square", "hours")) for x in before[DAEMON] if x["hours"] >= NEED], s)      # today's sealed list, not the look's
        report["wsprdaemon_lines_reused"] = gone
        lines = [(WSPRNET, x) for x in kept] + [(DAEMON, x) for x in reused]
        pairs = sorted({(t, _pair(x)) for t, x in lines})
        report["pairs"] = {"to_judge": len(pairs), "transmitters": len({p[1][0] for p in pairs})}
        print("look read again", json.dumps(report["look_again"]), json.dumps(report["pairs"]), flush=True)

        tx = sorted({p[1][0].upper() for p in pairs})
        both = {*tx, *(p[1][1].upper() for p in pairs if p[0] == WSPRNET)}         # a station has one locator whether it sends or receives
        rows, gone = clean(T.ask(client, "the locators", out, PLACES, {"tx": sorted({*both, *listed}), "rx": sorted({*both, *listed})}, ledger=ledger, **LOCATORS), s)
        report["locators"] = {"wspr.bronze": gone}
        names = sorted({p[1][1] for p in pairs if p[0] == DAEMON})
        daemon = {}
        if names:
            got = T.ask(client, "WsprDaemon's locators", out, NOISE_PLACES, {"rx": names}, ledger=ledger, **LINES)
            for name, i, loc, days in got:
                if _LOC.fullmatch(loc):
                    daemon.setdefault((name, i), []).append((None, loc, days))
            kept = sum(map(len, daemon.values()))
            report["locators"]["wspr.wsprdaemon_noise"] = {"returned": len(got), "unreadable": len(got) - kept, "kept": kept}
            daemon = {k: where(v).get(None) for k, v in daemon.items()}
        at = where([(t, a, d) for t, a, _, _, d in rows] + [(r, b, d) for _, _, r, b, d in rows])
        good, bad = place_pairs(pairs, at, daemon, groups)
        report["pairs"]["placed"], report["pairs"]["not_placed"] = len(good), dict(Counter(bad.values()).most_common())
        stray = lambda at: bool(at) and len(at) > 1 and sorted(d.bit_count() for d in at.values())[-2] == 1
        report["pairs"]["transmitters_whose_other_locators_were_each_seen_on_one_day"] = sum(stray(at.get(t)) for t in tx)
        report["beacons"] = beacon_report(listed, rows, at, good)
        print("placed", json.dumps(report["pairs"]), flush=True)

        device = {}
        if any(p[0] == DAEMON for p in good):
            device = {(sign, i, int(n)): int(d) for d, n, sign, i in T.ask(client, "the devices", out, DEVICES, {"version": 2, "rx": names}, ledger=ledger, **LINES)}
        found, private, arrays = [], [], {}
        for table in (WSPRNET, DAEMON):
            mine = [p for p in good if p[0] == table]
            if not mine:
                continue
            key = {"|".join(map(str, p[1])): p for p in mine}
            if any("|" in str(x) for p in mine for x in p[1]):
                raise Refused("a name holds the mark that parts the names")
            given = {"tx": sorted({p[1][0] for p in mine}), "rx": sorted({p[1][1] for p in mine}), "keys": sorted(key)}
            total = T.ask(client, f"the decodes' count, {table}", out, count_sql(table), given, ledger=ledger)[0][0]
            rows = T.ask(client, f"the decodes, {table}", out, decodes_sql(table), given, ledger=ledger, **DECODES)
            if len(rows) != total:
                raise Refused(f"{table}: {len(rows)} decodes arrived, {total} counted")
            report.setdefault("decodes", {})[table] = total
            by = {}
            for k, *row in rows:
                by.setdefault(k, []).append(row)
            del rows
            if set(by) - set(key):
                raise Refused(f"{table}: a pair not asked for arrived")
            for k, p in sorted(key.items()):
                if k not in by:
                    bad[p] = "no decode on the main segment"
                    continue
                d = np.array(by.pop(k), float)
                slot = d[:, 0].astype("i8")
                if slot.min() < 0 or slot.max() >= SLOTS:
                    raise Refused("a decode outside the month")
                kind, band = sun_class(*good[p]), p[1][5]
                a = (slot, d[:, 1], d[:, 2].astype("i8"), d[:, 3], kind, table == DAEMON)
                r = judge(*a)
                arrays[f"p{len(private)}"] = d
                codes = {"tx_site": site.get((p[1][0].upper(), p[1][3]))}
                home = site.get((p[1][1].upper(), p[1][4]))
                codes |= {"rx_device": device.get((p[1][1], p[1][2], home))} if table == DAEMON else {"rx_site": home}
                if None in codes.values():
                    r["why"].append("no station code")
                due, heard = r.pop("_due", None), r.pop("_heard", None)
                line = {"source": table, "band": band, "segment": "main", "mode": "WSPR-2", **codes, "month": "2025-10", **r}
                if p[1][0].upper() in listed and band in TIMETABLE:
                    line["on_the_timetable"] = all(set(v) == TIMETABLE[band] for v in r["pattern"].values())
                private.append({"array": f"p{len(private)}", "pair": p[1], "locators": good[p], **line,
                                "passes_at": {str(x): not [w for w in judge(*a, rate=x)["why"]] for x in (0.95, 0.90)}})
                if not r["why"]:
                    found.append({**line, **slots(due, heard, kind, r["classes"])})
        report |= tally(private, found)
        report["judged"]["no_decode_on_the_main_segment"] = sum(w == "no decode on the main segment" for w in bad.values())
        (out / "private.json").write_text(json.dumps({"judged": private, "not_placed": [[*p, w] for p, w in bad.items()], "locators": {"transmitters": {t: at.get(t) for t in tx}}}))
        np.savez_compressed(out / "decodes.npz", **arrays)
        (out / "witness.json").write_text(json.dumps(found))
        (out / "stage1.json").write_text(json.dumps(report, indent=1))
        done = True
        print(json.dumps({k: report[k] for k in ("decodes", "judged", "result") if k in report}), flush=True)
    finally:
        if not done:
            for f in made:
                (out / f).unlink(missing_ok=True)
        R.forget(spec)


def tally(private, found):
    """Counts only. A transmitter is counted once a band, and once over all bands."""
    who = lambda v: {"transmitters": len({x["tx_site"] for x in v}), "transmitter_bands": len({(x["tx_site"], x["band"]) for x in v}), "pairs": len(v)}
    good = lambda f: who([x for x in private if f(x)])
    sending = [x for x in private if x.get("sending")]
    return {"judged": {"pairs": len(private), "fail_each_rule": dict(Counter(w for x in private for w in x["why"]).most_common()),
                       "fail_only_this_rule": dict(Counter(x["why"][0] for x in private if len(x["why"]) == 1).most_common())},
            "result": {"all": who(found), "by_band": {b: who([x for x in found if x["band"] == b]) for b in sorted({x["band"] for x in found})},
                       "with_a_noise_record": who([x for x in found if x["source"] == DAEMON]), "on_snr_alone": who([x for x in found if x["source"] == WSPRNET])},
            "decides_nothing": {"decoded_98_percent": who(sending), "steady_on_snr": good(lambda x: x.get("sending") and x.get("snr") == "steady"),
                                "at_95_percent": good(lambda x: x["passes_at"]["0.95"] and "no station code" not in x["why"]),
                                "at_90_percent": good(lambda x: x["passes_at"]["0.9"] and "no station code" not in x["why"]),
                                "listed_beacons_judged": dict(Counter("on the timetable" if x["on_the_timetable"] else "another pattern" for x in private if "on_the_timetable" in x)),
                                "slopes": [{**{k: x[k] for k in ("source", "tx_site", "rx_device", "band", "month")}, **x["slope"]} for x in sending if x.get("slope")],
                                "no_slope": {"no noise record": sum(1 for x in sending if x["source"] == WSPRNET), "noise constant or too few readings": sum(1 for x in sending if x["source"] == DAEMON and not x.get("slope"))}}}


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("out")
    for a in ("--look", "--beacons", "--sealed", "--host", "--end"):
        p.add_argument(a, required=True)
    a = p.parse_args(argv)
    try:
        import clickhouse_connect
        c = guard.Guard(clickhouse_connect.get_client(host=a.host, port=8123, send_receive_timeout=660), "v28-step10-stage1",
                        min(dt.datetime.fromisoformat(a.end), dt.datetime.now(dt.timezone.utc) + T.LONGEST), T.LIMITS, Path(f"{a.out}.STOP"), server_disk_floor=500 * guard.GIB, local_disk_floor=100 * guard.GIB)
        run(c, a.look, a.beacons, a.sealed, a.out)
    except Exception as e:
        raise SystemExit(R.told(e)) from None
    finally:
        try:
            R.forget(a.sealed)
        except OSError as e:
            raise SystemExit(f"THE SEALED COPY WAS NOT DELETED: {type(e).__name__}") from None


if __name__ == "__main__":
    main()
