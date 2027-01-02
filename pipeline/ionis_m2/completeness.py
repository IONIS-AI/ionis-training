"""Step 11: what is missing from both records, and the rules that make it unknown (ionis-devel planning/V28-M2-COMPLETENESS-PLAN.md).

    python -m ionis_m2.completeness dc4    OUT --health DIR --step9 DIR      DC4's result for each receiver, band and cycle, proved against step 9's counts
    python -m ionis_m2.completeness count  OUT --reads DIR --extract DIR --extract-sha256 HEX
    python -m ionis_m2.completeness report OUT --reads DIR --extract DIR --extract-sha256 HEX --long-record DIR --long-record-sha256 HEX      (of its files.sha256)

All of it runs on files: the reads (completeness_reads.py), the extract, the long record, and `health.collect`'s months. WSPR-2, 160 to 10 m. Every rule was fixed before any count.

**Rule L, lost decodes.** For a receiver, band and hour, the first that holds: 1, WSPRnet has decodes from the site that WsprDaemon lacks, two or more and over 5 % of the site's that hour. 2, the same on the band alone, where
it has 10 or more there. 3, the receiver has no decode in an hour in which another at its site has 20. 4, WSPRnet has nothing from the site that hour, and that UTC day the sites that can be checked lack over 5 % together (or none
could be checked). Each makes the hour unknown, heard and not heard alike. 5: can't be checked, and the day gives no reason; DC4 decides. 0: checked, nothing found.
**Learned from data:** the day's share pools sites, so a fold works it out again without its held-out stations: `held`.

**Rule G.** A receiver's hour with no known decoder generation, or with two, is "unknown": kept, never guessed, no trial dropped. The extract already holds it so; `generation` says it once more for the code that prepares the data.
**Rule W.** A band and month in which WSPRnet lacks over 5 % of the WSPR-2 decodes its WsprDaemon sites made, in cycles in which the long record counts the site as listening: its rows are unknown.
"""

import argparse
import datetime as dt
import hashlib
import json
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from ionis_eval.grouping import distance_km, locator_centre
from ionis_extract import manifest

from . import bands
from . import completeness_reads as C
from . import health as H
from . import receivers as R

SHARE, FEW, ON_BAND, SIBLING = 0.05, 2, 10, 20                        # rule L's limits; SHARE is rule W's too
UNKNOWN_BY = (1, 2, 3, 4)
W_MOST, L_LEAST, REST = 0.10, 0.5, 0.2                               # what goes to KI7MT: rule W over a tenth of a band's year, rule L leaving under half of one, a fifth of the fall unexplained
KM = (0, 500, 1500, 3000, 6000, 10000)
FLUX = (0, 80, 120, 160, 200)
TEN, HELPERS = bands.code("10 m"), (bands.code("12 m"), bands.code("15 m"))
NEAR_KM, FAR_KM, DB, RIGHT, WRONG, RECEIVERS = 500, 200, 3.0, 0.90, 0.05, 8        # section 5
table = lambda db, f: db.execute("SELECT * FROM read_parquet(?)", [str(f)]).df()
# the reads' columns. A day with nothing to count was saved without them, so each file is read beside an empty table that has them
INT, TEXT, YES = "BIGINT", "VARCHAR", "BOOLEAN"
COLUMNS = {
    "sites": {"site": INT, "band": INT, "segment": TEXT, "mode": TEXT, "hour": INT, "early": INT, "n": INT, "linked": INT, "other_form": INT, "lost": INT, "day": TEXT},
    "devices": {"device": INT, "site": INT, "band": INT, "segment": TEXT, "mode": TEXT, "hour": INT, "early": INT, "n": INT, "day": TEXT},
    "generations": {"device": INT, "hour": INT, "side": TEXT, "known": INT, "without": INT, "n": INT, "day": TEXT},
    "uploads": {"site": INT, "band": INT, "segment": TEXT, "hour": INT, "early": INT, "listening": INT, "n": INT, "missing": INT, "day": TEXT},
    "read2": {"band": INT, "state": TEXT, "found": YES, "extract_says_two": YES, "same_count": YES, "written": YES, "no_sender": YES, "stations": YES, "squares": YES, "n": INT, "day": TEXT},
    "read3": {"band": INT, "hour": INT, "km_from": INT, "others": INT, "decodes": INT, "day": TEXT},
    "rejects": {"source": TEXT, "rule": TEXT, "defect": TEXT, "band": INT, "n": INT, "month": TEXT}}
SAVED = lambda kind: "(SELECT " + ", ".join(f'NULL::{t} AS "{c}"' for c, t in COLUMNS[kind].items()) + " WHERE false UNION ALL BY NAME SELECT * FROM read_parquet(?, union_by_name = true))"
saved = lambda db, kind, f: db.execute(f"SELECT * FROM {SAVED(kind)}", [str(f)]).df()
bin_sql = lambda x, edges: "CASE " + " ".join(f"WHEN {x} >= {e} THEN {e}" for e in reversed(edges)) + " END"


# ---- the rules ----
def rule_l(db, sites, devices, present, held=()):
    """A frame (day, hour, site, device, band, reason, on_band, at_site, alone) for the receiver-hours of `present` (day, hour, site, device, band). `sites` and `devices`: read 1's frames. `on_band`: WSPRnet's decodes from the site there; `at_site`: on every band;
    `alone`: the site has one receiver that hour. `held`: sites that may not take part in a day's pooled share."""
    for n, f in (("s0", sites), ("d0", devices), ("present", present), ("held", pd.DataFrame({"site": pd.Series(list(held), dtype="int64")}))):
        db.register(n, f)
    return db.execute(f"""
      WITH u AS (SELECT day, hour, site, band, sum(n) AS n, sum(lost) AS lost FROM s0 WHERE mode = 'WSPR-2' AND {C.usable()} GROUP BY ALL),
      h AS (SELECT p.day, p.hour, p.site, coalesce(sum(u.n), 0) AS n, coalesce(sum(u.lost), 0) AS lost FROM (SELECT DISTINCT day, hour, site FROM present) p LEFT JOIN u USING (day, hour, site) GROUP BY ALL),
      pooled AS (SELECT day, sum(lost) > {SHARE} * sum(n) AS over FROM h WHERE n > 0 AND site NOT IN (SELECT site FROM held) GROUP BY day),
      k AS (SELECT p.day, p.hour, p.site, p.device, coalesce(sum(d.n), 0) AS n FROM (SELECT DISTINCT day, hour, site, device FROM present) p
            LEFT JOIN (SELECT day, hour, device, sum(n) AS n FROM d0 WHERE mode = 'WSPR-2' AND {C.usable()} GROUP BY ALL) d USING (day, hour, device) GROUP BY ALL),
      most AS (SELECT day, hour, site, max(n) FILTER (device != 0) AS n, count(DISTINCT device) AS receivers FROM (SELECT * FROM k UNION ALL SELECT day, hour, site, device, sum(n) FILTER ({C.usable()}) FROM d0 WHERE mode = 'WSPR-2' GROUP BY ALL) GROUP BY ALL)      -- a receiver with decodes and no trials is there too; 0 is every one the registry hasn't, so it never makes the 20
      SELECT p.day, p.hour, p.site, p.device, p.band,
        CASE WHEN h.lost >= {FEW} AND h.lost > {SHARE} * h.n THEN 1 WHEN u.n >= {ON_BAND} AND u.lost >= {FEW} AND u.lost > {SHARE} * u.n THEN 2 WHEN k.n = 0 AND most.n >= {SIBLING} THEN 3
             WHEN h.n = 0 AND coalesce(pooled.over, true) THEN 4 WHEN h.n = 0 THEN 5 ELSE 0 END::UTINYINT AS reason, coalesce(u.n, 0)::INTEGER AS on_band, h.n::INTEGER AS at_site, most.receivers = 1 AS alone
      FROM (SELECT DISTINCT day, hour, site, device, band FROM present) p JOIN h USING (day, hour, site) JOIN k USING (day, hour, site, device) JOIN most USING (day, hour, site) LEFT JOIN u USING (day, hour, site, band) LEFT JOIN pooled USING (day)
      ORDER BY ALL""").df()


def generation(known):
    """Rule G: the one generation known in a receiver's hour, else 'unknown'. `known`: those of its decodes."""
    g = {x for x in known if x and x != "unknown"}
    return g.pop() if len(g) == 1 else "unknown"


def rule_w(db, uploads, held=()):
    """{(month, band): share missing} of read 1's `uploads`, and the ones over the limit. Its sites are pooled, so a fold gives its held-out ones."""
    db.register("u0", uploads)
    db.register("held", pd.DataFrame({"site": pd.Series(list(held), dtype="int64")}))
    got = db.execute(f"SELECT day[:7] AS month, band, sum(missing) / sum(n) FROM u0 WHERE listening = 1 AND {C.usable()} AND site NOT IN (SELECT site FROM held) GROUP BY ALL ORDER BY ALL").fetchall()
    share = {(m, int(b)): float(s) for m, b, s in got}
    return share, {k for k, s in share.items() if s > SHARE}


# ---- DC4, for every band ----
def states(r, settled):
    """(time, band, segment, rms, decoded, state of each check) for one receiver, as `health.judge` works them out. `r`: its rows by band, segment and time. `settled`: known not to be an RX888."""
    day, state = r["time"] // H.DAY, np.zeros((len(r["time"]), len(H.CHECKS)), "i1")
    known = np.isfinite(r["dt"])
    at, first = np.unique(r["time"][known], return_index=True)
    offset = r["dt"][known].astype(float)[first]
    if (r["dt"][known].astype(float) != offset[np.searchsorted(at, r["time"][known])]).any():
        raise R.Refused("a receiver has two clock readings in one cycle")
    state[:, 3] = H.overload(r["ov"], not settled, day, np.unique(day[r["ov"] > 0]))
    state[:, 2] = H.clock(r["time"], at, offset)[0]
    for b in np.unique(r["band"]):
        on = r["band"] == b
        state[on, 4] = H.schedule(r["time"][on], r["time"][on & r["heard"].astype(bool)], r["h24"][on])
        for s in np.unique(r["segment"][on]):
            k = np.flatnonzero(on & (r["segment"] == s))
            rms = r["rms"][k].astype(float)
            days = H.daily(r["time"][k], rms)
            state[k, 0], state[k, 1] = H.constant(rms), H.floor(*days)[np.searchsorted(days[0], day[k])]
    return state


def together(state):
    """One state from the five: fail if any fails, else unknown if any is, else pass."""
    return np.where((state == H.FAIL).any(1), H.FAIL, np.where((state == H.UNKNOWN).any(1), H.UNKNOWN, H.PASS)).astype("u1")


def dc4(out, health, step9):
    """One file a month of every receiver-cycle with its DC4 state, and the 10 m test's material. Passing cycles must equal step 9's for every receiver, band and month."""
    out, was, passing = Path(out), json.loads((Path(step9) / "health.json").read_text()), json.loads((Path(step9) / "passing.json").read_text())
    names = [Path(health) / f"{m:%Y-%m}.parquet" for m in H.months()]
    for n in names:
        H.kept_month(n, was["extract"])
    (out / "dc4").mkdir(parents=True, exist_ok=True)
    (out / "by-receiver").mkdir(exist_ok=True)
    db, got, ten, made = C.duck(), defaultdict(dict), {}, []
    for done, d in enumerate(sorted(int(k) for k in was["overload_by_receiver"])):
        H.memory(done)
        r = {k: np.ma.filled(v, np.nan) if k in ("rms", "dt") else np.asarray(v) for k, v in db.execute(
            "SELECT band, segment, time, rms, ov, dt, h24, heard, square FROM read_parquet(?) WHERE device = ? ORDER BY band, segment, time", [[str(n) for n in names], d]).fetchnumpy().items()}
        state = states(r, was["overload_by_receiver"][str(d)]["kind"] == "other")
        one = together(state)
        month = r["time"].astype("datetime64[s]").astype("datetime64[M]").astype("i8")
        key = pd.DataFrame({"band": r["band"], "segment": r["segment"], "month": (1970 + month // 12) * 100 + month % 12 + 1, "ok": one == H.PASS})
        for (b, s, m), n in key.groupby(["band", "segment", "month"]).ok.agg(["sum", "size"]).iterrows():
            if n["sum"]:
                got[f"{b} {s} {m}"][str(d)] = [int(n["sum"]), int(n["size"])]
        f = pd.DataFrame({"device": np.full(len(one), d, "u4"), "band": r["band"], "segment": r["segment"], "time": r["time"], "dc4": one})
        db.register("one", f)
        db.execute(f"COPY one TO '{out}/by-receiver/{d}.parquet' (FORMAT parquet, COMPRESSION zstd)")
        made.append(f"{out}/by-receiver/{d}.parquet")
        ten[d] = ten_days(r, state)
    if dict(got) != passing:
        raise R.Refused("not step 9's passing cycles")
    for m in H.months():
        db.execute(f"COPY (SELECT * FROM read_parquet({made!r}) WHERE time >= {H.epoch(m)} AND time < {H.epoch((m.replace(day=1) + dt.timedelta(days=32)).replace(day=1))} ORDER BY time, device, band) TO '{out}/dc4/{m:%Y-%m}.parquet' (FORMAT parquet, COMPRESSION zstd)")
    pd.concat([pd.DataFrame(v).assign(device=d) for d, v in ten.items() if len(v["day"])]).to_json(out / "dc4/ten.json", orient="records")
    C.note(out / "dc4/done.json", {"extract": was["extract"]}, [*(out / "dc4" / f"{m:%Y-%m}.parquet" for m in H.months()), out / "dc4/ten.json"])
    print("DC4 equals step 9's for", len(got), "bands and months", flush=True)


def ten_days(r, state):
    """One receiver's 10 m days: cycles, cycles that pass, those lost to a gap over 14 days alone, whether it decoded there and on 12 or 15 m, the day's median noise, its square."""
    on = np.flatnonzero((r["band"] == TEN) & (r["segment"] == "main"))
    day, heard = r["time"] // H.DAY, r["heard"].astype(bool)
    ok, other = (state[on] == H.PASS), set(np.unique(day[np.isin(r["band"], HELPERS) & heard]).tolist())
    d = np.unique(r["time"][on][heard[on]])
    d = d[(d >= H.epoch(H.START)) & (d < H.epoch(H.END))]
    t = r["time"][on]
    both = (np.searchsorted(d, t, side="left") > 0) & (np.searchsorted(d, t, side="right") < len(d))
    gap = ok[:, :4].all(1) & ~ok[:, 4] & both & (r["h24"][on] > 0)
    out = defaultdict(list)
    for x, i, n in zip(*np.unique(day[on], return_index=True, return_counts=True)):
        k, rms = slice(i, i + n), r["rms"][on[i:i + n]].astype(float)
        rms = rms[np.isfinite(rms)]
        for c, v in (("day", int(x)), ("cycles", int(n)), ("passing", int(ok[k].all(1).sum())), ("gap", int(gap[k].sum())), ("heard", bool(heard[on[k]].any())), ("other_band", int(x) in other),
                     ("noise", float(np.median(rms)) if len(rms) else None), ("readings", len(rms)), ("square", str(r["square"][on[i]]))):
            out[c].append(v)
    return out


# ---- counting the extract ----
def dc4_of(out, sha):
    """Refuse DC4 results that are missing, changed or of another extract."""
    n = C.done(Path(out) / "dc4/done.json")
    if not n or n["extract"] != sha:
        raise R.Refused("no DC4 result here for this extract")


def counted(out, reads, sha, first):
    """What a month's counts are made from: any change of it makes them again, by hand, in a new folder."""
    files = [*(f"{reads}/read1/{d}.json" for d in H.days_of(first)), f"{reads}/sites-of-receivers.parquet", f"{out}/dc4/{first:%Y-%m}.parquet"]
    return {"extract": sha, "code": manifest.sha256_file(__file__) + C.judged_by(), "inputs": hashlib.sha256("".join(manifest.sha256_file(f) for f in files).encode()).hexdigest()}


def month_done(out, reads, sha, first):
    """Whether a month is counted. One made from anything else, or whose files have changed, is refused."""
    n = C.done(Path(out) / "counts" / f"{first:%Y-%m}.json")
    if n and n["from"] != counted(out, reads, sha, first):
        raise R.Refused(f"{first:%Y-%m}: counted from other inputs or by other code. Use a new folder")
    return bool(n)


def count(out, reads, extract, sha):
    """One file a month of trial counts, with rule L and DC4 on every trial. A day's counts must add up to the manifest's."""
    out, reads, db = Path(out), Path(reads), C.duck()
    m = C.made_from(extract, sha)
    C.finished(reads)
    dc4_of(out, sha)
    if json.loads((reads / "inputs.json").read_text())["extract"] != sha:
        raise R.Refused("the reads are of another extract")
    db.register("site_of", table(db, reads / "sites-of-receivers.parquet"))
    (out / "counts").mkdir(parents=True, exist_ok=True)
    for first in H.months():
        name = out / "counts" / f"{first:%Y-%m}"
        if month_done(out, reads, sha, first):
            continue
        files, trials, hours, gens, daily, whole, sites, far, clock, sides, made = H.month_files(extract, sha, first), [], [], [], [], [], [], [], [], [], []
        for f, n in files:
            day = Path(f).stem
            if not n:
                continue
            db.execute(f"""CREATE OR REPLACE TEMP TABLE t AS SELECT rx_device AS device, band, segment::VARCHAR AS segment, epoch(cycle)::BIGINT AS time, hour(cycle)::INTEGER AS hour, mode::VARCHAR AS mode, state::VARCHAR AS state, evidence_receivers AS others,
                coalesce({bin_sql('distance_km', KM)}, -1) AS km_from, distance_km AS km, mid_elevation AS sun, rx_generation::VARCHAR AS generation FROM read_parquet(?)""", [f])
            total = dict(db.execute("SELECT state, count(*) FROM t GROUP BY 1").fetchall())
            if {k: total.get(k, 0) for k in ("decoded", "not_decoded", "unknown")} != {k: m["per_day"][day][k] for k in ("decoded", "not_decoded", "unknown")}:
                raise R.Refused(f"{day}: not the manifest's trials")
            db.execute("DELETE FROM t WHERE band NOT BETWEEN 102 AND 111 OR device IS NULL")
            present = db.execute(f"SELECT DISTINCT '{day}' AS day, t.hour, s.site, t.device, t.band FROM t LEFT JOIN site_of s USING (device) WHERE t.mode = 'WSPR-2'").df()
            if present.site.isna().any():
                raise R.Refused(f"{day}: a receiver the reads don't know")
            gens.append(db.execute(f"""SELECT t.band, t.mode, CASE WHEN g.known = 1 THEN coalesce(t.generation, 'unknown') ELSE 'unknown' END AS generation, t.state, count(*)::BIGINT AS n
                FROM t LEFT JOIN {SAVED('generations')} g ON g.device = t.device AND g.hour = t.hour AND g.side = CASE WHEN t.mode LIKE 'WSPR%' THEN 'wspr' ELSE 'fst4w' END GROUP BY ALL""", [str(reads / f"read1/{day}.generations.parquet")]).df())      # rule G: none known in the receiver's hour, or two, this trial's own decode included
            sides.append(db.execute(f"""SELECT p.side, least(coalesce(g.known, 0), 2)::INTEGER AS generations, count(*)::BIGINT AS receiver_hours FROM (SELECT DISTINCT device, hour, CASE WHEN mode LIKE 'WSPR%' THEN 'wspr' ELSE 'fst4w' END AS side FROM t) p
                LEFT JOIN {SAVED('generations')} g ON g.device = p.device AND g.hour = p.hour AND g.side = p.side GROUP BY ALL""", [str(reads / f"read1/{day}.generations.parquet")]).df())      # a receiver with trials and no decode has none
            if not len(present):
                continue
            l = rule_l(db, saved(db, "sites", reads / f"read1/{day}.sites.parquet"), saved(db, "devices", reads / f"read1/{day}.devices.parquet"), present)
            db.register("l", l)
            sites.append(db.execute(f"""SELECT u.*, x.stays FROM (SELECT day, hour, site, band, sum(n)::BIGINT AS decodes, sum(linked)::BIGINT AS linked, sum(other_form)::BIGINT AS other_form, sum(lost)::BIGINT AS lost FROM s0 WHERE mode = 'WSPR-2' AND {C.usable()} GROUP BY ALL) u
                SEMI JOIN present p ON p.day = u.day AND p.hour = u.hour AND p.site = u.site
                LEFT JOIN (SELECT day, hour, site, band, bool_or(reason NOT IN {UNKNOWN_BY}) AS stays FROM l GROUP BY ALL) x ON x.day = u.day AND x.hour = u.hour AND x.site = u.site AND x.band = u.band""").df())      # every band of an hour with trials; `stays` is empty where the band has none
            far.append(db.execute(f"SELECT DISTINCT device, time // {H.DAY} AS at FROM t WHERE band = {TEN} AND segment = 'main' AND state = 'decoded' AND mode = 'WSPR-2' AND km > {FAR_KM}").df())
            hours.append(l.groupby(["day", "band", "reason"]).size().reset_index(name="receiver_hours"))
            trials.append(db.execute(f"""SELECT t.band, t.hour, t.km_from, CASE WHEN t.sun >= 6 THEN 'day' WHEN t.sun <= -6 THEN 'night' WHEN t.sun IS NULL THEN 'none' ELSE 'twilight' END AS light,
                  CASE WHEN t.others >= 10 THEN 10 WHEN t.others >= 5 THEN 5 WHEN t.others >= 2 THEN 2 ELSE 1 END AS others, l.reason, l.on_band > 0 AND l.alone AS checked, NOT l.alone AS shared, l.at_site > 0 AS can_check, d.dc4, t.state, count(*)::BIGINT AS n
                FROM t JOIN l USING (device, band, hour) JOIN read_parquet('{out}/dc4/{first:%Y-%m}.parquet') d ON d.device = t.device AND d.band = t.band AND d.segment = t.segment AND d.time = t.time WHERE t.mode = 'WSPR-2' GROUP BY ALL""").df())
            want, have = db.execute("SELECT count(*) FROM t WHERE mode = 'WSPR-2'").fetchone()[0], int(trials[-1].n.sum())
            if want != have:
                raise R.Refused(f"{day}: {want:,} trials, {have:,} after the joins")
            clock.append(db.execute(f"SELECT DISTINCT time // 3600 AS at FROM t WHERE mode = 'WSPR-2'").df())
            daily.append(db.execute(f"SELECT '{day}' AS day, band, count(DISTINCT device) AS receivers, count(DISTINCT time) AS cycles, count(*)::BIGINT AS trials, count(*) FILTER (state = 'decoded')::BIGINT AS decoded FROM t WHERE mode = 'WSPR-2' GROUP BY ALL").df())
            whole.append(db.execute(f"SELECT '{day}' AS day, count(DISTINCT device) AS receivers, count(DISTINCT time) AS cycles FROM t WHERE mode = 'WSPR-2'").df())
        for k, v in (("trials", trials), ("hours", hours), ("generations", gens), ("daily", daily), ("days", whole), ("sites", sites), ("far", far), ("clock", clock), ("sides", sides)):
            if v:
                v = pd.concat(v)
                by, add = [c for c in v.columns if c not in ("n", "receiver_hours", "receivers", "cycles", "trials", "decoded")], [c for c in v.columns if c in ("n", "receiver_hours", "receivers", "cycles", "trials", "decoded")]
                if k not in ("sites", "far", "clock"):
                    v = v.groupby(by, dropna=False)[add].sum().reset_index()
                C.put(v.assign(month=f"{first:%Y-%m}"), f"{name}.{k}.parquet")
                made.append(Path(f"{name}.{k}.parquet"))
        n = int(sum(t.n.sum() for t in trials))
        C.note(Path(f"{name}.json"), {"from": counted(out, reads, sha, first), "days": len(files), "trials": n}, made)
        print(f"{first:%Y-%m}", len(files), n, flush=True)


# ---- section 4: why so few are decoded from May to November 2025 ----
def heard(t):
    """Share decoded of the trials whose state is known."""
    k = t[t.state != "unknown"]
    return float(k.n[k.state == "decoded"].sum() / k.n.sum()) if k.n.sum() else None


def fall(early, late):
    """The fall in the share decoded from `early` to `late` (trial counts), taken apart in the plan's order: each step leaves out more trials of both, the last weighs `late` to `early`'s mix."""
    steps, e, l = [("all trials", lambda t: t), ("hours rule L makes unknown", lambda t: t[~t.reason.isin(UNKNOWN_BY)]), ("trials that fail DC4, or don't pass it", lambda t: t[t.dc4 == H.PASS]), ("fewer than two other receivers", lambda t: t[t.others >= 2])], early, late
    rows = []
    for name, keep in steps:
        e, l = keep(e), keep(l)
        rows.append({"step": name, "early": heard(e), "late": heard(l)})
    mix = ["band", "km_from", "light", "others"]
    known = lambda t: t[t.state != "unknown"].assign(d=lambda x: x.n * (x.state == "decoded")).fillna({"km_from": -1}).groupby(mix)[["n", "d"]].sum()      # -1: the distance isn't known
    both = known(e).join(known(l), lsuffix="_e", rsuffix="_l", how="left")
    use = both[both.n_l > 0]
    weigh = lambda c: float((use.n_e * use[f"d_{c}"] / use[f"n_{c}"]).sum() / use.n_e.sum()) if len(use) else None
    rows.append({"step": "a different mix", "early": weigh("e"), "late": weigh("l")})
    if any(r[k] is None for r in rows for k in ("early", "late")):
        return {"steps": rows, "to_ki7mt": True, "why": "a step has no trials"}
    for r in rows:
        r["fall"] = r["early"] - r["late"]
    for a, b in zip(rows, rows[1:]):
        b["accounts_for"] = a["fall"] - b["fall"]
    first, rest = rows[0]["fall"], rows[-1]["fall"]
    return {"steps": rows, "fall": first, "unexplained": rest, "mix_cells_without_late_trials": float(1 - use.n_e.sum() / both.n_e.sum()), "to_ki7mt": bool(first > 0 and rest > REST * first)}


# ---- section 5: a second way for a receiver to pass on 10 m ----
def second_way(ten, far):
    """`ten`: ten_days' rows with `device`. `far`: {device: days with a 10 m decode from over 200 km}. The receiver with the most cycles lost to the 14-day limit takes no part, nor does one that never passes a day: with no usual noise it could
    only ever be called "not working", and would count as right. A day needs 360 noise readings to be judged, for the same reason. Shares are the mean of the receivers' own, so no one decides."""
    t = pd.DataFrame(ten)
    lost = t.groupby("device").gap.sum()
    left_out = int(lost.idxmax()) if lost.max() > 0 else None
    usual = t[t.passing >= H.READINGS].groupby("device").noise.median().dropna()
    never = int(t.device.nunique() - t.device.isin(usual.index).groupby(t.device).any().sum())
    t = t[t.device.isin(usual.index)].copy()
    t["says"] = t.other_band & ((t.noise - t.device.map(usual)).abs() <= DB)
    t = t[t.readings >= H.READINGS]
    was = t[(t.passing >= H.READINGS) & t.heard & (t.device != left_out)]
    whole, week = t[t.cycles >= H.READINGS], lambda x: x // 7
    seven = whole.assign(week=week(whole.day)).groupby(["device", "week"]).agg(days=("day", "nunique"), heard=("heard", "any"), square=("square", "first"))
    near, silent = {}, []
    always = {(d, w) for d, v in far.items() if d != left_out for w in {week(x) for x in v} if all(w * 7 + i in v for i in range(7))}
    at = lambda s: locator_centre(s + "mm")
    place = t.groupby("device").square.first()
    for (d, w), r in seven[(seven.days == 7) & ~seven.heard].iterrows():
        if d == left_out:
            continue
        n = 0
        for o, v in always:
            if v == w and o != d and o in place.index:
                k = (place[o], r.square)
                if k not in near:
                    near[k] = distance_km(at(k[0]), at(k[1])) <= NEAR_KM
                n += near[k]
        if n >= 2:
            silent.append((d, w))
    wasnt = t[np.array([(d, week(x)) in set(silent) for d, x in zip(t.device, t.day)], bool)]
    rate = lambda f: (float(f.groupby("device").says.mean().mean()) if len(f) else None, int(f.device.nunique()), len(f))
    (right, a, n), (wrong, b, k) = rate(was), rate(wasnt)
    good = a >= RECEIVERS and b >= RECEIVERS and right >= RIGHT and wrong <= WRONG
    return {"left_out": left_out, "receivers_with_no_usual_noise": never, "says_working_when_it_was": right, "receivers": a, "days": n, "says_working_when_it_wasnt": wrong, "receivers_silent": b, "days_silent": k, "decision": "the second way can be used" if good else "the 14-day limit stays"}


# ---- the report ----
utc = lambda t: dt.datetime.fromtimestamp(int(t), dt.timezone.utc).strftime("%Y-%m-%d %H:%M")
WD = ("wsprdaemon_spots", "wsprdaemon_noise")


def register_says(gaps, feeds, starts, length):
    """What the gap register says of each period: 'observed' if it holds every feed observed for all of it, 'not in it' if it has nothing of a feed for some of it, else 'gap'."""
    a, says = np.asarray(starts, float), None

    def held(g):
        g = g.sort_values("start")                                     # its intervals never overlap
        if not len(g):
            return np.zeros(len(a))
        sizes = (g.end - g.start).to_numpy(float)
        x, y = np.column_stack([g.start, g.end]).ravel().astype(float), np.column_stack([np.cumsum(sizes) - sizes, np.cumsum(sizes)]).ravel()
        return np.interp(a + length, x, y) - np.interp(a, x, y)
    whole = [gaps[(gaps.feed == f) & (gaps.substream == "")] for f in feeds]
    seen = np.all([held(g[g.state == "observed"]) == length for g in whole], axis=0)
    known = np.all([held(g) == length for g in whole], axis=0)
    return np.where(seen, "observed", np.where(known, "gap", "not in it")).tolist()


def thin(days, gaps, feeds=WD, first=C.FIRST, last=C.LAST):
    """[(day, what the register says)] of the days with under half the usual receivers or cycles, or none. Usual: the higher of the medians of the 60 days before and the 60 after, so a loss of up to two months can't pass for usual, or of one month at either end of the record, where one side is missing."""
    d = days.set_index("day")[["receivers", "cycles"]].astype(float)
    d.index = pd.to_datetime(d.index)
    d = d.reindex(pd.date_range(first, last), fill_value=0)
    before = d.shift(1).rolling(60, min_periods=15).median()
    after = d[::-1].shift(1).rolling(60, min_periods=15).median()[::-1]
    usual = np.fmax(before, after)
    low = d.index[((d < usual / 2) | (d == 0)).any(axis=1)]
    return list(zip([str(x.date()) for x in low], register_says(gaps, feeds, [x.tz_localize("UTC").timestamp() for x in low], H.DAY)))


def empty_hours(seen, gaps, feeds=WD, first=C.FIRST, last=C.LAST):
    """[(from, to, what the register says)] of the runs of hours in which a record has nothing. `seen`: its hours, counted from 1970."""
    day = lambda x: int(dt.datetime(x.year, x.month, x.day, tzinfo=dt.timezone.utc).timestamp()) // 3600
    at = np.setdiff1d(np.arange(day(first), day(last) + 24), np.asarray(list(seen), "i8"))
    runs = []
    for h, say in zip(at.tolist(), register_says(gaps, feeds, at * 3600, 3600)):
        if runs and runs[-1][1] == h and runs[-1][2] == say:
            runs[-1][1] = h + 1
        else:
            runs.append([h, h + 1, say])
    return [(utc(a * 3600), utc(b * 3600), say) for a, b, say in runs]


def frozen(root, sha):
    """The long record's rows, its network table and its solar files, each proved by its own lists of hashes, and the lists by `sha`."""
    root = Path(root)
    if manifest.sha256_file(root / "files.sha256") != sha:
        raise R.Refused("not the long record named")
    listed = lambda f: [x.split("  ", 1) for x in (root / f).read_text().splitlines()]
    files = [(h, root / f) for h, f in listed("files.sha256")]
    for h, f in files:
        if manifest.sha256_file(f) != h:
            raise R.Refused(f"the long record's {f.name} isn't the one listed")
    rows = [(h, root / "rows" / f) for h, f in listed("rows.sha256")]
    for h, f in rows:
        if manifest.sha256_file(f) != h:
            raise R.Refused(f"the long record's rows of {f.stem} aren't those listed")
    got = {"rows": [str(f) for _, f in rows], "solar": [str(f) for _, f in files if f.suffix == ".parquet"], "network": str(root / "network.csv")}
    if not got["rows"] or not got["solar"] or root / "network.csv" not in [f for _, f in files] or root / "rows.sha256" not in [f for _, f in files]:
        raise R.Refused("the long record's list lacks a part")
    return got


def coverage(db, seen, first, last):
    """For each year, band and flux range of a record: its days with that flux, and what the record holds, 0 where it has nothing. `seen`: (day, band, n). `flux`: (day, f)."""
    db.register("seen", seen)
    flux = f"CASE WHEN f IS NULL THEN 'none' ELSE ({bin_sql('f', FLUX)})::VARCHAR END"
    return db.execute(f"""WITH d AS (SELECT strftime(x, '%Y-%m-%d') AS day, {flux} AS flux_from FROM range(DATE '{first}', DATE '{last}' + 1, INTERVAL 1 DAY) r(x) LEFT JOIN flux ON flux.day = strftime(x, '%Y-%m-%d')),
        y AS (SELECT day[:4] AS year, r.f::VARCHAR AS flux_from, count(*) FILTER (d.flux_from = r.f::VARCHAR) AS days FROM d, (SELECT unnest({[str(x) for x in FLUX] + ['none']!r}) AS f) r GROUP BY ALL),
        n AS (SELECT day[:4] AS year, flux_from, band, sum(seen.n)::BIGINT AS n, count(DISTINCT day) AS days FROM seen JOIN d USING (day) GROUP BY ALL)
        SELECT y.year, b.band, y.flux_from, y.days AS days_with_this_flux, coalesce(n.days, 0) AS days_in_the_record, coalesce(n.n, 0) AS n FROM y, (SELECT unnest(range(102, 112)) AS band) b LEFT JOIN n ON n.year = y.year AND n.flux_from = y.flux_from AND n.band = b.band ORDER BY ALL""").df().to_dict("records")


def report(out, reads, long_record, long_sha, extract, sha):
    out, reads, db = Path(out), Path(reads), C.duck()
    C.made_from(extract, sha)
    dc4_of(out, sha)
    read, old = C.finished(reads), frozen(long_record, long_sha)
    lack = [f"{m:%Y-%m}" for m in H.months() if not month_done(out, reads, sha, m)]
    if lack:
        raise R.Refused(f"{len(lack)} months aren't counted, the first {lack[0]}")
    noted = {f for m in H.months() for f in C.done(out / "counts" / f"{m:%Y-%m}.json")["files"]}
    of = lambda k: [str(out / "counts" / f) for f in sorted(noted) if f.endswith(f".{k}.parquet")]
    every = lambda k: db.execute("SELECT * FROM read_parquet(?)", [of(k)]).df()
    t, res = every("trials"), {}
    t["year"] = t.month.str[:4]
    unknown = t.reason.isin(UNKNOWN_BY)
    share = lambda f, by: [{**dict(zip(by, k if isinstance(k, tuple) else (k,))), "before": heard(g), "after": heard(g[~g.reason.isin(UNKNOWN_BY)]), "trials": int(g.n.sum()), "left": int(g.n[~g.reason.isin(UNKNOWN_BY)].sum())} for k, g in f.groupby(by)]
    db.execute("CREATE TABLE q1 AS SELECT day, hour, site, band, decodes, linked, other_form, lost, stays FROM read_parquet(?)", [of("sites")])      # the hours in which the extract has trials at the site
    before = [f for f in read["sites"] if Path(f).name[:10] < str(C.FIRST)]
    if before:                                                         # no trials then: the sites with a WsprDaemon spot that day
        db.execute(f"""INSERT INTO q1 SELECT day, hour, site, band, sum(n), sum(linked), sum(other_form), sum(lost), NULL FROM {SAVED('sites')} WHERE mode IN ('WSPR-2', 'unknown') AND {C.usable()}
            AND (day, site) IN (SELECT DISTINCT day, site FROM {SAVED('devices')}) GROUP BY ALL""", [before, [f.replace(".sites.", ".devices.") for f in before]])
    day = "FROM q1 WHERE true"
    whole = db.execute(f"SELECT day[:4] AS year, band, sum(n)::BIGINT AS decodes, sum(lost)::BIGINT AS lost, round(sum(lost) / sum(n), 5) AS share FROM {SAVED('sites')} WHERE mode IN ('WSPR-2', 'unknown') AND {C.usable()} GROUP BY ALL ORDER BY ALL", [read["sites"]]).df().to_dict("records")
    res["Q1 WSPRnet decodes WsprDaemon lacks"] = {"which is which": "from 2023, 'by band and month' and the rest hold only hours with trials at the site: a loss there is a false not-heard. 'over every hour' adds the hours with none: a loss there is missing coverage", "over every hour of the sites, trials there or not": whole, "by band and month": db.execute(f"SELECT day[:7] AS month, band, sum(decodes)::BIGINT AS decodes, sum(linked)::BIGINT AS linked, sum(other_form)::BIGINT AS other_form, sum(lost)::BIGINT AS lost {day} GROUP BY ALL ORDER BY ALL").df().to_dict("records"),
        "by site and month": db.execute(f"SELECT day[:7] AS month, site, sum(decodes)::BIGINT AS decodes, sum(lost)::BIGINT AS lost {day} GROUP BY ALL ORDER BY ALL").df().to_dict("records"),
        "by hour": db.execute(f"SELECT hour, sum(decodes)::BIGINT AS decodes, sum(lost)::BIGINT AS lost {day} GROUP BY ALL ORDER BY ALL").df().to_dict("records"),
        "by day, the known periods": db.execute(f"SELECT day, sum(decodes)::BIGINT AS decodes, sum(lost)::BIGINT AS lost {day} AND (day BETWEEN '2024-05-11' AND '2024-12-06' OR day BETWEEN '2025-02-28' AND '2025-03-06' OR day BETWEEN '2025-04-08' AND '2025-05-21') GROUP BY ALL ORDER BY ALL").df().to_dict("records")}
    res["rule L"] = {"trials by reason, band and year": t.groupby(["year", "band", "reason"]).n.sum().reset_index().to_dict("records"), "trials at sites with two or more receivers": int(t.n[t.shared].sum()), "trials": int(t.n.sum()),
                     "lost decodes that stay, by band and year": db.execute("SELECT day[:4] AS year, band, sum(decodes)::BIGINT AS decodes, sum(lost)::BIGINT AS lost, round(sum(lost) / sum(decodes), 5) AS share FROM q1 WHERE stays GROUP BY ALL ORDER BY ALL").df().to_dict("records"), "share heard, by band": share(t, ["band"]), "by band and year": share(t, ["band", "year"]), "by hour": share(t, ["hour"]), "by distance": share(t, ["km_from"]),
                     "to KI7MT: under half left": [(b, y) for (b, y), g in t.groupby(["band", "year"]) if g.n[~g.reason.isin(UNKNOWN_BY)].sum() < L_LEAST * g.n.sum()]}
    up = db.execute(f"SELECT * FROM {SAVED('uploads')}", [read["uploads"]]).df()
    rates, over = rule_w(db, up)
    rows = {(m, int(b)): int(n) for m, b, n in db.execute("SELECT strftime(cycle, '%Y-%m'), band, count(*) FROM read_parquet(?) GROUP BY ALL", [old["rows"]]).fetchall()}
    year, cut = defaultdict(int), defaultdict(int)
    for (m, b), n in rows.items():
        year[m[:4], b] += n
        cut[m[:4], b] += n * ((m, b) in over)
    res["Q2 WsprDaemon decodes WSPRnet lacks"] = {"share, by band and month": [[m, b, round(s, 5)] for (m, b), s in rates.items()], "minutes 0 to 9 apart": db.execute("SELECT day[:7] AS month, band, early, listening, sum(n)::BIGINT AS decodes, sum(missing)::BIGINT AS missing FROM u0 GROUP BY ALL ORDER BY ALL").df().to_dict("records"),
        "before 2020-06": "unknown: no second record", "rule W: over 5 %": sorted(over), "to KI7MT: over a tenth of a band's year": sorted((y, b, round(c / year[y, b], 4)) for (y, b), c in cut.items() if c > W_MOST * year[y, b])}
    gaps, daily = table(db, read["gaps"][0]), every("daily")
    net = db.execute("SELECT day::VARCHAR AS day, band, segment::VARCHAR AS segment, receivers, cycles FROM read_csv(?)", [old["network"]]).df()
    day_of = dt.date.fromisoformat
    each = [{"band": int(b), "segment": s, "from": f.day.min(), "to": f.day.max(), "days": thin(f, gaps, ("wspr",), day_of(f.day.min()), day_of(f.day.max()))} for (b, s), f in net.groupby(["band", "segment"])]      # its receivers are counted band by band, so they can't be added up
    hours = db.execute("SELECT DISTINCT epoch(cycle)::BIGINT // 3600 FROM read_parquet(?)", [old["rows"]]).fetchall()
    found = {"Tier A": {"thin days": thin(every("days"), gaps), "hours with nothing": empty_hours(every("clock")["at"], gaps)}, "long record": {"thin days, by band": each, "hours with nothing": empty_hours([h for h, in hours], gaps, ("wspr",), C.L.FIRST)}}
    res["Q3 gaps and rejects"] = {"gap register": gaps.assign(hours=(gaps.end - gaps.start) / 3600).groupby(["feed", "substream", "state", "reason"]).hours.agg(["sum", "size"]).reset_index().to_dict("records"), "its intervals that aren't observed": [{"feed": g.feed, "substream": g.substream, "from": utc(g.start), "to": utc(g.end), "state": g.state, "reason": g.reason} for g in gaps[gaps.state != "observed"].itertuples()], **found,
        "rejects": db.execute(f"SELECT source, rule, band, month, sum(n)::BIGINT AS n FROM {SAVED('rejects')} GROUP BY ALL ORDER BY ALL", [read["rejects"]]).df().to_dict("records")}
    wrong, part = [], lambda f, those: round(float(f.n[those.reindex(f.index)].sum() / f.n.sum()), 5) if f.n.sum() else "unknown"
    for (b, y), g in t.groupby(["band", "year"]):
        ok, seen = g[g.dc4 == H.PASS], g[g.checked]
        wrong.append({"band": int(b), "year": y, "passes, decodes lost": part(ok[ok.can_check], ok.reason.isin((1, 2))), "WSPRnet shows it decoding, DC4 fails": part(seen, seen.dc4 == H.FAIL),
                      "WSPRnet shows it decoding, DC4 unknown": part(seen, seen.dc4 == H.UNKNOWN), "passing trials that can't be checked": int(ok.n[~ok.can_check].sum())})
    res["Q4 DC4's errors, in trials"] = wrong
    res["Q5 DC5's errors"] = "unknown: no transmitter with an independent record of when it sent"
    w = db.execute(f"SELECT band, state, found, extract_says_two, written, no_sender, stations, squares, sum(n)::BIGINT AS n FROM {SAVED('read2')} GROUP BY ALL", [read["read2"]]).df()
    two = w[w.found & w.extract_says_two]
    res["Q6 who the two are"] = {"not found by their code": int(w.n[~w.found].sum()), "trials": int(w.n.sum()), "counted again, not two by the same rule": int(two.n[~two.written].sum()), "two by the same rule, where the extract says one": int(w.n[w.found & w.written & ~w.extract_says_two].sum()), "of those passing DC5, share that would fail": [{"band": int(b), "state": s, "trials": int(g.n.sum()), **{k: part(g[g[k].notna()], g[k] == False) for k in ("no_sender", "stations", "squares")}, "squares, can't be told": int(g.n[g.squares.isna()].sum())}
        for (b, s), g in two.groupby(["band", "state"])]}
    res["Q7 what the two-receiver rule leaves out"] = {"Tier A": {k: [{k: v.item() if hasattr(v, "item") else v, "share": round(float(g.n[g.others == 1].sum() / g.n.sum()), 5), "trials": int(g.n.sum())} for v, g in t.groupby(k)] for k in ("band", "km_from", "hour")},
        "the long record, decodes": db.execute(f"SELECT day[:4] AS year, band, km_from, sum(decodes) FILTER (others < 2)::BIGINT AS left_out, sum(decodes)::BIGINT AS decodes FROM {SAVED('read3')} GROUP BY ALL ORDER BY ALL", [read["read3"]]).df().fillna(0).to_dict("records"),
        "the long record, days with no sample": [Path(f).stem for f in read["read3"] if not db.execute("SELECT count(*) FROM read_parquet(?)", [f]).fetchone()[0]],
        "the long record, decodes by hour": db.execute(f"SELECT day[:4] AS year, band, hour, sum(decodes) FILTER (others < 2)::BIGINT AS left_out, sum(decodes)::BIGINT AS decodes FROM {SAVED('read3')} GROUP BY ALL ORDER BY ALL", [read["read3"]]).df().fillna(0).to_dict("records"),
        "heard by nobody": "unknown: in no record"}
    g = every("generations")
    res["Q8 decoder generation"] = {"share of trials unknown, by outcome": [{"mode": w, "band": int(b), "month": m, "state": s, "unknown": round(float(x.n[x.generation == "unknown"].sum() / x.n.sum()), 5), "trials": int(x.n.sum())} for (w, b, m, s), x in g.groupby(["mode", "band", "month", "state"])],
        "trials by generation and outcome": g.groupby(["mode", "generation", "state"]).n.sum().reset_index().to_dict("records"),
        "receiver-hours with trials, by generations known (2: two or more)": every("sides").groupby(["side", "generations"]).receiver_hours.sum().reset_index().to_dict("records")}
    db.execute("CREATE TABLE flux AS SELECT strftime(cycle, '%Y-%m-%d') AS day, avg(sfi_observed) AS f FROM read_parquet(?) GROUP BY 1", [old["solar"]])
    res["Q9 coverage"] = {"Tier A, trials": coverage(db, daily[["day", "band", "trials"]].rename(columns={"trials": "n"}), C.FIRST, C.LAST),
        "long record, decodes": coverage(db, db.execute("SELECT day::VARCHAR AS day, band, sum(decodes)::BIGINT AS n FROM read_csv(?) GROUP BY ALL", [old["network"]]).df(), C.L.FIRST, C.LAST)}
    months = lambda y: t[t.month.isin([f"{y}-{m:02d}" for m in range(5, 12)])]
    res["Q10 May to November 2025 against 2023"] = fall(months(2023), months(2025))
    far = defaultdict(set)
    for d, x in every("far")[["device", "at"]].itertuples(index=False):
        far[int(d)].add(int(x))
    res["Q11 10 m"] = second_way(json.loads((out / "dc4/ten.json").read_text()), far)
    (out / "report.json").write_text(json.dumps(res, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x)))
    print("trials", int(t.n.sum()), "unknown by rule L", int(t.n[unknown].sum()), "median month's share WSPRnet lacks", round(statistics.median(rates.values()), 4), flush=True)
    return res


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("step", choices=["dc4", "count", "report"])
    a.add_argument("out")
    for x in ("--health", "--step9", "--reads", "--extract", "--extract-sha256", "--long-record", "--long-record-sha256"):
        a.add_argument(x)
    a = a.parse_args(argv)
    try:
        dc4(a.out, a.health, a.step9) if a.step == "dc4" else count(a.out, a.reads, a.extract, a.extract_sha256) if a.step == "count" else report(a.out, a.reads, a.long_record, a.long_record_sha256, a.extract, a.extract_sha256)
    except Exception as e:
        raise SystemExit(R.told(e)) from None


if __name__ == "__main__":
    main()
