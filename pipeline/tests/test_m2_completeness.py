"""Step 11's rules and counting (ionis_m2/completeness.py), on made-up rows only. Run from pipeline/: uv run python tests/test_m2_completeness.py"""
import datetime as dt
import hashlib
import json
import shutil
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ionis_extract import manifest  # noqa: E402
from ionis_m2 import completeness as K, completeness_reads as C, health as H, receivers as R  # noqa: E402

bad = 0


def check(name, got, want):
    global bad
    ok = got == want
    bad += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {got!r}" + ("" if ok else f" (want {want!r})"))


# ---- rule L ----
DAY = "2025-07-15"
S = lambda *v: pd.DataFrame(v, columns=["site", "band", "n", "lost", "hour", "early", "mode", "day"])
s = lambda site, band, n, lost, hour=12, early=0, mode="WSPR-2", day=DAY: (site, band, n, lost, hour, early, mode, day)
D = lambda *v: pd.DataFrame([(x[0], x[2] if len(x) > 2 else 1, x[1], 12, "WSPR-2", DAY, x[3] if len(x) > 3 else 0) for x in v], columns=["device", "site", "n", "hour", "mode", "day", "early"])


def rule(sites, devices=((1, 50),), present=((1, 1, 107),), day=DAY, **k):
    """{(device, band): reason}. `present`: (site, device, band)."""
    p = pd.DataFrame([(day, 12, *x) for x in present], columns=["day", "hour", "site", "device", "band"])
    return {(int(r.device), int(r.band)): int(r.reason) for r in K.rule_l(C.duck(), S(*sites), D(*devices).assign(day=day), p, **k).itertuples()}


one = lambda *a, **k: rule(*a, **k)[1, 107]
check("2 of 39 lost is over 5 %", one([s(1, 107, 39, 2)]), 1)
check("2 of 40 is not", one([s(1, 107, 40, 2)]), 0)
check("1 lost is never enough, whatever the share", one([s(1, 107, 2, 1)]), 0)
check("a lost hour takes the site's other bands with it", rule([s(1, 107, 20, 10)], present=[(1, 1, 107), (1, 1, 105)]), {(1, 105): 1, (1, 107): 1})
check("one band alone, 10 or more there", rule([s(1, 107, 10, 2), s(1, 105, 200, 0)], present=[(1, 1, 107), (1, 1, 105)]), {(1, 105): 0, (1, 107): 2})
check("but not with 9", one([s(1, 107, 9, 2), s(1, 105, 200, 0)]), 0)
check("another site's loss doesn't touch it", one([s(1, 107, 50, 0), s(2, 107, 50, 50)]), 0)
check("another mode's loss doesn't count", one([s(1, 107, 50, 0), s(1, 107, 50, 50, mode="FST4W-120")]), 0)
check("minutes 0-9 count in July 2025", one([s(1, 107, 50, 50, early=1)]), 1)
early = lambda day: rule([s(1, 107, 50, 50, early=1, day=day), s(1, 107, 50, 0, day=day)], day=day)[1, 107]
check("but not while WSPRnet was losing them", [early(d) for d in ("2023-09-30", "2023-10-01", "2025-05-31", "2025-06-01")], [1, 0, 0, 1])
pair = lambda n: rule([s(1, 107, 50, 0)], [(1, n)], [(1, 1, 107), (1, 2, 107)])
check("a silent receiver whose neighbour has 20", pair(20), {(1, 107): 0, (2, 107): 3})
check("and 19", pair(19), {(1, 107): 0, (2, 107): 0})
check("the neighbour counts though it has no trials that hour", rule([s(1, 107, 50, 0)], [(2, 20)], [(1, 1, 107)]), {(1, 107): 3})
check("receivers the registry hasn't never make the 20 together", rule([s(1, 107, 50, 0)], [(0, 20, 1)], [(1, 1, 107)]), {(1, 107): 0})
OLD = "2024-02-15"
check("a sibling's 20 decodes in minutes 0-9 of the depleted months prove nothing", rule([s(1, 107, 50, 0, day=OLD)], [(2, 20, 1, 1)], [(1, 1, 107)], day=OLD), {(1, 107): 0})
check("nor do a receiver's own there make it working", rule([s(1, 107, 50, 0, day=OLD)], [(1, 5, 1, 1), (2, 20)], [(1, 1, 107)], day=OLD), {(1, 107): 3})
far = ((1, 1, 107), (2, 2, 107))
check("can't be checked, on a day others lost: unknown", rule([s(2, 107, 100, 6)], present=far)[1, 107], 4)
check("on a day they didn't: DC4 decides", rule([s(2, 107, 100, 5)], present=far)[1, 107], 5)
check("on a day when nothing could be checked: unknown", one([]), 4)
check("a fold's held-out site doesn't decide another's day", rule([s(2, 107, 100, 50), s(3, 107, 100, 0)], present=[*far, (3, 3, 107)], held=[2])[1, 107], 5)
check("but its own hours are still judged", rule([s(2, 107, 100, 50), s(3, 107, 100, 0)], present=[*far, (3, 3, 107)], held=[2])[2, 107], 1)
# the planted check: a tenth of one site's decodes gone, every other site whole
rng = np.random.default_rng(1)
n = {(a, h): int(rng.integers(40, 90)) for a in range(1, 9) for h in range(24)}
p = pd.DataFrame([(DAY, h, a, a, 107) for a, h in n], columns=["day", "hour", "site", "device", "band"])
got = K.rule_l(C.duck(), S(*[s(a, 107, v, v // 10 if a == 5 else 0, hour=h) for (a, h), v in n.items()]), D(), p)
check("a tenth of one site's decodes taken away: that site, every hour, and no other", sorted({int(x) for x in got.device[got.reason == 1]}) + [int((got.reason == 1).sum())], [5, 24])

# ---- rules G and W ----
check("one generation, none, two", [K.generation(x) for x in (["a", "a", "unknown"], ["unknown"], [], ["a", "b"])], ["a", "unknown", "unknown", "unknown"])
u = lambda *v: pd.DataFrame(v, columns=["site", "band", "listening", "n", "missing", "early", "day"])
w = lambda f, **k: K.rule_w(C.duck(), f, **k)[1]
check("over 5 % in a month, while listening", w(u((1, 107, 1, 100, 6, 0, DAY), (1, 105, 1, 100, 5, 0, DAY), (1, 103, 0, 100, 90, 0, DAY))), {("2025-07", 107)})
check("without the held-out site", w(u((1, 107, 1, 100, 50, 0, DAY), (2, 107, 1, 100, 0, 0, DAY)), held=[1]), set())

# ---- the fall of 2025 ----
t = lambda *v: pd.DataFrame(v, columns=["band", "km_from", "light", "others", "reason", "dc4", "state", "n"])
cell = lambda heard, of, band=107, others=2, reason=0, dc4=0: [(band, 0, "day", others, reason, dc4, "decoded", heard), (band, 0, "day", others, reason, dc4, "not_decoded", of - heard)]
good = t(*cell(20, 100))
f = K.fall(good, t(*cell(20, 100), *cell(0, 100, reason=1)))
check("a fall that is all lost hours", ([round(r["accounts_for"], 6) for r in f["steps"][1:]], f["to_ki7mt"]), ([0.1, 0, 0, 0], False))
f = K.fall(t(*cell(40, 100), *cell(10, 100, band=111)), t(*cell(4, 10), *cell(19, 190, band=111)))
check("a fall that is all mix", (round(f["steps"][-1]["accounts_for"], 6), round(f["unexplained"], 6), f["to_ki7mt"]), (0.135, 0, False))
f = K.fall(good, t(*cell(10, 100)))
check("a fall nothing explains goes to KI7MT", (round(f["unexplained"], 6), f["to_ki7mt"]), (0.1, True))
far_off = lambda heard: t(*cell(20, 100), *cell(heard, 100)).assign(km_from=[0.0, 0.0, None, None])
check("a fall among trials with no distance isn't taken for mix", round(K.fall(far_off(20), far_off(0))["unexplained"], 6), 0.1)
check("unknown trials have no share", K.heard(t(*cell(20, 100), (107, 0, "day", 2, 0, 0, "unknown", 900))), 0.2)

# ---- 10 m ----
W0 = 2800 * 7


def ten(d, silent=False, square="FN42", other=True, noise=-140.0, gap=0, days=14):
    return [{"device": d, "day": W0 + i, "cycles": 700, "passing": 0 if silent else 700, "gap": gap, "heard": not silent, "other_band": other, "noise": noise, "readings": 700, "square": square} for i in range(days)]


hears = {d: set(range(W0, W0 + 14)) for d in range(1, 20)}
dead = lambda noise, k=8, **v: [x for d in range(30, 30 + k) for x in (*ten(d, noise=-140, days=0), *[{**y, "day": y["day"] - 70} for y in ten(d)], *ten(d, silent=True, noise=noise, **v))]
live = [x for d in range(1, 10) for x in ten(d)]
r = K.second_way([*live, *dead(-150)], hears)
check("silent receivers whose noise fell are told from working ones", (r["says_working_when_it_was"], r["says_working_when_it_wasnt"], r["receivers_silent"], r["decision"]), (1.0, 0.0, 8, "the second way can be used"))
check("with the same noise they aren't, and the limit stays", K.second_way([*live, *dead(-140)], hears)["decision"], "the 14-day limit stays")
never = [{**x, "passing": 0} for d in range(100, 400) for x in ten(d, silent=True)]
r = K.second_way([*live, *dead(-140, 9), *never], hears)
check("receivers that never pass can't make a wrong rule look right", (r["says_working_when_it_wasnt"], r["receivers_silent"], r["receivers_with_no_usual_noise"], r["decision"]), (1.0, 9, 300, "the 14-day limit stays"))
check("nor can silent days with too few noise readings", K.second_way([*live, *[{**x, "readings": 359} if not x["heard"] else x for x in dead(-150)]], hears)["receivers_silent"], 0)
check("nor make up the 8", K.second_way([*live, *dead(-150, 7), *never], hears)["decision"], "the 14-day limit stays")
check("7 silent receivers are too few", K.second_way([*live, *dead(-150, 7)], hears)["decision"], "the 14-day limit stays")
check("none near enough to say", K.second_way([*live, *dead(-150, square="JN58")], hears)["receivers_silent"], 0)
check("nor as one of two witnesses", K.second_way([*ten(1), *ten(25, gap=100), *dead(-150)], {1: hears[1], 25: hears[1]})["receivers_silent"], 0)
check("the receiver with the most lost takes no part", K.second_way([*live, *ten(25, gap=100), *dead(-150)], hears)["left_out"], 25)

# ---- DC4 for every band equals step 9's ----
tmp = Path(tempfile.mkdtemp())
H.START, H.END = dt.date(2025, 9, 20), dt.date(2025, 10, 12)
C.FIRST, C.LAST = H.START, H.END - dt.timedelta(days=1)
T0, extract, rows = H.epoch(H.START), tmp / "x", []
days = [H.START + dt.timedelta(days=i) for i in range((H.END - H.START).days)]
for d in (1, 2, 3):
    for b in (107, 111):
        for c in range(0, len(days) * 720, 2):
            heard = rng.random() < 0.3 and not (d == 2 and c > 9000)
            rows.append((T0 + c * 120, d, b, "main", 5, "EM12", 30, "WSPR-2", "decoded" if heard else "not_decoded", "FN42", int(rng.integers(1, 12)), "wd-3.1/wspr", float(rng.normal(-140, 3)), 1 if d == 3 and c % 20 == 0 else 0, 50, 0.1 if c % 3 else 2.5, 2000, 20.0))
f = pd.DataFrame(rows, columns=["t", "rx_device", "band", "segment", "tx_code", "tx_grid", "tx_power_dbm", "mode", "state", "rx_grid", "evidence_receivers", "rx_generation", "rms_level", "ov", "decodes_24h", "dt_recent_median", "distance_km", "mid_elevation"])
f["dt_recent_median"] = f.groupby(["rx_device", "t"]).dt_recent_median.transform("first")
files, per_day = [], {}
for d in days:
    x = f[(f.t >= H.epoch(d)) & (f.t < H.epoch(d) + H.DAY)]
    path = extract / f"tier_a/{d:%Y/%m}/{d}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    db = C.duck()
    db.register("x", x)
    db.execute(f"COPY (SELECT to_timestamp(t) AS cycle, * EXCLUDE (t) FROM x) TO '{path}' (FORMAT parquet)")
    files.append({"path": str(path.relative_to(extract)), "rows": len(x), "sha256": manifest.sha256_file(path)})
    per_day[str(d)] = {"decoded": int((x.state == "decoded").sum()), "not_decoded": int((x.state == "not_decoded").sum()), "unknown": 0}
m = {"files": files, "per_day": per_day}
(extract / manifest.MANIFEST).write_text(json.dumps(m))
sha = hashlib.sha256(manifest.canonical(m)).hexdigest()
H.collect(tmp / "h", extract, sha)
(tmp / "kept").mkdir()
(tmp / "kept/places.json").write_text(json.dumps({"longitude": {}, "ka9q": [3]}))
np.save(tmp / "kept/noise.npy", np.array([(d,) for d in (1, 2, 3)], [("device", "<u4")]))
H.judge(tmp / "h", tmp / "kept")
out = tmp / "out"
(out / "by-receiver").mkdir(parents=True)
C.put(pd.DataFrame([(9, 107, "main", T0, 0)], columns=["device", "band", "segment", "time", "dc4"]), out / "by-receiver/old.parquet")      # an old file: not read
K.dc4(out, tmp / "h", tmp / "h")
state = {k: int(v) for k, v in C.duck().execute(f"SELECT dc4, count(*) FROM read_parquet('{out}/dc4/*.parquet') GROUP BY 1").fetchall()}
check("every cycle has a state, and there are some of each", (sum(state.values()), sorted(state)), (len(f), [0, 1, 2]))
was = json.loads((tmp / "h/passing.json").read_text())
next(iter(was.values()))["1"][0] += 1
(tmp / "h2").mkdir()
(tmp / "h2/passing.json").write_text(json.dumps(was))
shutil.copy(tmp / "h/health.json", tmp / "h2")
try:
    K.dc4(tmp / "no", tmp / "h", tmp / "h2")
    check("one cycle more than step 9 had", "went through", "refused")
except R.Refused as e:
    check("one cycle more than step 9 had", "not step 9's" in str(e), True)

# ---- the whole of it, on the same made-up month ----
reads = tmp / "reads"
for x in ("read1", "read2", "read3", "read4"):
    (reads / x).mkdir(parents=True)
C.put(pd.DataFrame({"device": [1, 2, 3], "site": [1, 2, 3]}), reads / "sites-of-receivers.parquet")
for d in days:
    lose = d == dt.date(2025, 9, 25)
    hr = range(24)
    ten_m = [(1, 105, "main", "WSPR-2", h, 0, 40, 40, 0, 0, str(d)) for h in hr]      # a band with no trials
    C.put(pd.DataFrame([(a, 107, "main", "WSPR-2", h, 0, 60, 50, 0, 10 if lose and a == 1 else 0, str(d)) for a in (1, 2, 3) for h in hr] + ten_m, columns=["site", "band", "segment", "mode", "hour", "early", "n", "linked", "other_form", "lost", "day"]), reads / f"read1/{d}.sites.parquet")
    C.put(pd.DataFrame([(a, a, 107, "main", "WSPR-2", h, 0, 50, str(d)) for a in (1, 2, 3) for h in hr], columns=["device", "site", "band", "segment", "mode", "hour", "early", "n", "day"]), reads / f"read1/{d}.devices.parquet")
    C.put(pd.DataFrame([(a, h, "wspr", 1 + (h == 3), 0, 50, str(d)) for a in (1, 2, 3) for h in hr if (a, h) != (1, 5)], columns=["device", "hour", "side", "known", "without", "n", "day"]), reads / f"read1/{d}.generations.parquet")
    C.put(pd.DataFrame([(a, 107, "main", h, 0, 1, 50, 4, str(d)) for a in (1, 2, 3) for h in hr], columns=["site", "band", "segment", "hour", "early", "listening", "n", "missing", "day"]), reads / f"read1/{d}.uploads.parquet")
for k in ("devices", "generations", "uploads"):                       # and a day on which no receiver decoded anything
    C.put(pd.DataFrame(columns=[]).assign(day=str(days[-1])), reads / f"read1/{days[-1]}.{k}.parquet")
C.READ1, C.READ2, C.READ3, C.reject_months = days, days[:1], days[:2], lambda: [dt.date(2025, 9, 1)]
C.note(reads / "trial.json", {"passed": True, "judged_by": C.judged_by()}, [reads / "sites-of-receivers.parquet"])
(reads / "inputs.json").write_text(json.dumps({"queries": C.MADE_BY, "extract": sha, "sealed": "s"}))
for d in days:
    C.note(reads / f"read1/{d}.json", {}, [reads / f"read1/{d}.{k}.parquet" for k in C.PARTS])


def refused(name, f, why):
    try:
        f()
        check(name, "went through", why)
    except R.Refused as e:
        check(name, why in str(e), True)


refused("counting with reads missing", lambda: K.count(out, reads, extract, sha), "are missing, the first read2")
R2, R3, NONE = f"read2/{days[0]}", f"read3/{days[0]}", f"read3/{days[1]}"
C.put(pd.DataFrame(columns=[]).assign(day=str(days[1])), reads / f"{NONE}.parquet")      # a day with nothing, as it was saved: no columns but the day
C.put(pd.DataFrame([(107, "decoded", True, True, True, True, True, True, True, 90), (107, "decoded", True, True, True, True, False, False, False, 10), (107, "decoded", True, False, False, True, True, True, True, 5)], columns=["band", "state", "found", "extract_says_two", "same_count", "written", "no_sender", "stations", "squares", "n"]), reads / f"{R2}.parquet")
C.put(pd.DataFrame([(107, 12, 500, 0, 30, "2012-05-15"), (107, 12, 500, 2, 70, "2012-05-15")], columns=["band", "hour", "km_from", "others", "decodes", "day"]), reads / f"{R3}.parquet")
C.put(pd.DataFrame([("wsprdaemon_spots", "", T0, T0 + 86400 * 22, "observed", "observed")], columns=["feed", "substream", "start", "end", "state", "reason"]), reads / "read4/gaps.parquet")
C.put(pd.DataFrame([("silver_rejects", "RULE-1", "x", 107, 5, "2025-09")], columns=["source", "rule", "defect", "band", "n", "month"]), reads / "read4/rejects-2025-09.parquet")
for x in (R2, R3, NONE, "read4/gaps", "read4/rejects-2025-09"):
    C.note(reads / f"{x}.json", {})
refused("a note that vouches for no file", lambda: C.finished(reads), "are missing, the first read2")
for x in (R2, R3, NONE, "read4/gaps", "read4/rejects-2025-09"):
    C.note(reads / f"{x}.json", {}, [reads / f"{x}.parquet"])
shutil.copy(reads / f"{R2}.parquet", reads / "read2/backup.parquet")       # no note names it: never read
was = (out / "dc4/done.json").read_text()
(out / "dc4/done.json").write_text(was.replace(sha, "0" * 64))
refused("DC4 of another extract", lambda: K.count(out, reads, extract, sha), "no DC4 result here")
(out / "dc4/done.json").write_text(was)
K.count(out, reads, extract, sha)
c = C.duck().execute(f"SELECT sum(n)::BIGINT, sum(n) FILTER (reason = 1)::BIGINT FROM read_parquet('{out}/counts/*.trials.parquet')").fetchone()
check("every trial counted once; the lost day's at its receiver are unknown", c, (len(f), 2 * 360))
lr = tmp / "lr"
(lr / "rows").mkdir(parents=True)
(lr / "network.csv").write_text("day,band,segment,receivers,rx_squares,transmitters,cycles,decodes\n2025-09-20,107,main,1,1,1,1,50\n")
db = C.duck()
db.execute(f"COPY (SELECT TIMESTAMPTZ '2025-09-21 00:00:00+00' AS cycle, 107 AS band FROM range(10)) TO '{lr}/rows/2025-09.parquet' (FORMAT parquet)")
db.execute(f"COPY (SELECT TIMESTAMPTZ '2025-09-20 00:00:00+00' AS cycle, 150.0 AS sfi_observed) TO '{tmp}/solar.parquet' (FORMAT parquet)")
(lr / "solar").mkdir()
shutil.move(tmp / "solar.parquet", lr / "solar/a.parquet")
(lr / "rows.sha256").write_text(f"{manifest.sha256_file(lr / 'rows/2025-09.parquet')}  2025-09.parquet\n")
(lr / "files.sha256").write_text("".join(f"{manifest.sha256_file(lr / f)}  {f}\n" for f in ("network.csv", "rows.sha256", "solar/a.parquet")))
LR = manifest.sha256_file(lr / "files.sha256")
refused("another long record", lambda: K.frozen(lr, "0" * 64), "not the long record named")
net = (lr / "network.csv").read_text()
(lr / "network.csv").write_text(net + "x")
refused("a part of it changed", lambda: K.frozen(lr, LR), "isn't the one listed")
(lr / "network.csv").write_text(net)
one = out / "counts/2025-10.json"
kept = one.read_text()
one.unlink()
refused("a report with a month not counted", lambda: K.report(out, reads, lr, LR, extract, sha), "aren't counted, the first 2025-10")
one.write_text(kept.replace(sha, "0" * 64))
refused("a month counted from another extract", lambda: K.count(out, reads, extract, sha), "other inputs")
one.write_text(kept)
res = K.report(out, reads, lr, LR, extract, sha)
check("every question has an answer", sorted(k.split()[0] for k in res), sorted(["Q1", "rule", "Q2", "Q3", "Q4", "Q5", "Q6", "Q7", "Q8", "Q9", "Q10", "Q11"]))
check("rule W: 8 % missing, and all of the year's rows", (res["Q2 WsprDaemon decodes WSPRnet lacks"]["rule W: over 5 %"], res["Q2 WsprDaemon decodes WSPRnet lacks"]["to KI7MT: over a tenth of a band's year"]), ([("2025-09", 107), ("2025-10", 107)], [("2025", 107, 1.0)]))
check("who the two are", res["Q6 who the two are"]["of those passing DC5, share that would fail"], [{"band": 107, "state": "decoded", "trials": 100, "no_sender": 0.1, "stations": 0.1, "squares": 0.1, "squares, can't be told": 0}])
check("the extract's own decision is the base, the differences apart", res["Q6 who the two are"]["two by the same rule, where the extract says one"], 5)
q1 = defaultdict(int)
for x in res["Q1 WSPRnet decodes WsprDaemon lacks"]["by band and month"]:
    q1[x["band"]] += x["decodes"]
check("Q1 holds every band of an hour with trials", dict(q1), {105: 22 * 24 * 40, 107: 22 * 24 * 60 * 3})
q8 = defaultdict(int)
for x in res["Q8 decoder generation"]["trials by generation and outcome"]:
    q8[x["generation"]] += x["n"]
check("rule G: an hour with two generations or none known is unknown, whatever the trial says", dict(q8), {"unknown": 21 * (90 + 30) + 2160, "wd-3.1/wspr": 21 * (2160 - 90 - 30)})
check("and every receiver-hour with trials is counted", res["Q8 decoder generation"]["receiver-hours with trials, by generations known (2: two or more)"], [{"side": "wspr", "generations": 0, "receiver_hours": 21 + 72}, {"side": "wspr", "generations": 1, "receiver_hours": 21 * (72 - 3 - 1)}, {"side": "wspr", "generations": 2, "receiver_hours": 21 * 3}])
check("a day of the long record with nothing is named, not shown as 0", res["Q7 what the two-receiver rule leaves out"]["the long record, days with no sample"], [str(days[1])])
q3 = res["Q3 gaps and rejects"]
check("both records' empty hours are dated", (len(q3["Tier A"]["hours with nothing"]) > 0, q3["long record"]["hours with nothing"][-1]), (True, ("2025-09-21 01:00", "2025-11-16 00:00", "not in it")))
every = res["Q1 WSPRnet decodes WsprDaemon lacks"]["over every hour of the sites, trials there or not"]
check("and the loss over every hour stands beside it", [(x["band"], x["decodes"]) for x in every], [(105, 22 * 24 * 40), (107, 22 * 24 * 60 * 3)])
stay = res["rule L"]["lost decodes that stay, by band and year"]
check("the lost hours are out of what stays", stay, [{"year": "2025", "band": 107, "decodes": 3 * 24 * 22 * 60 - 24 * 60, "lost": 0, "share": 0.0}])
q9 = res["Q9 coverage"]["Tier A, trials"]
check("every band and flux range has its cell, the empty ones too", (len(q9), [x["n"] for x in q9 if x["band"] == 102 and x["flux_from"] == "120"], [(x["days_with_this_flux"], x["days_in_the_record"]) for x in q9 if x["band"] == 107 and x["flux_from"] == "120"]), (60, [0], [(1, 1)]))
json.loads((out / "report.json").read_text())

# ---- thin days ----
d = pd.DataFrame([(str(x.date()), 10, 720) for x in pd.date_range("2025-04-01", "2025-06-30")], columns=["day", "receivers", "cycles"])
d.loc[d.day.between("2025-05-10", "2025-05-12"), "receivers"] = 1
C.FIRST, C.LAST = dt.date(2025, 4, 1), dt.date(2025, 6, 30)
e = int(dt.datetime(2025, 5, 11, tzinfo=dt.timezone.utc).timestamp())
a, z = e - 86400 * 60, e + 86400 * 60
g = pd.DataFrame([("wsprdaemon_spots", a, e, "observed"), ("wsprdaemon_spots", e, e + 3600, "gap"), ("wsprdaemon_spots", e + 3600, z, "observed"), ("wsprdaemon_noise", a, z, "observed")], columns=["feed", "start", "end", "state"]).assign(substream="")
check("thin days, and what the register says of them", K.thin(d, g, first=dt.date(2025, 4, 1), last=dt.date(2025, 6, 30)), [("2025-05-10", "observed"), ("2025-05-11", "gap"), ("2025-05-12", "observed")])
check("a feed the register says nothing of isn't called observed", {x for _, x in K.thin(d, g[g.feed == "wsprdaemon_spots"], first=dt.date(2025, 4, 1), last=dt.date(2025, 6, 30))}, {"not in it"})
long = pd.DataFrame([(str(x.date()), 1 if 60 <= i < 91 else 80, 720) for i, x in enumerate(pd.date_range("2024-01-01", "2024-07-31"))], columns=["day", "receivers", "cycles"])
check("a month with one receiver of eighty is thin on every day of it", len(K.thin(long, g, first=dt.date(2024, 1, 1), last=dt.date(2024, 7, 31))), 31)
h0 = int(e) // 3600
day0 = dt.datetime.fromtimestamp(int(e), dt.timezone.utc).date()
mid = h0 - dt.datetime.fromtimestamp(int(e), dt.timezone.utc).hour
check("hours with nothing have their dates and the register's word", [(b, x) for _, b, x in K.empty_hours([h for h in range(mid, mid + 24) if h not in (h0, h0 + 1)], g, first=day0, last=day0)], [(K.utc(e + 3600), "gap"), (K.utc(e + 7200), "observed")])

shutil.rmtree(tmp)
print(f"\n{bad} failures" if bad else "\nall pass")
sys.exit(bool(bad))
