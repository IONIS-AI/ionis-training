"""M2, the receivers (V28 plan DC1 and DC4; first-run plan step 9; ionis-devel planning/V28-M2-RECEIVERS-PLAN.md).

Does a receiver's noise follow the daily cycle DC1 expects, at rural and at suburban sites, and does its SNR on its own paths move with it?
One month, October 2025, on 80 (main segment), 40 and 20 m, for receivers chosen by rule.

    run      three reads on the server, then the proof that October's part of the extract holds nothing sealed; writes the kept rows and places
    places   the registry and locator reads alone, for the receivers of the first run's noise file, which kept too few places
    select   the choice, by the ladder below, and the chosen receivers' signals from the extract; no server
    analyse  the curves, the judgements and October's distributions for the DC4 limits, from the kept rows alone

**Sealed stations and paths.** A sealed receiver's rows go as they arrive. The extract was built without sealed stations and paths; `run`
proves that again for what it takes from it, and stops if one is there. Nothing kept names a station: receivers are device numbers.

**Decided before any data was read:**
- Eligible, first rule: on each of the three bands, on 25 days or more, both noise levels in 648 or more of the 720 cycles and a WSPR-2 decode; exactly
  one locator reported all month, of 6 characters. It gave 2 suburban stations, and the run stopped before any level was looked at.
- The ladder, fixed then and before any further count: A, each band on its own; B, A with 20 days; C, B with 576 cycles. The first whose choice has 8 or
  more of each class on both 80 and 40 m is the rule; if none has, stop. Every rung's count is reported.
- Place: the settlement grid's land cells whose centres lie in that locator. Rural if 90 % or more are classes 11-13; suburban if 50 % or more
  are 21-30 and under 50 % are 30; otherwise not used.
- Chosen: 10 of each, in order of the SHA-256 of the device number, one per station group. The bands may rest on
  different receivers, so they aren't compared as if they were the same stations.
- Clock: the receiver's local apparent solar time, for noise and SNR alike.
- Noise curve: each solar hour's median, from 100 values or more, less the receiver's own month median. Swing: highest hour less lowest, and only
  where all 24 hours have a value: a missing hour could hold the peak. rms_level decides.
- SNR curve: decoded WSPR-2 SNR less transmit power, less the path's own month median; paths with 20 decodes in 6 or more hours. An hour is the
  median over paths of each path's median there, with 5 paths or more.
- Day to day: for one path in one solar hour, each day's mean SNR less the mean over its days, against the receiver's mean noise in the same
  days and hour likewise; 5 days or more. One least-squares slope per receiver and band; the band's is their median.
- Intervals are 95 %, by resampling receivers. Rural swing of 10 dB: confirmed if the interval of the median is wholly at or above 10,
  contradicted if wholly below, else unclear. Slope: confirmed if wholly below 0, contradicted if wholly above, else unclear.
- Suburban differs: the root-mean-square difference of the two classes' mean curves against 10,000 shuffles of the labels, Holm-corrected over
  80 and 40 m, at 5 %. Otherwise "not shown to differ". It takes the receivers with all 24 hours, 8 or more of each class, else "too few receivers",
  which still counts as one of the two bands.
- 20 m is reported and decides nothing.
"""

import datetime as dt
import hashlib
import json
import re
import resource
import struct
import zlib
from pathlib import Path

import duckdb
import numpy as np

from ionis_eval import splits
from ionis_eval.grouping import locator_centre
from ionis_extract import guard, manifest
from ionis_m1.midday import _CALL, equation_of_time_h

UTC = dt.timezone.utc


class Refused(ValueError):
    """This module's own stop. Its text holds counts, never a name or a locator."""


GRID_SHA256 = "d79244241fa828025eea66884a156d3adaeab1015645ab3168d90d66c07dd384"      # the file the plan names
FIRST, LAST = dt.date(2025, 10, 1), dt.date(2025, 11, 1)          # the day after the last
BANDS = {103: "80 m", 105: "40 m", 107: "20 m"}
DECIDING = (103, 105)
LIMITS = {"max_execution_time": 600, "max_memory_usage": 4_000_000_000, "max_threads": 8,
          "max_bytes_before_external_group_by": 1_000_000_000, "max_bytes_before_external_sort": 1_000_000_000}
ROW = np.dtype([("time", "<u4"), ("sign", "S64"), ("rx", "S64"), ("square", "S4"), ("band", "<i4"), ("eu", "u1"),
                ("rms", "<f4"), ("c2", "<f4"), ("ov", "<i8"), ("off", "u1")])
NOISE = np.dtype([("device", "<u4"), ("time", "<u4"), ("band", "<i4"), ("eu", "u1"), ("rms", "<f4"), ("c2", "<f4"), ("ov", "<i8"), ("off", "u1")])
TOO_LONG = b"\x01"                      # what a name over 64 characters arrives as: such a row is nobody's, whatever the registry holds
COLS = ("toUnixTimestamp(time), toFixedString(if(length(rx_sign) > 64, char(1), rx_sign), 64), toFixedString(if(length(rx_id) > 64, char(1), rx_id), 64), toFixedString(ifNull(toString(rx_grid), ''), 4), band,"
        " toUInt8(segment = 'eu'), toFloat32(ifNull(rms_level, nan)), toFloat32(ifNull(c2_level, nan)), ifNull(toInt64(ov), -1), toUInt8(off_grid)")
PER_HOUR = 100                                                    # noise values a solar hour needs to have a median
PER_CLASS, FEWEST = 10, 8
FIRST_RULE = ("first", False, 25, 648)                            # name, each band on its own, days, cycles of a day
LADDER = (("A", True, 25, 648), ("B", True, 20, 648), ("C", True, 20, 576))
NOISE_SHA256 = "7b27917b1379071bca577e17e7335c5754633ffec9a8fd56df9fbbba298cd4a7"     # the first run's noise file: usable receivers only
DRAWS, SHUFFLES, SEED = 10_000, 10_000, 28
RURAL, BUILT, CITY = (11, 12, 13), (21, 22, 23, 30), 30
_LOC6 = re.compile(r"[A-R]{2}[0-9]{2}[A-X]{2}")
KA9Q = "KA9Q"
OV_LOST = (dt.date(2025, 4, 7), dt.date(2026, 7, 9))              # RX888 overload counts reported as 0 (WsprDaemon 2f9cd3e, e4a3da5, 9334402)


# ---- rules used again when the limits are applied to the other months ----

def ov_unknown(ov, ka9q, day, positive_days, near=7):
    """Whether each overload count says nothing: missing (below 0), or 0 from an RX888 receiver while that fleet's count was stuck at 0, unless
    the same receiver counted some within `near` days. `day` and `positive_days` are days since 1970."""
    ov, ka9q, day = np.asarray(ov), np.asarray(ka9q, bool), np.asarray(day, "i8")
    lo, hi = ((d - dt.date(1970, 1, 1)).days for d in OV_LOST)
    p = np.sort(np.asarray(positive_days, "i8"))
    seen = np.searchsorted(p, day + near, side="right") > np.searchsorted(p, day - near, side="left")
    return (ov < 0) | ((ov == 0) & ka9q & (day >= lo) & (day <= hi) & ~seen)


def scheduled(cycles, decodes, decodes_24h, split, most=14 * 86400):
    """Whether WSPR-2 was being decoded on the band at each of one receiver's noise cycles there: a decode on that band before it and one after, at
    most 14 days apart, and `decodes_24h` (any band, within a day, the trial's own left out) above 0. The cycle's own decodes never count, or a
    heard signal would admit itself. No decode outside `split` (start, end) is used."""
    t = np.asarray(cycles, "i8")
    active = np.nan_to_num(np.asarray(decodes_24h, float), nan=0.0) > 0
    d = np.unique(np.asarray(decodes, "i8"))
    d = d[(d >= split[0]) & (d < split[1])]
    before, after = np.searchsorted(d, t, side="left") - 1, np.searchsorted(d, t, side="right")
    ok = (before >= 0) & (after < len(d))
    out = np.zeros(len(t), bool)
    out[ok] = d[after[ok]] - d[before[ok]] <= most
    return out & active


def runs(values):
    """How long the run of equal values each one belongs to is. A missing value is a run of one."""
    v = np.asarray(values, float)
    if not len(v):
        return np.zeros(0, "i8")
    start = np.r_[True, ~(v[1:] == v[:-1])]
    n = np.diff(np.r_[np.flatnonzero(start), len(v)])
    return np.repeat(n, n)


def repeated(values, run):
    """Which values belong to `run` or more equal ones in a row (a failed measurement is written as a constant)."""
    return runs(values) >= run


def flat_floor(level, spread, run):
    """Whether one day's levels are a flat floor: their 5th to 95th percentile spans under `spread` dB, or `run` or more in a row are equal."""
    v = np.asarray(level, float)
    ok = v[np.isfinite(v)]
    return bool(len(ok) and (np.subtract(*np.quantile(ok, (0.95, 0.05))) < spread or repeated(v, run).any()))


def diverged(rms, c2, typical, most, run):
    """Which cycles' two measures can't both be right: their difference is over `most` dB from the receiver's `typical` one, or either is a
    repeated constant. Without the second test a pair of constants would look like perfect agreement."""
    rms, c2 = np.asarray(rms, float), np.asarray(c2, float)
    return (np.abs(rms - c2 - typical) > most) | repeated(rms, run) | repeated(c2, run)


# ---- the settlement grid ----

class Grid:
    """The one-band, 16-bit, deflate-tiled GeoTIFF of settlement classes, by 30 arc-second cell."""

    def __init__(self, path):
        self.f = open(path, "rb")
        if self.f.read(4) != b"II*\0":
            raise Refused("not a little-endian TIFF")
        self.f.seek(struct.unpack("<I", self.f.read(4))[0])
        size, tags = {2: "c", 3: "H", 4: "I", 5: "II", 12: "d"}, {}
        for tag, kind, n, v in struct.iter_unpack("<HHI4s", self.f.read(struct.unpack("<H", self.f.read(2))[0] * 12)):
            want = struct.calcsize("<" + size[kind]) * n
            if want > 4:
                self.f.seek(struct.unpack("<I", v)[0])
                v = self.f.read(want)
            tags[tag] = struct.unpack("<" + size[kind] * n, v[:want])
        for tag, value in ((258, 16), (259, 8), (277, 1), (317, 1), (339, 2)):
            if tags[tag] != (value,):
                raise Refused(f"TIFF tag {tag} is {tags[tag]}, not {value}")
        self.w, self.h, self.tw, self.th = (tags[t][0] for t in (256, 257, 322, 323))
        self.at, self.n = tags[324], tags[325]
        (self.dx, self.dy, _), (_, _, _, self.x0, self.y0, _) = tags[33550], tags[33922]

    def cells(self, lon0, lon1, lat0, lat1):
        """The classes of the cells whose centres lie in the box; its low edges count, its high ones don't."""
        col = np.arange(max(0, int((lon0 - self.x0) / self.dx) - 1), min(self.w, int((lon1 - self.x0) / self.dx) + 2))
        row = np.arange(max(0, int((self.y0 - lat1) / self.dy) - 1), min(self.h, int((self.y0 - lat0) / self.dy) + 2))
        x, y = self.x0 + (col + 0.5) * self.dx, self.y0 - (row + 0.5) * self.dy
        col, row = col[(x >= lon0) & (x < lon1)], row[(y >= lat0) & (y < lat1)]
        out, tiles = [], {}
        for r in row:
            for c in col:
                k = int(r // self.th * -(-self.w // self.tw) + c // self.tw)
                if k not in tiles:
                    self.f.seek(self.at[k])
                    tiles[k] = np.frombuffer(zlib.decompress(self.f.read(self.n[k])), "<i2").reshape(self.th, self.tw)
                out.append(int(tiles[k][r % self.th, c % self.tw]))
        return out


def place(classes):
    """'rural', 'suburban', 'city', 'mixed' or 'no land' from the cells' classes (10 is water, -200 no data)."""
    land = [c for c in classes if c in RURAL or c in BUILT]
    if not land:
        return "no land"
    if sum(c in RURAL for c in land) >= 0.9 * len(land):
        return "rural"
    if 2 * sum(c == CITY for c in land) >= len(land):
        return "city"
    return "suburban" if 2 * sum(c in BUILT for c in land) >= len(land) else "mixed"


def locator_box(loc):
    lat, lon = locator_centre(loc)
    return lon - 2.5 / 60, lon + 2.5 / 60, lat - 1.25 / 60, lat + 1.25 / 60


# ---- reading: unfiltered rows stay in this process's memory ----

def _month(column):
    if dt.datetime.combine(LAST, dt.time(), UTC) > splits.SEALED_FROM:
        raise Refused(f"{LAST} is past the start of the sealed period")
    return f"{column} >= toDateTime('{FIRST} 00:00:00', 'UTC') AND {column} < toDateTime('{LAST} 00:00:00', 'UTC')"


def keep(rows, device, usable, lo, hi):
    """(rows of usable receivers by device number, counts of what was dropped). `device` maps (sign, receiver, square) to a number."""
    if len(rows) and not (rows["time"].min() >= lo and rows["time"].max() < hi):
        raise Refused("a row outside the days asked for")
    names, at = np.unique(rows[["sign", "rx", "square"]], return_inverse=True)
    ids = np.array([0 if TOO_LONG in (s, r) else device.get((s.decode(), r.decode(), q.decode()), 0) for s, r, q in names.tolist()], "i8")
    good = np.array([i in usable for i in ids.tolist()], bool)
    signs = {s for s, _, _ in device}
    known = np.array([s.decode() in signs for s, _, _ in names.tolist()], bool)
    ids, good, known = ids[at], good[at], known[at]
    out = np.zeros(int(good.sum()), NOISE)
    out["device"] = ids[good]
    for c in NOISE.names[1:]:
        out[c] = rows[c][good]
    return out, {"read": len(rows), "kept": len(out), "receiver_not_used": int(((ids > 0) & ~good).sum()),
                 "no_device_for_square": int(((ids == 0) & known).sum()), "unknown_receiver": int(((ids == 0) & ~known).sum())}


def fetch(client, device, usable, out):
    w = f"FROM wspr.wsprdaemon_noise_silver WHERE band IN ({', '.join(map(str, BANDS))}) AND {_month('time')}"
    lo, hi = (int(dt.datetime.combine(d, dt.time(), UTC).timestamp()) for d in (FIRST, LAST))
    clear()
    client.before("the noise month", out)
    expected = client.query(f"SELECT count() {w}").result_rows[0][0]
    kept, total, left = [], {}, b""
    clear()
    s = client.raw_stream(f"SELECT {COLS} {w}", fmt="RowBinary")
    try:
        while True:
            more = s.read(ROW.itemsize << 19)
            data = left + more
            n = len(data) // ROW.itemsize * ROW.itemsize
            left = data[n:]
            if n:
                rows, c = keep(np.frombuffer(data[:n], ROW), device, usable, lo, hi)
                kept.append(rows)
                total = {k: total.get(k, 0) + v for k, v in c.items()}
            if not more:
                break
    finally:
        s.close()
    if left or total.get("read", 0) != expected:
        raise Refused(f"the noise month: {total.get('read', 0)} whole rows arrived, {expected} expected")
    return np.concatenate(kept), total


def one_locator(rows):
    """{(site name, receiver): its locator} where the month holds exactly one, of 6 characters. `rows`: (site, receiver, locator)."""
    seen = {}
    for site, rx, loc in rows:
        if loc and loc.strip():             # none given says nothing about where it is
            seen.setdefault((site, rx), set()).add(loc.strip().upper())
    return {k: next(iter(v)) for k, v in seen.items() if len(v) == 1 and _LOC6.fullmatch(next(iter(v)))}


def month_files(root, expected):
    """October's files, each proved against the extract's own manifest."""
    m = json.loads((Path(root) / manifest.MANIFEST).read_bytes())
    digest = hashlib.sha256(manifest.canonical(m)).hexdigest()
    if digest != expected:
        raise Refused(f"this extract is {digest}, not {expected}")
    out = []
    for i in range((LAST - FIRST).days):
        d = FIRST + dt.timedelta(days=i)
        f = [f for f in m["files"] if f["path"].endswith(f"/{d}.parquet")]
        if len(f) != 1 or manifest.sha256_file(Path(root) / f[0]["path"]) != f[0]["sha256"]:
            raise Refused(f"{d}: not the file the manifest records")
        out.append(str(Path(root) / f[0]["path"]))
    return out


def extract_db(files):
    db = duckdb.connect()
    db.execute("SET temp_directory = ''; SET memory_limit = '24GB'; SET TimeZone = 'UTC'")
    db.execute(f"CREATE VIEW x AS SELECT * FROM read_parquet({files!r}) WHERE band IN ({', '.join(map(str, BANDS))}) AND segment = 'main'")
    return db


# ---- choosing ----

def day_counts(noise):
    """{(device, band): {day since 1970: the cycles with both levels}}, main segment."""
    r = noise[(noise["eu"] == 0) & np.isfinite(noise["rms"]) & np.isfinite(noise["c2"])]
    k = np.unique(np.stack([r["device"].astype("i8"), r["band"].astype("i8"), r["time"].astype("i8") // 120], 1), axis=0)
    days, n = np.unique(np.stack([k[:, 0], k[:, 1], k[:, 2] // 720], 1), axis=0, return_counts=True)
    out = {}
    for (d, b, day), c in zip(days.tolist(), n.tolist()):
        out.setdefault((d, b), {})[day] = c
    return out


def eligible(counts, decodes, located, bands, days, cycles):
    """The devices with, on every one of `bands`, `days` days of `cycles` noise cycles and a WSPR-2 decode. `counts` is day_counts', `decodes`
    a set of (device, band, day since 1970), `located` the devices with one 6-character locator."""
    good = lambda d, b: sum(n >= cycles and (d, b, day) in decodes for day, n in counts.get((d, b), {}).items())
    return {d for d in located if all(good(d, b) >= days for b in bands)}


def choose(devices, where, group):
    """{class: [device, ...]}: up to 10 each by the hash of the device number, one per station group."""
    out = {"rural": [], "suburban": []}
    used = set()
    for d in sorted(devices, key=lambda d: hashlib.sha256(str(d).encode()).hexdigest()):
        c = where[d]
        if c in out and len(out[c]) < PER_CLASS and group[d] not in used:
            out[c].append(d)
            used.add(group[d])
    return out


def climb(counts, decodes, where, group):
    """(the rung used or None, {band: {class: [device, ...]}}, every rung's counts). The first rule is counted beside the ladder, never used."""
    report, used, chosen = {}, None, None
    for name, alone, days, cycles in (FIRST_RULE, *LADDER):
        got = {b: choose(eligible(counts, decodes, where, [b] if alone else list(BANDS), days, cycles), where, group) for b in BANDS}
        report[name] = {"each_band_alone": alone, "days": days, "cycles": cycles, "chosen": {BANDS[b]: {c: len(v) for c, v in x.items()} for b, x in got.items()}}
        if used is None and alone and all(len(v) >= FEWEST for b in DECIDING for v in got[b].values()):
            used, chosen = name, got
    return used, chosen, report


def forget(spec):
    """Delete the sealed list's copy and everything beside it with its name."""
    for p in Path(spec).parent.glob(Path(spec).name + "*"):
        p.unlink()


def clear(now=None):
    """Refuse to start a read that would run into minutes 15 to 25 of the hour, which other work on the server uses."""
    m = (now or dt.datetime.now(UTC)).minute
    if 10 <= m <= 25:
        raise Refused(f"minute {m}: no read starts from minute 10 to 25 of the hour")


def run(client, spec, grid_path, extract, extract_sha, out):
    """The reads, the proof and the choice. The sealed copy is deleted however this ends."""
    try:
        return _run(client, spec, grid_path, extract, extract_sha, out)
    finally:
        forget(spec)


def _run(client, spec, grid_path, extract, extract_sha, out):
    from ionis_extract import exclusion
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    guard.required(client)
    if manifest.sha256_file(grid_path) != GRID_SHA256:
        raise Refused("not the settlement grid the plan names")
    files = month_files(extract, extract_sha)
    out, report = Path(out), {}
    out.mkdir(mode=0o700)
    sites, group, calls, square = registry(client, out)
    s = exclusion.Sealed(str(spec), group, calls, 28)
    forget(spec)
    print(f"registry: {len(sites):,} sites; sealed copy deleted", flush=True)
    listed = devices(client)
    device = {(sign, rx, square[site]): int(d) for d, site, sign, rx in listed}
    if len(device) != len(listed) or 0 in device.values():
        raise Refused("two devices share a name and square, or one is numbered 0")
    sealed = {int(d) for d, site, sign, _ in listed if s.call(sign) or s.call(calls[site])}
    unreadable = {int(d) for d, _, sign, _ in listed if not _CALL.fullmatch(sign.encode())} - sealed
    usable = {int(d) for d, *_ in listed} - sealed - unreadable
    report["receivers"] = {"registry_version": 2, "sites": len(sites), "devices": len(listed), "sealed": len(sealed), "unreadable_name": len(unreadable)}
    report["sealed"] = {"spec_sha256": s.checksum, "decides_by_sha256": s.fingerprint()}

    at = locators(client, device, usable, out)
    report["receivers"]["one_6_character_locator"] = len(at)
    noise, report["noise"] = fetch(client, device, usable, out)
    client.close()
    print(report, flush=True)

    db = extract_db(files)
    report["extract"] = {"sha256": extract_sha, **prove(db, s, calls, sealed, set(device.values()))}
    db.close()
    np.save(out / "noise.npy", noise)
    heard = set(np.unique(noise["device"]).tolist())                               # usable receivers with a noise row, as `places` takes them
    keep_places(out, {d: loc for d, loc in at.items() if d in heard}, Grid(grid_path), {int(d): group[site] for d, site, *_ in listed if int(d) in heard},
                {int(d) for d, _, _, rx in listed if rx.startswith(KA9Q) and int(d) in heard})
    (out / "reads.json").write_text(json.dumps(report, indent=1))
    print(report["extract"], flush=True)


def registry(client, out):
    """(sites, {site: group}, {site: callsign}, {site: square}) of registry version 2."""
    from ionis_eval import grouping
    from ionis_extract import sealed_coverage
    clear()
    client.before("the registry", out)
    rows = client.query(sealed_coverage.SITES, parameters={"version": 2}).result_rows
    sites = [{"site_id": int(r[0]), "callsign": r[1], "square": r[2], "locators": list(r[3] or []), "status": r[4]} for r in rows]
    return sites, grouping.build_groups(sites)["group"], {s["site_id"]: s["callsign"] for s in sites}, {s["site_id"]: s["square"] for s in sites}


def devices(client):
    clear()
    return client.query("SELECT device_id, site_id, rx_sign, rx_id FROM station.device WHERE registry_version = {version:UInt32}", parameters={"version": 2}).result_rows


def locators(client, device, usable, out):
    """{device: its one 6-character locator} of the usable ones; every other row is dropped here."""
    clear()
    client.before("the locators", out)
    got = one_locator(client.query(f"SELECT site, receiver, rx_loc FROM wspr.wsprdaemon_noise WHERE {_month('time')} GROUP BY site, receiver, rx_loc").result_rows)
    return {device[sign, rx, loc[:4]]: loc for (sign, rx), loc in got.items() if device.get((sign, rx, loc[:4])) in usable}


def keep_places(out, at, grid, group, ka9q):
    """Write what every later step needs of the usable receivers: class, station group and longitude where there is one locator, and which are RX888s."""
    number = {g: i for i, g in enumerate(sorted({group[d] for d in at}))}          # a group's name is a callsign: kept as a number
    where = {d: place(grid.cells(*locator_box(loc))) for d, loc in at.items()}
    (out / "places.json").write_text(json.dumps({"where": where, "group": {d: number[group[d]] for d in at}, "longitude": {d: locator_centre(loc)[1] for d, loc in at.items()}, "ka9q": sorted(ka9q)}))
    print("receivers with a place", len(at), "station groups", len(number), "RX888", len(ka9q), flush=True)


def places(client, grid_path, out):
    """The registry and locator reads again, for the receivers in the first run's noise file. That file holds none that is sealed, so a receiver in it
    is usable and any other is dropped before anything is counted, printed or written."""
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    guard.required(client)
    out = Path(out)
    if manifest.sha256_file(grid_path) != GRID_SHA256:
        raise Refused("not the settlement grid the plan names")
    if manifest.sha256_file(out / "noise.npy") != NOISE_SHA256:
        raise Refused("not the noise file of the first run")
    if (out / "places.json").exists():
        raise Refused("the places are already there")
    usable = set(np.unique(np.load(out / "noise.npy")["device"]).tolist())
    _, group, _, square = registry(client, out)
    listed = [r for r in devices(client) if int(r[0]) in usable]
    device = {(sign, rx, square[site]): int(d) for d, site, sign, rx in listed}
    if len(device) != len(usable):
        raise Refused(f"{len(usable)} receivers in the noise file, {len(device)} of them in the registry")
    at = locators(client, device, usable, out)
    client.close()
    keep_places(out, at, Grid(grid_path), {int(d): group[site] for d, site, *_ in listed}, {int(d) for d, _, _, rx in listed if rx.startswith(KA9Q)})


def prove(db, s, calls, sealed, listed):
    """That no sealed receiver, transmitter or path is in these days and bands of the extract, and that every one could be checked; what was looked at."""
    receivers, codes = ({r[0] for r in db.execute(f"SELECT DISTINCT {c} FROM x").fetchall()} for c in ("rx_device", "tx_code"))
    pairs = db.execute("SELECT DISTINCT tx_grid, rx_grid FROM x").fetchall()
    square = re.compile(r"[A-R]{2}[0-9]{2}")
    unknown = sum(d not in listed for d in receivers) + sum(c not in calls for c in codes) + sum(not (a and b and square.fullmatch(a) and square.fullmatch(b)) for a, b in pairs)
    if unknown:
        raise Refused(f"{unknown} receivers, transmitters or pairs of squares in the extract can't be checked")
    found = len(receivers & sealed) + sum(bool(s.call(calls[c])) for c in codes) + sum(splits_code(a, b) in s.blocks for a, b in pairs)
    if found:
        raise Refused(f"the extract holds {found} sealed receivers, transmitters or paths")
    return {"receivers": len(receivers), "transmitters": len(codes), "pairs_of_squares": len(pairs), "sealed_found": 0, "unchecked": 0}


def splits_code(a, b):
    from ionis_extract.exclusion import block_code
    return block_code(*splits.unit_key("path", splits.path_block(a, b)))


def select(out, db):
    """Choose the receivers from what was kept, by the ladder, and take their decoded signals from the extract. No server, no sealed list."""
    e = json.loads((out / "places.json").read_text())
    decodes = {tuple(map(int, r)) for r in db.execute("SELECT DISTINCT rx_device, band, epoch(cycle)::BIGINT // 86400 FROM x WHERE state = 'decoded' AND mode = 'WSPR-2'").fetchall()}
    by_device = lambda name: {int(d): v for d, v in e[name].items()}
    used, chosen, ladder = climb(day_counts(np.load(out / "noise.npy")), decodes, by_device("where"), by_device("group"))
    (out / "ladder.json").write_text(json.dumps({"used": used, "rungs": ladder}, indent=1))
    print("ladder", json.dumps(ladder), "used", used, flush=True)
    if used is None:
        raise Refused(f"rung D: no rung has {FEWEST} stations of each class on both bands")
    every = sorted({d for x in chosen.values() for v in x.values() for d in v})
    ids = ", ".join(map(str, every))
    db.execute(f"CREATE TEMP TABLE got AS SELECT rx_device AS device, band, epoch(cycle)::BIGINT AS time, tx_code, ifNull(tx_grid, '') AS g, snr::DOUBLE - tx_power_dbm AS snr"
               f" FROM x WHERE state = 'decoded' AND mode = 'WSPR-2' AND rx_device IN ({ids}) AND snr IS NOT NULL AND tx_power_dbm IS NOT NULL")
    got = db.execute("SELECT device, band, time, dense_rank() OVER (ORDER BY tx_code, g) AS path, snr FROM got ORDER BY device, band, time, path, snr").fetchnumpy()
    kept = np.zeros(len(got["time"]), [("device", "<u4"), ("band", "<i4"), ("time", "<i8"), ("path", "<i8"), ("snr", "<f8")])
    for c in kept.dtype.names:
        kept[c] = np.asarray(got[c])
    np.save(out / "snr.npy", kept)
    dtq = db.execute("SELECT band, quantile_cont(m, [0.001, 0.01, 0.05, 0.5, 0.95, 0.99, 0.999]), count(*), count(*) FILTER (m IS NULL), avg((abs(m) > 1)::INT)"
                     " FROM (SELECT band, rx_device, cycle, any_value(dt_recent_median) AS m FROM x GROUP BY ALL) GROUP BY band ORDER BY band").fetchall()
    (out / "chosen.json").write_text(json.dumps({
        "rung": used, "chosen": chosen, "longitude": {d: e["longitude"][str(d)] for d in every}, "ka9q": e["ka9q"], "decodes": len(kept),
        "dt_recent_median": {BANDS[b]: {"quantiles_0.1_1_5_50_95_99_99.9": q, "receiver_cycles": n, "missing": k, "share_beyond_1_s": f} for b, q, n, k, f in dtq}}))
    print("chosen on any band", len(every), "decodes", len(kept), flush=True)


# ---- measuring ----

def solar(time, lon):
    """(solar day, solar hour as a whole number) of 2-minute cycles, at the cycle's middle, by apparent solar time at `lon`."""
    t = np.asarray(time, "i8")
    day = t // 86400
    first = int(day.min()) if len(day) else 0
    eot = np.array([equation_of_time_h(dt.date(1970, 1, 1) + dt.timedelta(days=first + i)) for i in range(int(day.max()) - first + 1 if len(day) else 0)])
    h = (t + 60) / 3600 + lon / 15 + (eot[day - first] if len(day) else 0)
    return np.floor(h / 24).astype("i8"), np.floor(h % 24).astype("i8") % 24


def noise_curve(time, level, lon):
    """24 hourly medians less the month's median; an hour with under PER_HOUR values is nan."""
    ok = np.isfinite(level)
    _, h = solar(time[ok], lon)
    v = level[ok].astype(float)
    return np.array([np.median(v[h == i]) if (h == i).sum() >= PER_HOUR else np.nan for i in range(24)]) - (np.median(v) if len(v) else np.nan)


def _by(keys):
    """Row order and the starts of its groups, for equal rows of `keys`."""
    order = np.lexsort(keys[::-1])
    new = np.zeros(len(order), bool)
    new[:1] = True
    for k in keys:
        s = k[order]
        new[1:] |= s[1:] != s[:-1]
    return order, np.flatnonzero(new)


def _medians(keys, v):
    order, at = _by(keys)
    parts = np.split(v[order], at[1:]) if len(at) else []
    return [k[order][at] for k in keys], np.array([np.median(p) for p in parts]), np.array([len(p) for p in parts], "i8")


def snr_curve(time, path, snr, lon, least=20, hours=6, paths=5):
    _, h = solar(time, lon)
    (p, hh), m, n = _medians([path, h], snr)
    (pp,), mid, total = _medians([path], snr)
    good = {int(q) for q, t in zip(pp, total) if t >= least and (p == q).sum() >= hours}
    centre = dict(zip(pp.tolist(), mid.tolist()))
    use = np.array([int(q) in good for q in p], bool)
    d = m - np.array([centre[int(q)] for q in p]) if len(p) else m
    return np.array([np.median(d[use & (hh == i)]) if (use & (hh == i)).sum() >= paths else np.nan for i in range(24)]), len(good)


def slope(time, path, snr, noise_time, noise, lon, days=5):
    """The least-squares slope of SNR on noise from day to day, inside each path and solar hour; and how many (path, hour, day) it rests on."""
    ok = np.isfinite(noise)
    nd, nh = solar(noise_time[ok], lon)
    key, i = np.unique(nd * 24 + nh, return_inverse=True)
    level = np.bincount(i, noise[ok].astype(float)) / np.bincount(i)
    d, h = solar(time, lon)
    cell, j = np.unique(np.stack([path, h, d], 1), axis=0, return_inverse=True)
    j = j.ravel()
    y = np.bincount(j, snr) / np.bincount(j)
    k = cell[:, 2] * 24 + cell[:, 1]
    at = np.minimum(np.searchsorted(key, k), len(key) - 1)
    have = key[at] == k
    cell, y, x = cell[have], y[have], level[at][have]
    _, g = np.unique(cell[:, :2], axis=0, return_inverse=True)
    g = g.ravel()
    n = np.bincount(g)
    x, y = x - (np.bincount(g, x) / n)[g], y - (np.bincount(g, y) / n)[g]
    use = n[g] >= days
    sxx = float((x[use] ** 2).sum())
    return (float((x[use] * y[use]).sum() / sxx) if sxx > 0 else float("nan")), int(use.sum())


def swing(curve, hours=24):
    """Highest hour less lowest, or nan when under `hours` hours have a value: a missing one could hold the peak."""
    c = curve[np.isfinite(curve)]
    return float(c.max() - c.min()) if len(c) >= hours else float("nan")


def median_interval(values):
    v = np.array([x for x in values if np.isfinite(x)])
    if len(v) < FEWEST:
        return None
    draws = np.median(v[np.random.default_rng(SEED).integers(0, len(v), (DRAWS, len(v)))], 1)
    return float(np.median(v)), float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def verdict(interval, limit, confirmed_above):
    """Confirmed, contradicted or unclear: where the whole interval lies. At the limit itself counts as above it."""
    if interval is None:
        return "too few receivers"
    _, lo, hi = interval
    above, below = lo >= limit, hi < limit
    return "confirmed" if (above if confirmed_above else below) else "contradicted" if (below if confirmed_above else lo > limit) else "unclear"


def labels_differ(rural, suburban):
    """The p-value of the difference of the two classes' mean curves, by shuffling which receiver is which."""
    x, n = np.concatenate([rural, suburban]), len(rural)
    stat = lambda a, b: np.sqrt(((a - b) ** 2).mean(-1))
    seen, rng, more = stat(x[:n].mean(0), x[n:].mean(0)), np.random.default_rng(SEED), 0
    for _ in range(SHUFFLES):
        p = rng.permutation(len(x))
        more += stat(x[p[:n]].mean(0), x[p[n:]].mean(0)) >= seen - 1e-12
    return float(seen), (1 + more) / (1 + SHUFFLES)


def holm(p, level=0.05):
    """{name: whether it holds} for the p-values, corrected for how many there are."""
    out, going = {}, True
    for i, (k, v) in enumerate(sorted(p.items(), key=lambda kv: kv[1])):
        going = going and v <= level / (len(p) - i)
        out[k] = going
    return out


def distributions(noise, ka9q):
    """What October holds for each DC4 check, over every usable receiver, by band: the limits are proposed from this, by a person."""
    out, Q = {}, (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)
    q = lambda v: [round(float(x), 3) for x in np.nanquantile(v, Q)] if len(v) and np.isfinite(v).any() else None
    n = noise[(noise["eu"] == 0) & (noise["off"] == 0)]
    n = n[np.lexsort((n["time"], n["device"], n["band"]))]
    for b, name in BANDS.items():
        r = n[n["band"] == b]
        spread, longest, common, gap, stuck, edge = [], {"rms": [], "c2": []}, {"rms": [], "c2": []}, [], [], np.flatnonzero(np.diff(r["device"].astype("i8") * 100_000 + r["time"] // 86400)) + 1
        middle = {int(d): float(np.nanmedian(g)) for d in np.unique(r["device"]) if np.isfinite(g := (r["rms"] - r["c2"])[r["device"] == d]).any()}
        for part in np.split(r, edge) if len(r) else []:
            if len(part) < 360:
                continue
            v = part["rms"][np.isfinite(part["rms"])]
            spread.append(np.subtract(*np.quantile(v, (0.95, 0.05))) if len(v) else np.nan)
            for c in longest:
                longest[c].append(int(runs(part[c]).max()))
                v = part[c][np.isfinite(part[c])]
                common[c].append(np.unique(v, return_counts=True)[1].max() / len(v) if len(v) else np.nan)
            stuck.append(repeated(part["rms"], 30) | repeated(part["c2"], 30))
            gap.append(np.abs(part["rms"] - part["c2"] - middle.get(int(part["device"][0]), np.nan)))
        rx = np.isin(r["device"], list(ka9q))
        o = lambda m: {"cycles": int(m.sum()), "missing": int((r["ov"][m] < 0).sum()), "above_0": int((r["ov"][m] > 0).sum())}
        out[name] = {"quantiles": Q, "receiver_days": len(spread), "rms_5_to_95_spread_db": q(np.array(spread)),
                     "longest_run_of_one_value": {c: q(np.array(v, float)) for c, v in longest.items()},
                     "share_of_the_commonest_value": {c: q(np.array(v)) for c, v in common.items()},
                     "rms_less_c2_from_its_own_median_db": q(np.concatenate(gap)) if gap else None,
                     "cycles_in_a_run_of_30_or_more_equal_values": int(np.concatenate(stuck).sum()) if stuck else 0, "cycles_looked_at": sum(map(len, stuck)),
                     "overload_other_receivers": o(~rx), "overload_ka9q": o(rx), "ka9q_receivers": len(np.unique(r["device"][rx]))}
    return out


def analyse(out):
    out = Path(out)
    noise, snr, c = np.load(out / "noise.npy"), np.load(out / "snr.npy"), json.loads((out / "chosen.json").read_text())
    clean = lambda v: [round(float(x), 3) if np.isfinite(x) else None for x in v]
    num = lambda x: round(float(x), 4) if np.isfinite(x) else None
    result = {"decided": re.sub(r"\s+", " ", __doc__.split("**Decided before any data was read:**")[1]).strip(), "month": str(FIRST)[:7], "ladder": json.loads((out / "ladder.json").read_text()), "bands": {}}
    on = {b: {d for v in c["chosen"][str(b)].values() for d in v} for b in BANDS}
    result["receivers_on_both_80_and_40_m"] = len(on[103] & on[105])
    p = {m: {} for m in ("rms", "c2")}
    for b, name in BANDS.items():
        per, curves = [], {m: {"rural": [], "suburban": []} for m in p}
        exact = {m: {"rural": [], "suburban": [], "slope": []} for m in p}                   # judged unrounded
        for cls, ids in c["chosen"][str(b)].items():
            for d in ids:
                n = noise[(noise["device"] == d) & (noise["band"] == b) & (noise["eu"] == 0)]
                s = snr[(snr["device"] == d) & (snr["band"] == b)]
                lon, row = c["longitude"][str(d)], {"device": d, "class": cls}
                for m in p:
                    curve = noise_curve(n["time"], n[m], lon)
                    curves[m][cls].append(curve)
                    k, cells = slope(s["time"], s["path"], s["snr"], n["time"], n[m], lon)
                    exact[m][cls].append(swing(curve))
                    exact[m]["slope"].append(k)
                    row[m] = {"curve_db": clean(curve), "swing_db": num(swing(curve)), "slope": num(k), "slope_cells": cells}
                x, paths = snr_curve(s["time"], s["path"], s["snr"], lon)
                both = np.isfinite(x) & np.isfinite(curves["rms"][cls][-1])
                row["snr"] = {"curve_db": clean(x), "swing_db": num(swing(x, 18)), "paths": paths, "decodes": len(s),
                              "correlation_with_rms": num(np.corrcoef(x[both], curves["rms"][cls][-1][both])[0, 1]) if both.sum() >= 18 else None}
                per.append(row)
        band = {"decides": b in DECIDING, "receivers": per}
        for m in p:
            a, z = (np.array([v for v in curves[m][k] if np.isfinite(v).all()]) for k in ("rural", "suburban"))
            rural, sub, k = (median_interval(exact[m][w]) for w in ("rural", "suburban", "slope"))
            tested = min(len(a), len(z)) >= FEWEST
            diff, p[m][b] = labels_differ(a, z) if tested else (float("nan"), None)
            band[m] = {"rural_swing_median_and_interval_db": rural, "rural_swing_10_db": verdict(rural, 10, True), "suburban_swing_median_and_interval_db": sub,
                       "class_curves_rms_difference_db": num(diff), "class_labels_p": p[m][b], "receivers_with_all_hours": [len(a), len(z)],
                       "slope_median_and_interval": k, "slope_below_0": verdict(k, 0, False)}
        result["bands"][name] = band
    for m in p:
        for b, held in holm({b: 1.0 if p[m][b] is None else p[m][b] for b in DECIDING}).items():
            result["bands"][BANDS[b]][m]["suburban_differs"] = "too few receivers" if p[m][b] is None else "confirmed" if held else "not shown to differ"
    result["dt_recent_median"] = c["dt_recent_median"]
    result["dc4_distributions"] = distributions(noise, set(c["ka9q"]))
    (out / "result.json").write_text(json.dumps(result, indent=1))
    for name, band in result["bands"].items():
        print(name, json.dumps({m: {k: v for k, v in band[m].items()} for m in p}), flush=True)
    return result


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("step", choices=["run", "places", "select", "analyse"])
    p.add_argument("out")
    for a in ("--sealed", "--host", "--end", "--grid", "--extract", "--extract-sha256"):
        p.add_argument(a)
    a = p.parse_args(argv)
    if a.step == "analyse":
        return analyse(a.out)
    try:
        if a.step == "select":
            proved = json.loads((Path(a.out) / "reads.json").read_text())["extract"]["sha256"]
            if a.extract_sha256 != proved:
                raise Refused("not the extract `run` proved holds nothing sealed")
            return select(Path(a.out), extract_db(month_files(a.extract, proved)))
        import clickhouse_connect
        c = guard.Guard(clickhouse_connect.get_client(host=a.host, port=8123, send_receive_timeout=660), "v28-step9",
                        dt.datetime.fromisoformat(a.end), LIMITS, Path(f"{a.out}.STOP"), local_disk_floor=100 * guard.GIB)
        if a.step == "places":
            places(c, a.grid, a.out)
        else:
            run(c, a.sealed, a.grid, a.extract, a.extract_sha256, a.out)
    except Exception as e:
        raise SystemExit(told(e)) from None
    finally:
        if a.sealed:
            forget(a.sealed)


def told(e):
    """What may be said of a failure: our own stops whole; of any other only its kind, the server's error number and where, for its text could name a station."""
    import traceback
    if isinstance(e, (Refused, guard.Stopped)):
        return f"STOPPED: {e}"
    code = re.search(r"(?:Code: |error code )(\d+)", str(e))
    at = " < ".join(f"{Path(f.filename).name}:{f.lineno}" for f in reversed(traceback.extract_tb(e.__traceback__)[-6:]))
    return f"FAILED: {type(e).__name__}{f', server error {code[1]}' if code else ''}, at {at}"


if __name__ == "__main__":
    main()
