"""Step 10's first look: could any transmitter have a groundwave witness at all? October 2025, before the month's fine locations are read.

A pair that passes the plan's 98 % rule has a minute of the hour that is in one half's pattern (90 % or more of its hours) and averages 98 % or more in the other half, so
that minute was decoded in 698 or more of the month's 744 hours. This look keeps every transmitter, receiver, band and even minute with 670 hours (90 %) or more, so it can't lose
a pair that would pass. What it gives is **an upper bound, never a count of transmitters that pass**; empty means the count is zero, and a run that fails means nothing.

- One query a source, each source on its own: a witness is one receiver at one place in one source, so a line is one transmitter and square, receiver and square, band and minute. Inside the
  query, a minute in which nobody decoded the transmitter for enough hours is set aside first, which is only a saving: no line of it could reach the number. That inner count sees every row,
  sealed ones too, and decides nothing a line's own count doesn't.
- WSPRnet was read at 598 hours, 72 fewer than it needed: we took wspr.silver's RULE-12 to mean a receiver's square was wrong on 29 to 31 October 2025, and only its last two characters were. That lets more in, never less; the count at 670 is given beside it.
- **Sealed stations and paths** go as the lines arrive, before anything is added up.
- A line whose names can't be read can't be checked against the sealed list. It isn't kept, but it is counted, and the bound includes it.
- Then a station's own receivers go, and lines whose squares can't be within 50 km. WSPRnet's placeholder names (N0CALL and the like, RULE-15) aren't a station and are never read.
- The registry's locators are read once, only to group names for the sealed list, as in every step.
- Beside it: WSPR-2 rows in each hour of the month in each source, as a count of the feed, sealed rows included. An hour with none, or under half the usual, is listed.

Names stay in the private folder (`pairs.json`); `look.json` holds counts only.

    python -m ionis_m2.transmitters look OUT --sealed SPEC --host HOST --end TIME
"""

import datetime as dt
import json
import math
import resource
import re
import statistics
import time
from pathlib import Path

from ionis_extract import guard

from . import receivers as R
from .receivers import Refused

FIRST, LAST = dt.date(2025, 10, 1), dt.date(2025, 11, 1)          # the day after the last
HOURS = 744
FAR_KM = 50
LIMITS = {"max_execution_time": 600, "max_memory_usage": 8_000_000_000, "max_threads": 8, "max_bytes_before_external_group_by": 2_000_000_000,
          "max_bytes_before_external_sort": 2_000_000_000}
LINES = {"max_result_rows": 1_000_000}                            # the lines a source may return; the registry's 3.8 million sites are read under LIMITS alone
LONGEST = dt.timedelta(hours=1)
SOURCES = {        # table: time, the receiver's name, its second name, what may be a receiver, the hours a line needs
    "wspr.silver": ("timestamp", "rx_call", "''", "NOT placeholder_receiver", 670 - 72),
    "wspr.wsprdaemon_silver": ("time", "rx_sign", "rx_id", "1", 670),
}


def _where(t):
    return f"{t} >= toDateTime('{FIRST} 00:00:00', 'UTC') AND {t} < toDateTime('{LAST} 00:00:00', 'UTC') AND mode = 'WSPR-2' AND toMinute({t}, 'UTC') % 2 = 0"


def _hours(t):
    """How many different hours of the month a group's rows fall in: one bit an hour, so a group's memory is fixed."""
    h = f"toUInt32(intDiv(toUnixTimestamp({t}) - {int(dt.datetime.combine(FIRST, dt.time(), dt.timezone.utc).timestamp())}, 3600))"
    return "(" + " + ".join(f"bitCount(groupBitOr(if(intDiv({h}, 64) = {w}, bitShiftLeft(toUInt64(1), {h} % 64), toUInt64(0))))" for w in range(math.ceil(HOURS / 64))) + ")"


def pairs_sql(table, need=None):
    t, rx, rx2, who, first = SOURCES[table]
    need = need or first
    key = f"toString(tx_call) AS tx, band, toMinute({t}, 'UTC') AS minute"
    return (f"WITH heard AS (SELECT {key} FROM {table} WHERE {_where(t)} AND {who} GROUP BY tx, band, minute HAVING {_hours(t)} >= {need})"
            f" SELECT {key}, toString({rx}) AS rx, toString({rx2}) AS rx2, toString(tx_grid) AS tx_square, toString(rx_grid) AS rx_square, {_hours(t)} AS hours"
            f" FROM {table} WHERE {_where(t)} AND {who} AND (toString(tx_call), band, toMinute({t}, 'UTC')) IN (SELECT tx, band, minute FROM heard)"
            f" GROUP BY tx, band, minute, rx, rx2, tx_square, rx_square HAVING hours >= {need}")


def feed_sql(table):
    t = SOURCES[table][0]
    return f"SELECT toUnixTimestamp(toStartOfHour({t}, 'UTC')) AS hour, count() FROM {table} WHERE {_where(t)} GROUP BY hour ORDER BY hour"


def nearest_km(a, b):
    """A distance no two points of the squares are closer than, a little under the true one."""
    lon, lat = (lambda s: (ord(s[0]) - 65) * 20 + int(s[2]) * 2), (lambda s: (ord(s[1]) - 65) * 10 + int(s[3]))
    d = abs(lon(a) - lon(b))
    x, y = max(0, min(d, 360 - d) - 2), max(0, abs(lat(a) - lat(b)) - 1)
    widest = max(max(abs(lat(s) - 90), abs(lat(s) - 89)) for s in (a, b))              # the latitude where a degree of longitude is shortest
    # the haversine of the two gaps, each at its smallest: never more than the real distance
    h = math.sin(math.radians(y) / 2) ** 2 + math.cos(math.radians(widest)) ** 2 * math.sin(math.radians(x) / 2) ** 2
    return 2 * 6371 * math.asin(math.sqrt(h))


def own(call):
    """Every part of a name that is shaped like a callsign: DL/K1ABC, K1ABC/P and K1ABC-2 give K1ABC; VP2E/W1AW gives both. The first part where none is.
    A prefix shaped like a callsign joins two stations that share it (VP2E/W1AW and VP2E/K2BBB): their pair is dropped, never wrongly kept."""
    parts = re.split(r"[/_-]", call.upper())
    return {p for p in parts if re.fullmatch(r"[A-Z0-9]{1,3}[0-9][A-Z0-9]*[A-Z]", p)} or {parts[0]}


def same_station(a, b):
    """Two names that share any callsign are one station, whatever the order."""
    return bool(own(a) & own(b))


def screen(lines, sealed):
    """(lines that may be a witness, counts of what went, in the order it went, the lines that can't be checked as (transmitter's number, band))."""
    from ionis_extract.exclusion import block_code
    from ionis_eval.splits import field_block
    kept, unchecked, number = [], [], {}
    gone = {k: 0 for k in ("returned", "sealed_station", "sealed_path", "own_receiver", "over_50_km", "name_cannot_be_checked", "kept")}
    for tx, band, minute, rx, rx2, a, b, hours in lines:
        gone["returned"] += 1
        if sealed.call(tx) or sealed.call(rx):
            why = "sealed_station"
        elif block_code(field_block(a), field_block(b)) in sealed.blocks:
            why = "sealed_path"
        elif same_station(tx, rx):
            why = "own_receiver"
        elif nearest_km(a, b) > FAR_KM:
            why = "over_50_km"
        elif not (R._CALL.fullmatch(tx.encode()) and R._CALL.fullmatch(rx.encode())):
            why = "name_cannot_be_checked"
            unchecked.append((number.setdefault(tx, len(number)), int(band)))
        else:
            why = "kept"
            kept.append({"tx": tx, "band": int(band), "minute": int(minute), "rx": rx, "rx2": rx2, "hours": int(hours), "tx_square": a, "rx_square": b})
        gone[why] += 1
    return kept, gone, unchecked


def summary(kept, unchecked=()):
    """Counts of what is left, by band: no name. Transmitters are counted by their whole name, so one station under two names counts twice: a bound may be too high, never too low."""
    by = {}
    for b in sorted({k["band"] for k in kept} | {u[-1] for u in unchecked}):
        k = [x for x in kept if x["band"] == b]
        by[b] = {"transmitters": len({x["tx"] for x in k}), "pairs": len({(x["tx"], x["rx"], x["rx2"]) for x in k}), "pair_minutes": len(k),
                 "transmitters_at_698_hours": len({x["tx"] for x in k if x["hours"] >= 698}), "transmitters_that_cannot_be_checked": len({u[:-1] for u in unchecked if u[-1] == b})}
    named, not_checked = len({x["tx"] for x in kept}), len({u[:-1] for u in unchecked})
    return {"at_most": named + not_checked, "transmitters": named, "transmitters_that_cannot_be_checked": not_checked, "by_band": by}


def feed(rows):
    """The hours with no row, and those under half the month's median."""
    t0 = int(dt.datetime.combine(FIRST, dt.time(), dt.timezone.utc).timestamp())
    n = dict(rows)
    if any(h % 3600 or not t0 <= h < t0 + HOURS * 3600 for h in n):
        raise Refused("an hour outside the month")
    every = [n.get(t0 + 3600 * i, 0) for i in range(HOURS)]
    usual = statistics.median(every)
    name = lambda i: (dt.datetime.combine(FIRST, dt.time()) + dt.timedelta(hours=i)).isoformat(timespec="hours")
    return {"rows": sum(every), "median_hour": usual, "none": [name(i) for i, v in enumerate(every) if not v], "under_half": [name(i) for i, v in enumerate(every) if 0 < v < usual / 2]}


def window(client, now=lambda: dt.datetime.now(dt.timezone.utc), sleep=time.sleep):
    """Wait while a query of the longest allowed time could run into minutes 15 to 25 of the hour. The stop file and the hard end still end the run."""
    while shut(now().minute):
        if client.stop_file.exists() or now() >= client.end:
            raise Refused("stopped while waiting for the hour's window")
        sleep(5)


def shut(minute):
    return 5 <= minute <= 25


def ask(client, what, out, sql, parameters=None, now=lambda: dt.datetime.now(dt.timezone.utc), ledger=None, **settings):
    """One query: inside the hour's window, with memory and disk looked at just before. If the look itself ran into the closed minutes, wait and look again.
    `ledger` gets what the server says the query cost: no text of the query, and no name."""
    while True:
        window(client)
        client.before(what, out)
        if not shut(now().minute):
            r = client.query(sql, parameters=parameters, settings=settings)
            if ledger is not None:
                n = lambda k: int(r.summary[k]) if k in r.summary else None
                ledger.append({"read": what, "query_id": r.query_id, "rows_read": n("read_rows"), "rows_back": len(r.result_rows), "seconds": n("elapsed_ns") and round(n("elapsed_ns") / 1e9, 1), "peak_mib": n("memory_usage") and round(n("memory_usage") / 2 ** 20)})
            return r.result_rows


def registry(client, out, ledger=None):
    """({site: group}, {site: callsign}, {(callsign, square): site}) of registry version 2. The first two are for the sealed list; no locator leaves this function."""
    from ionis_eval import grouping
    from ionis_extract import sealed_coverage
    sites = [dict(zip(("site_id", "callsign", "square", "locators", "status"), (int(r[0]), r[1], r[2], list(r[3] or []), r[4]))) for r in ask(client, "the registry", out, sealed_coverage.SITES, {"version": 2}, ledger=ledger)]
    return grouping.build_groups(sites)["group"], {s["site_id"]: s["callsign"] for s in sites}, {(s["callsign"], s["square"]): s["site_id"] for s in sites}


def look(client, spec, out):
    """The reads. The sealed copy is deleted however this ends, and nothing half-made is left."""
    from ionis_extract import exclusion
    out, done = Path(out), False
    try:
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        guard.required(client)
        out.mkdir(mode=0o700)
        group, calls, _ = registry(client, out)
        s = exclusion.Sealed(str(spec), group, calls, 28)
        R.forget(spec)
        print("registry read; sealed copy deleted", flush=True)
        report, kept, unchecked = {"month": "2025-10", "hours": HOURS, "sealed": {"spec_sha256": s.checksum, "decides_by_sha256": s.fingerprint()}, "sources": {}}, {}, []
        for table in SOURCES:
            f = feed(ask(client, f"the feed of {table}", out, feed_sql(table)))
            if not f["rows"]:
                raise Refused(f"{table}: no row in the month")
            kept[table], gone, u = screen(ask(client, f"the lines of {table}", out, pairs_sql(table), **LINES), s)
            unchecked += [(table, *x) for x in u]
            report["sources"][table] = {"hours_needed": SOURCES[table][4], "lines": gone, **summary(kept[table], u), "feed": f}
            print(table, json.dumps({k: v for k, v in report["sources"][table].items() if k != "feed"}), flush=True)
        report["both_sources"] = summary([x for k in kept.values() for x in k], unchecked)
        (out / "pairs.json").write_text(json.dumps(kept))
        (out / "look.json").write_text(json.dumps(report, indent=1))
        done = True
        print("transmitters that could have a witness, at most:", report["both_sources"]["at_most"], flush=True)
    finally:
        if not done:
            for f in ("pairs.json", "look.json"):
                (out / f).unlink(missing_ok=True)
        R.forget(spec)


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("step", choices=["look"])
    p.add_argument("out")
    for a in ("--sealed", "--host", "--end"):
        p.add_argument(a, required=True)
    a = p.parse_args(argv)
    try:
        import clickhouse_connect
        c = guard.Guard(clickhouse_connect.get_client(host=a.host, port=8123, send_receive_timeout=660), "v28-step10",
                        min(dt.datetime.fromisoformat(a.end), dt.datetime.now(dt.timezone.utc) + LONGEST), LIMITS, Path(f"{a.out}.STOP"), server_disk_floor=500 * guard.GIB, local_disk_floor=100 * guard.GIB)
        look(c, a.sealed, a.out)
    except Exception as e:
        raise SystemExit(R.told(e)) from None
    finally:
        try:
            R.forget(a.sealed)
        except OSError as e:
            raise SystemExit(f"THE SEALED COPY WAS NOT DELETED: {type(e).__name__}") from None


if __name__ == "__main__":
    main()
