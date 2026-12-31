"""Step 10's first look: could any transmitter have a groundwave witness at all? October 2025, before locations are read.

A pair that passes the plan's 98 % rule has a minute of the hour that is in one half's pattern (90 % or more of its hours) and averages 98 % or more in the other half, so
that minute was decoded in 698 or more of the month's 744 hours. This look keeps every transmitter, receiver, band and even minute with 670 hours (90 %) or more, so it can't lose
a pair that would pass. What it gives is **an upper bound, never a count of transmitters that pass**; empty means the count is zero.

- One query a source, each source on its own: a witness is one receiver in one source. Inside it, a transmitter, band and minute that nobody decoded in 670 hours is set aside first, which is only a
  saving: no pair of it could reach 670. That inner count sees every row, sealed ones too, and decides nothing the pair's own count doesn't.
- **Sealed stations and paths** go as the lines arrive, each line being one pair, before anything is added up.
- Then a station's own receivers go, and pairs whose squares can't be within 50 km.
- Beside it: WSPR-2 rows in each hour of the month in each source, as a count of the feed, sealed rows included. An hour with none, or under half the usual, is listed.

Names stay in the private folder (`pairs.json`); `look.json` holds counts only.

    python -m ionis_m2.transmitters look OUT --sealed SPEC --host HOST --end TIME
"""

import collections
import datetime as dt
import json
import math
import resource
import statistics
from pathlib import Path

from ionis_extract import guard

from . import receivers as R
from .receivers import Refused

FIRST, LAST = dt.date(2025, 10, 1), dt.date(2025, 11, 1)          # the day after the last
HOURS = 744
AT_LEAST = 670
FAR_KM = 50
LIMITS = {"max_execution_time": 600, "max_memory_usage": 8_000_000_000, "max_threads": 8, "max_bytes_before_external_group_by": 2_000_000_000,
          "max_bytes_before_external_sort": 2_000_000_000, "max_result_rows": 1_000_000}
SOURCES = {        # table, time, the receiver's name, its second name, its square, what may be a receiver
    "wspr.silver": ("timestamp", "rx_call", "''", "if(rx_grid_from_tx, '', toString(rx_grid))", "NOT placeholder_receiver AND NOT receiver_multi_field"),
    "wspr.wsprdaemon_silver": ("time", "rx_sign", "rx_id", "toString(rx_grid)", "1"),
}


def _where(t):
    return f"{t} >= toDateTime('{FIRST} 00:00:00', 'UTC') AND {t} < toDateTime('{LAST} 00:00:00', 'UTC') AND mode = 'WSPR-2' AND toMinute({t}, 'UTC') % 2 = 0"


def _hours(t):
    """How many different hours of the month a group's rows fall in: one bit an hour, so a group's memory is fixed."""
    h = f"toUInt32(intDiv(toUnixTimestamp({t}) - {int(dt.datetime.combine(FIRST, dt.time(), dt.timezone.utc).timestamp())}, 3600))"
    return "(" + " + ".join(f"bitCount(groupBitOr(if(intDiv({h}, 64) = {w}, bitShiftLeft(toUInt64(1), {h} % 64), toUInt64(0))))" for w in range(math.ceil(HOURS / 64))) + ")"


def pairs_sql(table, at_least=AT_LEAST):
    t, rx, rx2, square, who = SOURCES[table]
    key = f"toString(tx_call) AS tx, band, toMinute({t}, 'UTC') AS minute"
    return (f"WITH heard AS (SELECT {key} FROM {table} WHERE {_where(t)} AND {who} GROUP BY tx, band, minute HAVING {_hours(t)} >= {at_least})"
            f" SELECT {key}, toString({rx}) AS rx, toString({rx2}) AS rx2, {_hours(t)} AS hours, groupUniqArray(9)(toString(tx_grid)) AS tx_squares, groupUniqArrayIf(9)({square}, {square} != '') AS rx_squares"
            f" FROM {table} WHERE {_where(t)} AND {who} AND (toString(tx_call), band, toMinute({t}, 'UTC')) IN (SELECT tx, band, minute FROM heard)"
            f" GROUP BY tx, band, minute, rx, rx2 HAVING hours >= {at_least}")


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


def base(call):
    return R.re.split(r"[/_-]", call.upper(), maxsplit=1)[0]


def screen(lines, sealed):
    """(lines that may be a witness, counts of what went, in the order it went)."""
    from ionis_extract.exclusion import block_code
    from ionis_eval.splits import field_block as field
    kept, gone = [], collections.Counter({k: 0 for k in ("returned", "sealed_station", "unreadable_name", "no_square", "sealed_path", "own_receiver", "over_50_km", "kept")})
    for tx, band, minute, rx, rx2, hours, txs, rxs in lines:
        gone["returned"] += 1
        if sealed.call(tx) or sealed.call(rx):
            gone["sealed_station"] += 1
        elif not (R._CALL.fullmatch(tx.encode()) and R._CALL.fullmatch(rx.encode())):
            gone["unreadable_name"] += 1
        elif not txs or not rxs or len(txs) == 9 or len(rxs) == 9:                       # nine or more squares in a month: not a fixed station, and the list may be cut
            gone["no_square"] += 1
        elif any(block_code(field(a), field(b)) in sealed.blocks for a in txs for b in rxs):
            gone["sealed_path"] += 1
        elif base(tx) == base(rx):
            gone["own_receiver"] += 1
        elif min(nearest_km(a, b) for a in txs for b in rxs) > FAR_KM:
            gone["over_50_km"] += 1
        else:
            gone["kept"] += 1
            kept.append({"tx": tx, "band": int(band), "minute": int(minute), "rx": rx, "rx2": rx2, "hours": int(hours), "tx_squares": sorted(txs), "rx_squares": sorted(rxs)})
    return kept, dict(gone)


def summary(kept):
    """Counts of what is left, by band: no name."""
    by = {}
    for b in sorted({k["band"] for k in kept}):
        k = [x for x in kept if x["band"] == b]
        by[b] = {"transmitters": len({base(x["tx"]) for x in k}), "pairs": len({(x["tx"], x["rx"], x["rx2"]) for x in k}), "pair_minutes": len(k),
                 "transmitters_at_698_hours": len({base(x["tx"]) for x in k if x["hours"] >= 698})}
    return {"transmitters": len({base(x["tx"]) for x in kept}), "by_band": by}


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


def look(client, spec, out):
    """The reads. The sealed copy is deleted however this ends."""
    from ionis_extract import exclusion
    try:
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        guard.required(client)
        out = Path(out)
        out.mkdir(mode=0o700)
        _, group, calls, _ = R.registry(client, out)
        s = exclusion.Sealed(str(spec), group, calls, 28)
        R.forget(spec)
        print("registry read; sealed copy deleted", flush=True)
        report, kept = {"month": "2025-10", "hours_needed": AT_LEAST, "hours": HOURS, "sealed": {"spec_sha256": s.checksum, "decides_by_sha256": s.fingerprint()}, "sources": {}}, {}
        for table in SOURCES:
            R.clear()
            client.before(f"the feed of {table}", out)
            f = feed(client.query(feed_sql(table)).result_rows)
            if not f["rows"]:
                raise Refused(f"{table}: no row in the month")
            R.clear()
            client.before(f"the pairs of {table}", out)
            kept[table], gone = screen(client.query(pairs_sql(table)).result_rows, s)
            report["sources"][table] = {"lines": gone, **summary(kept[table]), "feed": f}
            print(table, json.dumps({k: v for k, v in report["sources"][table].items() if k != "feed"}), flush=True)
        report["both_sources"] = summary([x for k in kept.values() for x in k])
        (out / "pairs.json").write_text(json.dumps(kept))
        (out / "look.json").write_text(json.dumps(report, indent=1))
        print("transmitters that could have a witness, at most:", report["both_sources"]["transmitters"], flush=True)
    finally:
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
                        dt.datetime.fromisoformat(a.end), LIMITS, Path(f"{a.out}.STOP"), server_disk_floor=500 * guard.GIB, local_disk_floor=100 * guard.GIB)
        look(c, a.sealed, a.out)
    except Exception as e:
        raise SystemExit(R.told(e)) from None
    finally:
        R.forget(a.sealed)


if __name__ == "__main__":
    main()
