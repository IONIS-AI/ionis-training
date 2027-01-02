"""How many WSPR-2 senders each WsprDaemon device decoded, by band, segment and cycle (V28.4.0's correction).

    python -m ionis_extract.device_senders OUT [days...]

One file a day, every fifth day from 2023-01-16 to 2025-08-17 without the days the specification leaves out. Reads only.
senders: distinct senders with a certain code. uncoded: decodes of a hashed callsign, or of a sender with no site, which
have none; the extract gives some of those a code from the other receivers, so compare it with senders + uncoded.
Sealed stations and paths are removed first.
"""

import datetime as dt
import hashlib
import pathlib
import sys
import time

from . import long_record as L
from .exclusion import BLOCK_SQL

DAYS = [d for d in (dt.date(2023, 1, 16) + dt.timedelta(5 * i) for i in range(400)) if d <= dt.date(2025, 8, 17)
        and not dt.date(2024, 5, 1) <= d <= dt.date(2024, 11, 30) and not dt.date(2025, 5, 4) <= d <= dt.date(2025, 5, 18)]
W = "time >= toDateTime({d:Date}, 'UTC') AND time < toDateTime({d:Date}, 'UTC') + INTERVAL 1 DAY AND mode = 'WSPR-2'"
CALLS = f"SELECT DISTINCT c FROM (SELECT toString(tx_call) AS c FROM wspr.wsprdaemon_silver WHERE {W} UNION ALL SELECT toString(rx_sign) FROM wspr.wsprdaemon_silver WHERE {W})"
QUERY = f"""
WITH s AS (SELECT cycle, toString(rx_sign) AS rs, toString(rx_id) AS ri, toString(rx_grid) AS rg, band, toString(segment) AS segment, toString(tx_call) AS tc, toString(tx_grid) AS tg, tx_hashed
  FROM wspr.wsprdaemon_silver WHERE {W} AND toString(tx_call) NOT IN (SELECT call FROM sealed_calls) AND toString(rx_sign) NOT IN (SELECT call FROM sealed_calls)
    AND {BLOCK_SQL('toString(tx_grid)', 'toString(rx_grid)')} NOT IN (SELECT code FROM sealed_blocks)),
dev AS (SELECT v.rx_sign AS rs, v.rx_id AS ri, toString(t.square) AS rg, v.device_id AS device FROM station.device AS v INNER JOIN station.site AS t ON t.site_id = v.site_id AND t.registry_version = v.registry_version WHERE v.registry_version = 2 AND v.status = 'active'),
coded AS (SELECT callsign, toString(square) FROM station.site WHERE registry_version = 2 AND status != 'withdrawn' AND callsign IN (SELECT tc FROM s))
SELECT {{d:Date}} AS day, s.cycle AS cycle, dev.device AS rx_device, s.band AS band, s.segment AS segment,
  toUInt16(uniqExactIf((tc, tg), NOT tx_hashed AND (tc, tg) IN coded)) AS senders, toUInt16(countIf(tx_hashed OR (tc, tg) NOT IN coded)) AS uncoded
FROM s LEFT JOIN dev ON dev.rs = s.rs AND dev.ri = s.ri AND dev.rg = s.rg
GROUP BY cycle, rx_device, band, segment ORDER BY cycle, rx_device, band, segment
SETTINGS join_use_nulls = 1"""


def main(out, days):
    import duckdb
    out = pathlib.Path(out)
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    s = L.Source()
    for d in days:
        f = out / f"{d}.parquet"
        if f.exists():
            continue
        if s.available() < L.FLOOR:
            raise SystemExit(f"STOPPED before {d}: under 30 GiB available")
        t = time.time()
        calls = [x for (x,) in s.c.query(CALLS, parameters={"d": d}).result_rows]
        lists = L.external([x for x in calls if s.sealed.call(x)], s.sealed.blocks, {})
        f.with_suffix(".tmp").write_bytes(s.c.raw_query(QUERY, parameters={"d": d}, fmt="Parquet", external_data=lists))
        f.with_suffix(".tmp").rename(f)
        n, no, a, u = duckdb.execute("SELECT count(*), count(*) FILTER (rx_device IS NULL), avg(senders), sum(uncoded) FROM read_parquet(?)", [str(f)]).fetchone()
        print(d, n, "rows,", no, "without a device, senders", round(a or 0, 2), "uncoded", u, f"{time.time() - t:.1f} s", flush=True)
    (out.parent / f"{out.name}.sha256").write_text("".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {out.name}/{p.name}\n" for p in sorted(out.glob("*.parquet"))))


if __name__ == "__main__":
    main(sys.argv[1], [dt.date.fromisoformat(x) for x in sys.argv[2:]] or DAYS)
