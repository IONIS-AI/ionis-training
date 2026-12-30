"""The limits and the stop switch every query of a long build carries (V28 first-run plan, rule 6).

`Guard` wraps a ClickHouse client. Each statement goes out with a time limit, a memory cap, both spill thresholds and
the run's `log_comment`, because the server's own defaults are none; the time limit is never longer than what is left
before the run's hard end. A statement's own SETTINGS clause would win over them, so one that sets a looser limit, or
any time limit, is refused. A limit that is reached always fails the query: every overflow mode goes out as `throw`, as
the other choice, `break`, returns part of a result as if it were whole. `before` is called ahead of each unit of work and stops the run when the server's available memory or either
machine's free disk is below its floor. The Tier A and solar builds take no other client.

The hard end is when nothing new starts. A query then running ends when the server next checks its time limit, between
blocks of rows, so allow it a little longer.

One process at a time is a run's client: it holds a lock on the stop file's name + `.run`, released when it ends.

**To stop a run**, on the machine it runs on (the stop file is there):

    python -m ionis_extract.guard stop RUN --host HOST --port PORT --stop-file FILE

It writes the stop file, which the run checks before every statement, then ends the run's queries **on the server**
and waits until none is left there and the run's own process has ended, so none can still be on its way. From any other machine, the server's half is

    KILL QUERY WHERE Settings['log_comment'] = 'RUN' SYNC

which also ends the run, because it stops at the first failed query (`NOTHING_TO_KILL` means it was between two:
send it again). Stopping only the client is not enough: a query
that is writing goes on without it.
"""

import argparse
import datetime as dt
import fcntl
import re
import shutil
import sys
import time
from pathlib import Path

GIB = 2 ** 30
_COMMENT = re.compile(r"'(?:[^'\\]|\\.)*'|--[^\n]*|/\*.*?\*/", re.S)
_RUN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{3,63}")


class Stopped(RuntimeError):
    """The run ended itself: the stop file, the hard end, or a floor. What is recorded so far can be resumed."""


def _name(run):
    if not _RUN.fullmatch(run):
        raise ValueError(f"a run's name is 4 to 64 letters, digits, '.', '_' or '-': {run!r}")
    return run


# the looks and kills themselves: small, and bounded like everything else
CONTROL = {"max_execution_time": 15, "max_memory_usage": GIB, "max_bytes_before_external_group_by": GIB // 2,
           "max_bytes_before_external_sort": GIB // 2}


def running(client, run):
    """The ids of the run's queries on the server now."""
    return [r[0] for r in client.query("SELECT query_id FROM system.processes WHERE Settings['log_comment'] = {run:String}",
                                       parameters={"run": run}, settings=CONTROL).result_rows]


def _lock(stop_file):
    """The run's client lock, or None while another process holds it."""
    f = open(f"{stop_file}.run", "w")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return f
    except BlockingIOError:
        f.close()


def stop(client, run, stop_file, wait_s=180, clear_s=5):
    """Stop `run`: no new statement, its process ended, and none of its queries on the server for `clear_s` seconds on
    end. Returns how many queries were ended; an error says what is still there."""
    _name(run)
    Path(stop_file).touch()
    ended, end, clear = set(), time.monotonic() + wait_s, None
    while True:
        ids = running(client, run)
        lock = _lock(stop_file)
        if lock:
            lock.close()
        if not ids and lock:
            clear = clear or time.monotonic()
            if time.monotonic() - clear >= clear_s:
                return len(ended)
            time.sleep(0.5)
            continue
        clear = None
        if time.monotonic() > end:
            raise RuntimeError(f"not confirmed after {wait_s} s: {run} has {len(ids)} queries on the server {ids}, and its "
                               f"process {'has ended' if lock else 'still runs (it can start no more queries)'}")
        if not ids:
            time.sleep(0.5)
            continue
        ended.update(ids)
        try:
            client.command(f"KILL QUERY WHERE Settings['log_comment'] = '{run}' ASYNC", settings=CONTROL)
        except Exception as e:                  # it ended by itself since the look: the server calls that an error
            if "NOTHING_TO_KILL" not in str(e):
                raise
        time.sleep(0.5)


def required(client):
    """Refuse a client that doesn't carry the limits."""
    if not isinstance(client, Guard):
        raise TypeError("a build takes a guard.Guard, so every query carries its limits and the stop switch")


class Guard:
    """A client whose every statement carries `limits`, the run's name and the time left."""

    REQUIRED = ("max_execution_time", "max_memory_usage", "max_bytes_before_external_group_by", "max_bytes_before_external_sort")
    WHOLE = dict.fromkeys([f"{x}_overflow_mode" for x in ("timeout", "result", "read", "group_by", "sort", "distinct", "set",
                                                          "join", "transfer")]
                          + ["timeout_overflow_mode_leaf", "read_overflow_mode_leaf"], "throw")

    def __init__(self, client, run, end, limits, stop_file, *, memory_floor=30 * GIB, server_disk_floor=0, local_disk_floor=0):
        missing = [k for k in self.REQUIRED if not limits.get(k, 0) > 0]
        if missing:
            raise ValueError(f"every query needs a limit above 0 for {', '.join(missing)}")
        if end.tzinfo is None:
            raise ValueError("the hard end needs a time zone")
        self.run, self.end, self.limits, self.stop_file = _name(run), end, dict(limits), Path(stop_file)
        self.memory_floor, self.server_disk_floor, self.local_disk_floor = memory_floor, server_disk_floor, local_disk_floor
        self._c = client
        # a slow request must never be sent again while the first still runs
        client.query_retries = 0
        left = running(client, run)
        if left:
            raise RuntimeError(f"{len(left)} queries of {run} are still on the server, from a client that has gone: stop them first")
        self._held = _lock(self.stop_file)
        if not self._held:
            raise RuntimeError(f"another process is the client of {run}")

    def close(self):
        """Give up being the run's client."""
        self._held.close()

    query_retries = property(lambda self: 0, lambda self, v: None)

    def _settings(self, sql, given):
        code = _COMMENT.sub(lambda m: "''" if m[0][0] == "'" else " ", sql)      # text and comments set nothing
        for k in (*self.REQUIRED, *self.WHOLE):
            for v in re.findall(rf"\b{k}\b([^,;)\n]*)", code):
                n = re.fullmatch(r"\s*=\s*(\d+)\s*", v)
                if k in self.WHOLE or k == "max_execution_time" or not n or not 0 < int(n[1]) <= self.limits[k]:
                    raise ValueError(f"{self.run}: a statement sets {k}{v}, which only the run may, or no looser than its own limit")
        if self.stop_file.exists():
            raise Stopped(f"{self.run}: the stop file {self.stop_file} is there")
        left = int((self.end - dt.datetime.now(dt.timezone.utc)).total_seconds())
        if left < 1:
            raise Stopped(f"{self.run}: its hard end, {self.end:%Y-%m-%d %H:%M} UTC, has come")
        s = {**(given or {}), **self.limits, **self.WHOLE, "log_comment": self.run}
        s["max_execution_time"] = min(int(self.limits["max_execution_time"]), left)
        return s

    def query(self, sql, *a, settings=None, **k):
        return self._c.query(sql, *a, settings=self._settings(sql, settings), **k)

    def command(self, sql, *a, settings=None, **k):
        return self._c.command(sql, *a, settings=self._settings(sql, settings), **k)

    def insert(self, table, *a, settings=None, **k):
        return self._c.insert(table, *a, settings=self._settings("", settings), **k)

    def raw_stream(self, sql, *a, settings=None, **k):
        return self._c.raw_stream(sql, *a, settings=self._settings(sql, settings), **k)

    def before(self, unit, root):
        """Refuse to start `unit` when memory or disk is short."""
        memory, disk = self.query(
            "SELECT (SELECT max(value) FROM system.asynchronous_metrics WHERE metric = 'OSMemoryAvailable'),"
            " (SELECT min(free_space) FROM system.disks WHERE type = 'Local')").result_rows[0]
        here = shutil.disk_usage(root).free
        for what, have, floor in (("memory available on the server", memory, self.memory_floor),
                                  ("disk free on the server", disk, self.server_disk_floor),
                                  ("disk free here", here, self.local_disk_floor)):
            if have is None or not have >= floor:      # an unknown figure stops the run too
                raise Stopped(f"{self.run}, before {unit}: {what} is {(have or 0) / GIB:.0f} GiB, below {floor / GIB:.0f}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m ionis_extract.guard", description="Stop a run on the server.")
    p.add_argument("action", choices=["stop"])
    p.add_argument("run")
    p.add_argument("--host", required=True)
    p.add_argument("--port", type=int, default=8123)
    p.add_argument("--stop-file", required=True, help="the file the run checks before every statement")
    a = p.parse_args(argv)
    import clickhouse_connect
    Path(a.stop_file).touch()                    # first, so the run starts nothing more even if the server can't be reached
    n = stop(clickhouse_connect.get_client(host=a.host, port=a.port, connect_timeout=10, send_receive_timeout=30), a.run, a.stop_file)
    print(f"{a.run}: {n} queries ended, none left on the server; {a.stop_file} keeps it from starting another")


if __name__ == "__main__":
    sys.exit(main())
