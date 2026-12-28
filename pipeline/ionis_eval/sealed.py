"""The sealed final check set: freezing it, measuring what it costs, and the one guarded opening.

Implements SPLITS.md §3 and §6. The sealed set is 10 % of station groups (grouping.build_groups) and 10 % of
path blocks (splits.path_block), drawn by the seeded rule (splits.in_sealed) without looking at any outcome, and
frozen in a specification that E2 excludes upstream from every training and development row. The sealed rows
themselves are opened exactly once, at M5, after the complete scoring record is committed.

Same threat model as splits.py: honest inputs from this pipeline; the guard prevents mistakes and makes the one
opening a recorded act, it is not a defence against someone editing this file.
"""

import datetime as dt
import fcntl
import hashlib
import json
import os
import stat

from . import splits

SHARE = 0.10
ALL_PATH_BLOCKS = sorted({splits.unit_key("path", ((a, b), (c, d)))
                          for a in range(9) for b in range(9) for c in range(9) for d in range(9)})


def _private_dir(path):
    """The directory must exist, belong to this user and be closed to everyone else (SPLITS.md §6)."""
    st = os.stat(path)
    if not stat.S_ISDIR(st.st_mode):
        raise ValueError(f"{path} is not a directory")
    if st.st_uid != os.getuid():
        raise ValueError(f"{path} does not belong to this account")
    if st.st_mode & 0o077:
        raise ValueError(f"{path} is readable by others (mode {oct(st.st_mode & 0o777)}): it must be 0700")


def _groups(groups):
    if type(groups) not in (list, tuple, set, frozenset):
        raise ValueError("groups must be a list, tuple or set (an iterator would be emptied by the first use)")
    return set(groups)


def draw(groups, seed):
    """The sealed station groups (from the group ids present) and path blocks (from all 3,321), by the seeded
    rule alone at the fixed 10 % share: no count, outcome or date is consulted."""
    stations = sorted(g for g in _groups(groups) if splits.in_sealed("station", g, seed, SHARE))
    paths = [p for p in ALL_PATH_BLOCKS if splits.in_sealed("path", p, seed, SHARE)]
    return stations, paths


def freeze_sealed(directory, groups, seed, meta):
    """Draw and write the sealed specification into a private directory; returns its checksum.

    `groups` is the set of station group ids (grouping.build_groups(...)["group"].values()). `meta` carries the
    provenance splits.spec_bytes requires (code commit, input checksums, creation time); the seed and time
    constants are filled in here. A frozen specification is never rewritten (splits.write_spec)."""
    _private_dir(directory)
    stations, paths = draw(groups, seed)
    spec = {"name": "sealed", "stations": stations, "paths": [list(map(list, p)) for p in paths],
            "time": {"sealed_from": splits.SEALED_FROM, "share": SHARE}, "time_blocks": [], "purge": [],
            "meta": dict(meta, seed=seed, constants=splits.constants_checksum())}
    return splits.write_spec(os.path.join(directory, "sealed.json"), spec)


def coverage(counts, stations, paths):
    """What the sealed exclusion costs and yields, from pre-cutoff counts (SPLITS.md §3, before freezing).

    `counts` is an iterable of (tx_group, rx_group, path_block, n): Tier A trials per pair of groups and block.
    Returns the share of trials the exclusion removes from training, and how many trials would fall on sealed
    paths and with both ends sealed if the same stations were active after the cutoff."""
    st = set(stations)
    pb = {splits.unit_key("path", p) for p in paths}
    total = removed = on_path = both = 0
    for tx, rx, block, n in counts:
        if type(n) is not int or n < 0:
            raise ValueError("counts must be non-negative integers")
        total += n
        sealed_path = splits.unit_key("path", block) in pb
        tx_s, rx_s = tx in st, rx in st
        if sealed_path or tx_s or rx_s:
            removed += n
        on_path += n if sealed_path else 0
        both += n if tx_s and rx_s else 0
    if total == 0:
        raise ValueError("no counts: coverage cannot be measured on nothing")
    return {"trials": total, "removed_share": removed / total, "sealed_path_trials": on_path,
            "both_ends_sealed_trials": both}


def open_sealed(directory, preregistration, expected_sha256, who, run_id):
    """The one opening of the sealed set (SPLITS.md §6). Returns the path of the sealed extract.

    Refuses unless the preregistration file's hash equals the one recorded in the run index, and unless the look
    log has no earlier opening. The look-log entry is written and synced **before** the path is returned, so a
    run that fails after this point has still used the one look."""
    _private_dir(directory)
    with open(preregistration, "rb") as f:
        got = hashlib.sha256(f.read()).hexdigest()
    if got != expected_sha256:
        raise ValueError("the preregistration differs from the one recorded in the run index")
    if type(who) is not str or not who or type(run_id) is not str or not run_id:
        raise ValueError("who and run_id must be named")
    log = os.path.join(directory, "look-log.jsonl")
    lock = os.open(os.path.join(directory, ".look.lock"), os.O_WRONLY | os.O_CREAT, 0o600)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX)             # held through the check, the write and the syncs
        try:                                         # opened directly: only "not there" means no look yet
            with open(log, "rb") as f:
                prior = f.read()
        except FileNotFoundError:
            prior = b""
        if prior and not prior.endswith(b"\n"):
            raise ValueError("the look log's last record is incomplete: a person must check it before any opening")
        if any(json.loads(line).get("event") == "open" for line in prior.decode().splitlines() if line.strip()):
            raise ValueError("the sealed set has already been opened: there is one look")
        spec = splits.read_spec(os.path.join(directory, "sealed.json"))
        entry = {"event": "open", "at": dt.datetime.now(dt.timezone.utc).isoformat(), "who": who, "run_id": run_id,
                 "preregistration_sha256": got, "spec_sha256": splits.spec_checksum(spec)}
        data = (json.dumps(entry, sort_keys=True) + "\n").encode()
        fd = os.open(log, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        try:
            done = 0
            while done < len(data):
                n = os.write(fd, data[done:])
                if n <= 0:
                    raise OSError("the look log accepted no bytes")
                done += n
            os.fsync(fd)
        finally:
            os.close(fd)
        dfd = os.open(directory, os.O_RDONLY)        # the log's directory entry is durable too
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
        os.close(lock)
    return os.path.join(directory, "sealed-extract")
