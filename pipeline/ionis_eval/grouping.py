"""Station groups for split assignment (pipeline/ionis_eval/SPLITS.md §1).

The registry never joins one callsign to another (station.site RULE-2); this module does, for splitting only.
A group is a **callsign identity** (`identities`), joined with every other identity that reports an **identical
6-character locator at a fixed site** (one antenna: a WebSDR hub, a shared station). Measured on registry v1
(3,785,225 sites, 2026-12-28): distance links percolated (one group of 786,685 sites), and a 15 km buffer around
held-out stations removed 70 % of the remaining precise receivers; identical-locator links among fixed sites give a
largest group of 44,590 and drop nobody. A *fixed* site belongs to an identity seen at no more than 3 squares, so a
balloon or mobile never links anyone.

Same threat model as splits.py: honest inputs from this pipeline; exact built-in types where it matters.
"""

import math
import re

EARTH_KM = 6371.0
_CALL = re.compile(r"^(?=.*[0-9])(?=.*[A-Z])[A-Z0-9]{3,13}$")   # letters and a digit: K1ABC, 7QAA, OM2015TITANIC
_LOC4 = re.compile(r"^[A-R]{2}[0-9]{2}$")
_LOC6 = re.compile(r"^[A-R]{2}[0-9]{2}[A-X]{2}$")
_PORTABLE = ("P", "M", "MM", "AM")


def identities(call):
    """The callsign identities a reported name stands for: every '/'-separated part that looks like a callsign,
    except a pure location prefix (three characters or fewer, ending in a digit: VK9, KH6, W7), with a receiver
    name's '-n', '_name' or '.name' label removed. K1ABC/P, VK9/K1ABC, K1ABC/QRP, K1ABC-2, K1ABC_KIWI and
    K1ABC.KIWI are all {K1ABC}. Where an operating prefix looks like a callsign (VP2V/SP9X, VP2V/K1A), nothing
    can tell the two apart, so **both** are returned and joined: an over-large group only costs fold balance,
    while a split station would leak. A name with no callsign in it (a WsprDaemon site name) is its own identity,
    'name:<NAME>'."""
    if type(call) is not str or not call.strip():
        raise ValueError(f"not a callsign: {call!r}")
    parts = [re.split(r"[-_.]", p)[0] for p in call.strip().upper().split("/")]
    calls = [p for p in parts if _CALL.match(p)]
    full = [c for c in calls if not (len(c) <= 3 and c[-1].isdigit())]
    if full:
        return set(full)
    # no full callsign: a digitless call (RAEM) or a site name is the identity, its receiver label and portable
    # suffix removed, so RAEM, RAEM-2, RAEM/P and KH6/RAEM are one; a bare prefix (VK9) only when nothing else is left
    named = [p for p in parts if p and p not in _PORTABLE and p not in calls]
    if named:
        return {f"name:{max(named, key=len)}"}
    if calls:
        return set(calls)
    return {f"name:{call.strip().upper()}"}


def is_portable(call):
    """A /P, /M, /MM or /AM call, whatever the registry's status says."""
    return type(call) is str and any(p in _PORTABLE for p in call.strip().upper().split("/")[1:])


def locator_centre(loc):
    """(latitude, longitude) in degrees of the centre of a 4- or 6-character Maidenhead locator."""
    if type(loc) is not str:
        raise ValueError(f"not a locator: {loc!r}")
    g = loc.upper()
    if not (_LOC4.match(g) or _LOC6.match(g)):
        raise ValueError(f"not a 4- or 6-character locator: {loc!r}")
    lon = (ord(g[0]) - 65) * 20 - 180 + int(g[2]) * 2
    lat = (ord(g[1]) - 65) * 10 - 90 + int(g[3])
    if len(g) == 6:
        lon += (ord(g[4]) - 65) * (5 / 60) + 2.5 / 60
        lat += (ord(g[5]) - 65) * (2.5 / 60) + 1.25 / 60
    else:
        lon += 1.0
        lat += 0.5
    return lat, lon


def distance_km(a, b):
    """Great-circle distance between two (lat, lon) points, haversine."""
    (la1, lo1), (la2, lo2) = a, b
    p1, p2 = math.radians(la1), math.radians(la2)
    dp, dl = p2 - p1, math.radians(lo2 - lo1)
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_KM * math.asin(min(1.0, math.sqrt(h)))


def _unit_vector(lat, lon):
    p, l = math.radians(lat), math.radians(lon)
    return (math.cos(p) * math.cos(l), math.cos(p) * math.sin(l), math.sin(p))


class _UF:
    def __init__(self):
        self.parent = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


FIXED_MAX_SQUARES = 3


def build_groups(sites, largest=20):
    """Group registry sites: callsign identities, joined at identical 6-character locators of fixed sites.

    `sites`: dicts with `site_id` (int), `callsign` (str), `square` (4 characters), `locators` (the 6-character
    locators its evidence gave; may be empty) and `status`. Withdrawn sites (no evidence left, station.site RULE-3)
    are skipped. Returns `group` (site_id → group id, the smallest identity in the group, stable for a given set of
    sites) and `audit` (portable sites, and the `largest` largest groups by site count, for a person to read).
    """
    uf = _UF()
    first = {}
    kept = []
    for s in sites:
        if s.get("status") == "withdrawn":
            continue
        sid = s["site_id"]
        if type(sid) is not int:
            raise ValueError(f"site_id must be an int: {sid!r}")
        ids = identities(s["callsign"])
        b = min(ids)
        first[sid] = b
        for other in ids:
            uf.union(b, other)
        kept.append(s)
    squares = {}
    for s in kept:
        squares.setdefault(uf.find(first[s["site_id"]]), set()).add(s["square"].upper())
    at = {}
    for s in kept:
        if len(squares[uf.find(first[s["site_id"]])]) <= FIXED_MAX_SQUARES:
            for loc in s.get("locators") or ():
                if type(loc) is str and _LOC6.match(loc.upper()):
                    at.setdefault(loc.upper(), set()).add(first[s["site_id"]])
    for ids in at.values():
        head, *rest = sorted(ids)
        for b in rest:
            uf.union(head, b)
    group = {sid: uf.find(b) for sid, b in first.items()}
    sizes = {}
    for g in group.values():
        sizes[g] = sizes.get(g, 0) + 1
    return {"group": group,
            "audit": {"portable": sorted(s["site_id"] for s in kept if is_portable(s["callsign"])),
                      "largest": sorted(sizes.items(), key=lambda kv: (-kv[1], kv[0]))[:largest]}}
