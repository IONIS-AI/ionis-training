"""Known answers for ionis_eval.grouping.

Run from pipeline/:  uv run python tests/test_eval_grouping.py
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ionis_eval import grouping as G  # noqa: E402

failures = []


def check(name, got, want):
    ok = got == want
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {got!r} (want {want!r})")
    if not ok:
        failures.append(name)


def close(name, got, want, tol):
    ok = abs(got - want) <= tol
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {got} (want {want} ± {tol})")
    if not ok:
        failures.append(name)


def refuses(name, fn):
    try:
        fn()
    except ValueError:
        print(f"PASS  {name}: refused")
        return
    print(f"FAIL  {name}: accepted")
    failures.append(name)


# Identities
for call, want in [("K1ABC", {"K1ABC"}), ("k1abc/p", {"K1ABC"}), ("VK9/K1ABC", {"K1ABC"}), ("K1ABC/QRP", {"K1ABC"}),
                   ("W7WKR-2", {"W7WKR"}), ("KH6/W7WKR/MM", {"W7WKR"}), ("M0JFG_KIWI", {"M0JFG"}),
                   ("K1ABC.KIWI", {"K1ABC"}), ("7QAA/P", {"7QAA"}), ("3D22", {"3D22"}), ("VP2V/SP9X", {"VP2V", "SP9X"}),
                   ("VP2V/K1A", {"VP2V", "K1A"}), ("VK9", {"VK9"}), ("TUHURAOTAGO", {"name:TUHURAOTAGO"}),
                   ("OM2015TITANIC", {"OM2015TITANIC"}), ("RAEM", {"name:RAEM"}), ("RAEM-2", {"name:RAEM"}),
                   ("RAEM/P", {"name:RAEM"}), ("KH6/RAEM", {"name:RAEM"})]:
    check(f"identities of {call}", G.identities(call), want)
refuses("not a string", lambda: G.identities(None))
check("portable by suffix", (G.is_portable("K1ABC/MM"), G.is_portable("K1ABC"), G.is_portable("VK9/K1ABC")), (True, False, False))

# Locators and distance
close("FN42 lat", G.locator_centre("FN42")[0], 42.5, 1e-12)
close("FN42 lon", G.locator_centre("FN42")[1], -71.0, 1e-12)
close("FN42AA lat", G.locator_centre("FN42AA")[0], 42 + 1.25 / 60, 1e-12)
close("FN42AA lon", G.locator_centre("FN42AA")[1], -72 + 2.5 / 60, 1e-12)
close("1° of latitude", G.distance_km((0, 0), (1, 0)), 111.195, 0.01)
refuses("a bad locator", lambda: G.locator_centre("FN4"))


def site(sid, call, sq="FN42", locs=(), status="verified"):
    return {"site_id": sid, "callsign": call, "square": sq, "locators": list(locs), "status": status}


# Identities, and identical locators at fixed sites
r = G.build_groups([site(1, "K1ABC", locs=["FN42AA"]), site(2, "K1ABC/P", status="portable"),
                    site(3, "W1XYZ", locs=["FN42AA"]),                 # same antenna as K1ABC: one group
                    site(4, "N1QQQ", locs=["FN42AB"]),                 # 4.6 km away: its own group
                    site(5, "VP2V/SP9X", "FK88"), site(6, "SP9X", "JO90"),
                    site(7, "N1DEL", status="withdrawn")])
g = r["group"]
check("K1ABC and K1ABC/P one group", g[1] == g[2], True)
check("identical locator joins W1XYZ to K1ABC", g[3] == g[1], True)
check("a nearby different locator does not join", g[4] != g[1], True)
check("VP2V/SP9X joins SP9X", g[5] == g[6], True)
check("withdrawn skipped", 7 in g, False)
check("portable listed", r["audit"]["portable"], [2])
check("largest group first", r["audit"]["largest"][0], ("K1ABC", 3))
refuses("a non-int site id", lambda: G.build_groups([site("1", "K1ABC")]))

# A roaming identity (more than 3 squares) never links: a balloon passing FN42AA joins nobody
balloon = [site(100 + i, "Q1BAL", sq, [loc]) for i, (sq, loc) in enumerate([("FN42", "FN42AA"), ("FN31", "FN31AA"),
                                                                             ("FN20", "FN20AA"), ("EM99", "EM99AA")])]
r2 = G.build_groups(balloon + [site(200, "K1ABC", locs=["FN42AA"])])
check("a balloon at a station's locator does not join it", r2["group"][200] != r2["group"][100], True)
# Codex: a digitless call at 3 squares plus its -2 receiver at a 4th is one roaming identity, linking nobody
raem = [site(400 + i, c, sq, [loc]) for i, (c, sq, loc) in enumerate([("RAEM", "KO85", "KO85AA"), ("RAEM", "KO86", "KO86AA"),
                                                                       ("RAEM", "KO87", "KO87AA"), ("KH6/RAEM", "FN42", "FN42AA")])]
r5 = G.build_groups(raem + [site(450, "K1ABC", locs=["FN42AA"])])
check("RAEM and KH6/RAEM one identity", len({r5["group"][400 + i] for i in range(4)}), 1)
check("and, roaming at 4 squares, it links nobody", r5["group"][450] != r5["group"][403], True)
# Exactly 3 squares is still fixed
r3 = G.build_groups(balloon[:3] + [site(201, "K1ABC", locs=["FN42AA"])])
check("an identity at 3 squares is fixed and links", r3["group"][201] == r3["group"][100], True)
# 4-character-only sites never link by location
r4 = G.build_groups([site(300, "AA1A"), site(301, "BB1B")])
check("two 4-character-only sites in one square stay apart", r4["group"][300] != r4["group"][301], True)

# Scale: 200,000 sites in seconds
import random  # noqa: E402
rng = random.Random(1)
many = [site(10000 + i, f"K{i}AA", "FN42", ["FN42" + chr(65 + rng.randrange(24)) + chr(65 + rng.randrange(24))])
        for i in range(200000)]
t0 = time.time()
rm = G.build_groups(many)
check("200,000 sites: under 10 s", time.time() - t0 < 10, True)
check("576 subsquares → at most 576 groups", len(set(rm["group"].values())) <= 576, True)

print(f"\n{len(failures)} failures" if failures else "\nall pass")
sys.exit(1 if failures else 0)
