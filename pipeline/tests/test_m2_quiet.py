"""Checks for the band names and the 10 m schedule check. Run from pipeline/: python tests/test_m2_quiet.py"""

import ast
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from ionis_m1 import midday
from ionis_m2 import bands
from ionis_m2 import health as H
from ionis_m2 import quiet as Q
from ionis_m2 import receivers as R

bad = 0


def check(what, got, want):
    global bad
    ok = got == want
    bad += not ok
    print("PASS " if ok else "FAIL ", what if ok else f"{what}: {got!r}, not {want!r}")


# ---- band names ----
tree = ast.parse((Path(__file__).resolve().parents[1] / "score_checkpoints.py").read_text())
adif = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign) and n.targets[0].id == "ADIF_BAND")
check("the names agree with the scoring code's own table", {c: bands.name(c).replace(" ", "") for c in adif}, adif)
check("step 8 and step 9 use the same codes", ({f"{k} m": v for k, v in midday.BANDS.items()}, R.BANDS), ({n: bands.code(n) for n in ("10 m", "80 m")}, {103: "80 m", 105: "40 m", 107: "20 m"}))
check("10 m is 111 and 15 m is 109", (bands.code("10 m"), bands.code("15 m"), Q.BAND), (111, 109, 111))

# ---- the witnesses ----
# FN31 and FN42 are about 190 km apart; EM12 is far from both. Receiver 1 is the one that lost day 100.
HERE, NEXT, AWAY, X = "FN31", "FN42", "EM12", 100


H0, GAP = X * 24, Q.GAP


def case(w, n=720, at=3):
    """`w`: [(square, decoded at 03 UTC that day, and from afar, passes the schedule rule, decodes either side)]; the receiver lost the hour `at`."""
    other, whole, heard, far, square = {(1, X): n}, {(1, X): 0}, {}, {}, {(1, X): HERE}
    for d, (s, near, afar, whole_day, around) in enumerate(w, 2):
        other[d, X], whole[d, X], square[d, X] = n, n if whole_day else 0, s
        heard[d] = ({H0 + 3} if near else set()) | ({H0 - 720, H0 + 720} if around else set())
        far[d] = {H0 + 3} if afar else set()
    return Q.judge({(1, X, GAP): {H0 + at}}, whole, other, heard, far, square)[1, X, GAP]


silent = lambda s, whole=True, around=True: (s, False, False, whole, around)
check("no witness", case([]), (Q.UNSURE, Q.UNSURE))
check("one silent witness isn't enough", case([silent(NEXT)]), (Q.UNSURE, Q.UNSURE))
check("two silent, in two squares", case([silent(NEXT), silent(HERE)]), (Q.QUIET, Q.QUIET))
check("two silent in one square count for rule 1 only", case([silent(NEXT), silent(NEXT)]), (Q.QUIET, Q.UNSURE))
check("one that decoded outweighs two silent", case([silent(NEXT), silent(HERE), (NEXT, True, True, True, True)]), (Q.THIS, Q.THIS))
check("a local station isn't an open band under rule 2", case([silent(HERE), (NEXT, True, False, True, True)]), (Q.THIS, Q.QUIET))
check("in a long closure the witnesses fail the schedule rule too", case([silent(NEXT, whole=False), silent(HERE, whole=False)]), (Q.UNSURE, Q.QUIET))
check("a receiver that never decodes the band isn't a witness for rule 2", case([silent(NEXT, False, False), silent(HERE, False, False)]), (Q.UNSURE, Q.UNSURE))
check("a decode at another hour than the loss doesn't count", case([silent(HERE), (NEXT, True, True, True, True)], at=4), (Q.QUIET, Q.QUIET))
check("too far away", case([silent(AWAY), silent(AWAY)]), (Q.UNSURE, Q.UNSURE))
check("half a day is enough, less isn't", (case([silent(NEXT), silent(HERE)], 360), case([silent(NEXT), silent(HERE)], 359)), ((Q.QUIET, Q.QUIET), (Q.UNSURE, Q.UNSURE)))

# ---- why it was lost ----
t0 = H.epoch(H.START)
d = 86400
check("the cause", Q.causes(np.array([t0 + 5 * d, t0 + 20 * d, t0 + 60 * d, t0 + 20 * d]), np.array([t0 + 10 * d, t0 + 40 * d]), np.array([3, 3, 3, 0])).tolist(),
      ["a decode on one side only, or none", GAP, "a decode on one side only, or none", "no decode on any band that day"])

# ---- the decision ----
v = lambda *n: dict(zip((Q.QUIET, Q.THIS, Q.UNSURE), n))
say = lambda a, b, **more: Q.decision({"all": {"rule_1": v(*a), "rule_2": v(*b)}, **more})
check("neighbours silent for over a tenth under either rule", (say((11, 89, 0), (0, 100, 0)), say((0, 100, 0), (11, 89, 0))), ("the limit goes back: all, rule_1: neighbours silent for over a tenth", "the limit goes back: all, rule_2: neighbours silent for over a tenth"))
check("a tenth isn't over a tenth, nor a half over a half", say((10, 90, 0), (5, 45, 50)), "the limit stays")
check("the tenth is of what could be told", say((0, 100, 0), (6, 50, 44)).startswith("the limit goes back"), True)
check("rule 1 can't answer for rule 2", say((0, 100, 0), (0, 0, 100)), "the limit goes back: all: rule 2 can't tell for over half")
check("one part of the year is enough", say((0, 1000, 0), (0, 1000, 0), summer={"rule_1": v(0, 50, 0), "rule_2": v(20, 30, 0)}), "the limit goes back: summer, rule_2: neighbours silent for over a tenth")
check("a part without losses says nothing", say((0, 9, 0), (0, 9, 0), summer={"rule_1": {}, "rule_2": {}}), "the limit stays")

print("all pass" if not bad else f"{bad} failures")
sys.exit(bool(bad))
