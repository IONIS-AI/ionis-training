"""Checks for the band names and the 10 m schedule check. Run from pipeline/: python tests/test_m2_quiet.py"""

import ast
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ionis_m1 import midday
from ionis_m2 import bands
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


def case(w, n=720):
    """`w`: [(square, decoded that day, and from afar, passes the schedule rule, decodes either side)]."""
    other, whole, heard, far, square = {(1, X): n}, {(1, X): 0}, {1: {X - 20, X + 20}}, {}, {(1, X): HERE}
    for d, (s, near, afar, whole_day, around) in enumerate(w, 2):
        other[d, X], whole[d, X], square[d, X] = n, n if whole_day else 0, s
        heard[d] = ({X} if near else set()) | ({X - 30, X + 30} if around else set())
        far[d] = {X} if afar else set()
    return Q.judge([(1, X)], whole, other, heard, far, square)[1, X]


silent = lambda s, whole=True, around=True: (s, False, False, whole, around)
check("no witness", case([]), (Q.UNSURE, Q.UNSURE))
check("one silent witness isn't enough", case([silent(NEXT)]), (Q.UNSURE, Q.UNSURE))
check("two silent, in two squares", case([silent(NEXT), silent(HERE)]), (Q.QUIET, Q.QUIET))
check("two silent in one square count for rule 1 only", case([silent(NEXT), silent(NEXT)]), (Q.QUIET, Q.UNSURE))
check("one that decoded outweighs two silent", case([silent(NEXT), silent(HERE), (NEXT, True, True, True, True)]), (Q.THIS, Q.THIS))
check("a local station isn't an open band under rule 2", case([silent(HERE), (NEXT, True, False, True, True)]), (Q.THIS, Q.QUIET))
check("in a long closure the witnesses fail the schedule rule too", case([silent(NEXT, whole=False), silent(HERE, whole=False)]), (Q.UNSURE, Q.QUIET))
check("a receiver that never decodes the band isn't a witness for rule 2", case([silent(NEXT, False, False), silent(HERE, False, False)]), (Q.UNSURE, Q.UNSURE))
check("too far away", case([silent(AWAY), silent(AWAY)]), (Q.UNSURE, Q.UNSURE))
check("half a day is enough, less isn't", (case([silent(NEXT), silent(HERE)], 360), case([silent(NEXT), silent(HERE)], 359)), ((Q.QUIET, Q.QUIET), (Q.UNSURE, Q.UNSURE)))

# ---- the decision ----
d = lambda a, b: Q.decision({"rule_1": dict(zip((Q.QUIET, Q.THIS, Q.UNSURE), a)), "rule_2": dict(zip((Q.QUIET, Q.THIS, Q.UNSURE), b))})
check("quiet for over a tenth under either rule", (d((11, 89, 0), (0, 100, 0)), d((0, 100, 0), (11, 89, 0))), ("the limit goes back: the band was quiet for more than a tenth",) * 2)
check("a tenth isn't over a tenth; one rule that can tell is enough", d((10, 39, 51), (10, 40, 50)), "the limit stays")
check("neither can tell", d((0, 49, 51), (0, 49, 51)), "the limit goes back: too little to tell")

print("all pass" if not bad else f"{bad} failures")
sys.exit(bool(bad))
