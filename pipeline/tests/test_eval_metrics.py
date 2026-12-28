"""Known answers for ionis_eval.metrics, and agreement with the independent recomputation.

Run from pipeline/:  uv run python tests/test_eval_metrics.py
Each answer below was worked by hand from the definition, not taken from the code under test.
"""

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ionis_eval import metrics as M, metrics_check as C  # noqa: E402

failures = []


def check(name, got, want, tol=1e-9):
    ok = (got is None and want is None) or (got is not None and want is not None and abs(got - want) <= tol)
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {got} (want {want})")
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


# Brier: perfect, and the climatological coin
check("brier perfect", M.brier([1, 0, 1], [1, 0, 1]), 0.0)
check("brier 0.5 everywhere", M.brier([0.5] * 4, [1, 0, 1, 0]), 0.25)

# Decomposition. 10 forecasts of 0.2 with 2 events, 10 of 0.8 with 8 events:
# reliable (REL 0), base rate 0.5 (UNC 0.25), RES = (0.3² + 0.3²) / 2 = 0.09, BS = 0.16 exactly.
p = [0.2] * 10 + [0.8] * 10
y = [1, 1] + [0] * 8 + [1] * 8 + [0, 0]
d = M.brier_decomposition(p, y)
check("decomposition brier", d["brier"], 0.16)
check("decomposition reliability", d["reliability"], 0.0)
check("decomposition resolution", d["resolution"], 0.09)
check("decomposition uncertainty", d["uncertainty"], 0.25)
check("decomposition within-bin remainder", d["within_bin"], 0.0)
# Overconfident: forecasts of 0.9 that verify half the time: REL = 0.4² = 0.16, RES 0, UNC 0.25, BS 0.41
d = M.brier_decomposition([0.9] * 4, [1, 0, 1, 0])
check("overconfident reliability", d["reliability"], 0.16)
check("overconfident brier", d["brier"], 0.41)

check("skill: half the reference's score", M.skill(0.1, 0.2), 0.5)
refuses("skill against a perfect reference", lambda: M.skill(0.1, 0.0))
refuses("skill against an infinite reference", lambda: M.skill(1, float("inf")))
refuses("skill of a NaN score", lambda: M.skill(float("nan"), 1))

rd = M.reliability_diagram(p, y)
check("reliability diagram bin 2 count", rd[2]["n"], 10)
check("reliability diagram bin 2 observed", rd[2]["observed"], 0.2)
check("reliability diagram empty bin", rd[5]["observed"], None)
# review finding: 0.29 × 100 = 28.999…, so 0.289 and 0.29 shared bin 28 and resolution read 0 instead of 0.25
d = M.brier_decomposition([0.289, 0.29], [0, 1], bins=100)
check("bin edge: 0.29 opens its own bin, resolution", d["resolution"], 0.25)
check("bin edge, checker", C.brier_terms([0.289, 0.29], [0, 1], bins=100)["resolution"], 0.25)
check("p = 1.0 lands in the last bin", M.reliability_diagram([1.0], [1])[9]["n"], 1)
refuses("zero bins", lambda: M.brier_decomposition([0.5], [1], bins=0))

# dB: predicted minus measured of (+2, −2, +3, +1): bias 1, deviations (1, −3, 2, 0) so SD √(14/3), RMSE √(18/4)
e = M.db_error([2, -2, 3, 1], [0, 0, 0, 0])
check("db bias", e["bias_db"], 1.0)
check("db sd", e["sd_db"], math.sqrt(14 / 3))
check("db rmse", e["rmse_db"], math.sqrt(4.5))
# review finding: one row has no sample SD (P.1148-1 divides by n − 1)
check("db sd of one row is undefined", M.db_error([2], [0])["sd_db"], None)
check("db sd of one row, checker", C.db_error([2], [0])["sd_db"], None)

# Correlation: perfectly linear, anti-linear, and constant (undefined)
check("pearson linear", M.pearson([1, 2, 3], [2, 4, 6]), 1.0)
check("pearson anti", M.pearson([1, 2, 3], [3, 2, 1]), -1.0)
refuses("pearson with a constant side", lambda: M.pearson([1, 1, 1], [1, 2, 3]))
# review round 2: a constant 0.1 has a rounded mean, so centring faked variance and read r = 1
refuses("pearson constant 0.1", lambda: M.pearson([0.1] * 3, [0.1] * 3))
refuses("pearson constant 0.1, checker", lambda: C.pearson([0.1] * 3, [0.1] * 3))
check("pearson at 1e100, checker", C.pearson([0, 1e100], [0, 1e100]), 1.0, tol=1e-12)
check("pearson at 1e-100, checker", C.pearson([0, 1e-100], [0, 1e-100]), 1.0, tol=1e-12)

# CRPS of N(0, 1) at its mean: 2φ(0) − 1/√π = 0.2336949…
check("crps gaussian at the mean", M.crps_gaussian([0], [1], [0]), 2 / math.sqrt(2 * math.pi) - 1 / math.sqrt(math.pi))
# scales with σ
check("crps gaussian scales with sigma", M.crps_gaussian([0], [3], [0]),
      3 * (2 / math.sqrt(2 * math.pi) - 1 / math.sqrt(math.pi)))
# a point forecast: CRPS → absolute error as σ → 0
check("crps gaussian, tiny sigma = absolute error", M.crps_gaussian([0], [1e-9], [2.5]), 2.5, tol=1e-6)
refuses("crps gaussian with sigma 0", lambda: M.crps_gaussian([0], [0], [0]))
# review finding: sigma 1e-310 overflowed z to infinity and the score with it; the score is |y − μ| = 1
check("crps gaussian, sigma 1e-310, finite", M.crps_gaussian([0], [1e-310], [1]), 1.0, tol=1e-12)
check("crps gaussian, sigma 1e-310, checker", C.crps_gaussian([0], [1e-310], [1]), 1.0, tol=1e-12)

# CRPS from quantiles converges to the closed form: the 100-level midpoint grid of N(0, 1), outcomes spread out
levels = (np.arange(1, 101) - 0.5) / 100
from statistics import NormalDist  # noqa: E402
qs = np.array([NormalDist().inv_cdf(t) for t in levels])
ys = np.linspace(-2, 2, 41)
cq = M.crps_quantiles(levels, np.tile(qs, (ys.size, 1)), ys)
cg = M.crps_gaussian(np.zeros_like(ys), np.ones_like(ys), ys)
check("crps quantiles within 1 % of the closed form", cq / cg, 1.0, tol=0.01)
# a point forecast as quantiles: every level the same value → exactly the absolute error (midpoint rule on a line)
check("crps quantiles, all at one value = absolute error", M.crps_quantiles([1 / 6, 0.5, 5 / 6], [[1, 1, 1]], [3]), 2.0)
# review finding: uneven levels (.1, .2, .9) scored a point forecast 0.8 against a true 1.0; now refused
refuses("crps quantiles off the midpoint grid", lambda: M.crps_quantiles([.1, .2, .9], [[0, 0, 0]], [1]))
refuses("crps quantiles with no levels", lambda: M.crps_quantiles([], [[]], [1]))
refuses("crps quantiles crossed", lambda: M.crps_quantiles([0.25, 0.75], [[2, 0]], [1]))
refuses("crps quantiles non-finite", lambda: M.crps_quantiles([0.5], [[float("inf")]], [1]))

check("coverage, closed interval", M.coverage([0, 0, 0, 0], [1, 1, 1, 1], [0.5, 1, 2, 0]), 0.75)
refuses("coverage with lower above upper", lambda: M.coverage([2], [1], [1]))

# Contingency a=10, b=5, c=5, d=80: POD 2/3, FAR 1/3, F 5/85, Peirce 2/3 − 1/17,
# ETS: a_r = 15·15/100 = 2.25 → (10 − 2.25) / (20 − 2.25) = 7.75 / 17.75
f = [1] * 10 + [1] * 5 + [0] * 5 + [0] * 80
o = [1] * 10 + [0] * 5 + [1] * 5 + [0] * 80
t = M.contingency(f, o)
check("pod", t["pod"], 2 / 3)
check("far (ratio)", t["far"], 1 / 3)
check("peirce", t["peirce"], 2 / 3 - 5 / 85)
check("ets", t["ets"], 7.75 / 17.75)
H, F = 2 / 3, 5 / 85
check("sedi", t["sedi"], (math.log(F) - math.log(H) - math.log(1 - F) + math.log(1 - H))
      / (math.log(F) + math.log(H) + math.log(1 - F) + math.log(1 - H)))
check("sedi undefined with no false alarms", M.contingency([1, 0], [1, 0])["sedi"], None)

# Refusals
refuses("zero rows", lambda: M.brier([], []))
refuses("NaN forecast", lambda: M.brier([float("nan")], [1]))
refuses("length mismatch", lambda: M.db_error([1, 2], [1]))
refuses("probability above 1", lambda: M.brier([1.2], [1]))
refuses("outcome not 0/1", lambda: M.brier([0.5], [2]))
refuses("infinite input", lambda: M.db_error([float("inf")], [0]))

# The checker validates its own inputs (review finding: it scored missing predictions as perfect)
refuses("checker: empty predictions", lambda: C.crps_gaussian([], [], [1]))
refuses("checker: fewer forecasts than outcomes", lambda: C.brier([0, 1], [0]))
refuses("checker: negative sigma", lambda: C.crps_gaussian([0], [-1], [0]))
refuses("checker: NaN", lambda: C.db_error([float("nan")], [0]))
refuses("checker: quantiles, empty row", lambda: C.crps_quantiles([[]], [1]))
refuses("checker: quantiles, crossed", lambda: C.crps_quantiles([[2, 0]], [1]))
refuses("checker: quantiles, NaN", lambda: C.crps_quantiles([[float("nan")]], [1]))
refuses("checker: quantiles, ragged rows", lambda: C.crps_quantiles([[0, 1], [0]], [1, 1]))
refuses("checker: zero bins", lambda: C.brier_terms([0, 1], [0, 1], bins=0))

# Independent recomputation agrees on random data
rng = np.random.default_rng(20261228)
p = rng.uniform(size=5000)
y = (rng.uniform(size=5000) < p).astype(float)
check("check: brier", C.brier(p, y), M.brier(p, y), tol=1e-12)
d, dc = M.brier_decomposition(p, y), C.brier_terms(p, y)
for k in ("reliability", "resolution", "uncertainty"):
    check(f"check: {k}", dc[k], d[k], tol=1e-12)
pr, me = rng.normal(size=5000) * 6, rng.normal(size=5000) * 6
e, ec = M.db_error(pr, me), C.db_error(pr, me)
for k in ("bias_db", "sd_db", "rmse_db"):
    check(f"check: {k}", ec[k], e[k], tol=1e-9)
mu, sg = rng.normal(size=2000), rng.uniform(0.5, 3, size=2000)
check("check: crps gaussian", C.crps_gaussian(mu, sg, me[:2000]), M.crps_gaussian(mu, sg, me[:2000]), tol=1e-9)
check("check: pearson", C.pearson(pr, me), M.pearson(pr, me), tol=1e-12)
lv = (np.arange(1, 20) - 0.5) / 19
qr = np.sort(rng.normal(size=(500, 19)), axis=1)
check("check: crps quantiles", C.crps_quantiles(qr.tolist(), me[:500]), M.crps_quantiles(lv, qr, me[:500]), tol=1e-9)
lo, hi = pr[:2000] - 3, pr[:2000] + 3
check("check: coverage", C.coverage(lo, hi, me[:2000]), M.coverage(lo, hi, me[:2000]), tol=0)

print(f"\n{len(failures)} failures" if failures else "\nall pass")
sys.exit(1 if failures else 0)
