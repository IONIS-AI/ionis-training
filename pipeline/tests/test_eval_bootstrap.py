"""Known answers and coverage checks for ionis_eval.bootstrap.

Run from pipeline/:  uv run python tests/test_eval_bootstrap.py
"""

import datetime as dt
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ionis_eval import bootstrap as BS  # noqa: E402

failures = []


def check(name, got, want):
    ok = got == want
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {got!r} (want {want!r})")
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


# Episodes: 5-day blocks from the first day
days = [dt.date(2025, 6, 1) + dt.timedelta(days=i) for i in range(12)]
check("episodes", list(BS.episodes(days)), [0] * 5 + [1] * 5 + [2] * 2)
refuses("a zero-length episode", lambda: BS.episodes(days, 0))

rng = np.random.default_rng(1)

# The point estimate is the plain mean; the interval contains it
x = rng.normal(1.0, 1.0, 2000)
f = [np.arange(2000)]
r = BS.interval(x, f, reps=400, seed=3)
check("point = mean", abs(r["point"] - x.mean()) < 1e-12, True)
check("interval contains the point", r["low"] < r["point"] < r["high"], True)
check("iid rows: effective n close to n (±30 %)", 0.7 * 2000 < r["n_effective"] <= 2000, True)
check("same seed, same interval", BS.interval(x, f, reps=400, seed=3) == r, True)

# Clustering: 2,000 rows in 20 clusters with a shared cluster effect → a wider interval, small effective n
cl = np.repeat(np.arange(20), 100)
xc = rng.normal(0, 1, 20)[cl] + rng.normal(0, 0.2, 2000)
naive = BS.interval(xc, [np.arange(2000)], reps=400, seed=4)
clustered = BS.interval(xc, [cl], reps=400, seed=4)
check("clusters widen the interval (×3 at least)", (clustered["high"] - clustered["low"]) > 3 * (naive["high"] - naive["low"]), True)
check("effective n near the number of clusters (< 60)", clustered["n_effective"] < 60, True)

# Crossed factors: a transmitter effect and a receiver effect, neither alone captures both
tx, rxf = np.repeat(np.arange(30), 30), np.tile(np.arange(30), 30)
xx = rng.normal(0, 1, 30)[tx] + rng.normal(0, 1, 30)[rxf] + rng.normal(0, 0.3, 900)
w_tx = BS.interval(xx, [tx], reps=400, seed=5)
w_both = BS.interval(xx, [tx, rxf], reps=400, seed=5)
check("crossed: tx and rx together give a wider interval than tx alone", (w_both["high"] - w_both["low"]) > (w_tx["high"] - w_tx["low"]), True)

# Coverage: true mean 0, 30 clusters of 50; a 90 % interval should cover about 90 % of 200 simulations
cover = 0
for s in range(200):
    rs = np.random.default_rng(100 + s)
    c30 = np.repeat(np.arange(30), 50)
    xs = rs.normal(0, 1, 30)[c30] + rs.normal(0, 1, 1500)
    ri = BS.interval(xs, [c30], reps=200, seed=s, level=0.90)
    cover += ri["low"] <= 0 <= ri["high"]
check("90 % intervals cover the truth 80–97 % of the time", 160 <= cover <= 194, True)

# Skill score: model loss 0.1, reference 0.2 everywhere → skill 0.5 exactly, a zero-width interval
sk = BS.interval(np.full(500, 0.1), [np.arange(500)], reps=200, reference=np.full(500, 0.2))
check("skill point", round(sk["point"], 12), 0.5)
check("skill interval", (round(sk["low"], 12), round(sk["high"], 12)), (0.5, 0.5))
refuses("a reference with zero loss", lambda: BS.interval(np.full(10, 0.1), [np.arange(10)], reps=100, reference=np.zeros(10)))
# Codex: a ratio of weighted means, not a mean of row ratios: model 0.25 everywhere, reference 0.0625 / 0.5625
ref = np.tile([0.0625, 0.5625], 500)
sk2 = BS.interval(np.full(1000, 0.25), [np.arange(1000)], reps=200, reference=ref)
check("skill = 1 − 0.25 / mean(reference) = 1 − 0.25/0.3125 = 0.2", round(sk2["point"], 12), 0.2)
# Codex: a clustered reference shows in n_effective
ep = np.repeat(np.arange(20), 100)
refc = np.where(ep % 2 == 0, 0.0625, 0.5625)
sk3 = BS.interval(np.full(2000, 0.25), [ep], reps=300, seed=2, reference=refc)
check("clustered reference: effective n far below 2,000 (< 100)", sk3["n_effective"] < 100, True)
# Codex: a replicate with a zero reference no longer aborts; it is −inf or counted undefined
ep5 = np.repeat(np.arange(20), 50)
ref5 = np.where(ep5 < 5, 1.0, 0.0)
sk4 = BS.interval(np.full(1000, 0.25), [ep5], reps=1000, seed=0, reference=ref5)
check("a rare zero-reference replicate does not abort", sk4["estimable"], True)
check("and its lower bound is a number or −inf, never NaN", not np.isnan(sk4["low"]) and sk4["low"] <= sk4["point"], True)
# Codex round 2: many −inf replicates → effective n undefined, not a finite number from the survivors
ep1 = np.repeat(np.arange(20), 100)
sk5 = BS.interval(np.full(2000, 0.25), [ep1], reps=1000, seed=0, reference=np.where(ep1 == 0, 1.0, 0.0))
check("an infinite tail: effective n is NaN", np.isnan(sk5["n_effective"]), True)
check("and the lower bound is −inf", sk5["low"] == -np.inf, True)

# Paired differences: a shared hard/easy factor cancels; the difference interval is far narrower than either score's
hard = rng.normal(0, 2, 40)[np.repeat(np.arange(40), 25)]
a = hard + 0.10 + rng.normal(0, 0.05, 1000)
b = hard + 0.20 + rng.normal(0, 0.05, 1000)
cl40 = [np.repeat(np.arange(40), 25)]
pdiff = BS.paired_difference(a, b, cl40, reps=400, seed=6)
sa = BS.interval(a, cl40, reps=400, seed=6)
check("paired difference ≈ −0.10", abs(pdiff["point"] + 0.10) < 0.01, True)
check("paired interval excludes 0", pdiff["high"] < 0, True)
check("pairing removes the shared factor (×10 narrower)", (pdiff["high"] - pdiff["low"]) * 10 < (sa["high"] - sa["low"]), True)
refuses("models scored on different rows", lambda: BS.paired_difference(a, b[:-1], cl40))

# Refusals
refuses("no factors", lambda: BS.interval(x, [], reps=100))
# Codex: one shared cluster is not 1,000 independent rows
deg = BS.interval(np.tile([0.0, 1.0], 500), [np.zeros(1000, dtype=int)], reps=100)
check("one cluster: not estimable", deg["estimable"], False)
check("one cluster: no interval invented", np.isnan(deg["low"]) and np.isnan(deg["n_effective"]), True)
check("but the point is still reported", deg["point"], 0.5)
refuses("a factor with a missing value", lambda: BS.interval([1.0, 2.0], [[1, None]], reps=100))
refuses("non-finite losses", lambda: BS.interval([1.0, float("nan")], [[1, 2]], reps=100))
refuses("too few replicates", lambda: BS.interval(x, f, reps=10))
refuses("factor length differs", lambda: BS.interval(x, [np.arange(10)], reps=100))

print(f"\n{len(failures)} failures" if failures else "\nall pass")
sys.exit(1 if failures else 0)
