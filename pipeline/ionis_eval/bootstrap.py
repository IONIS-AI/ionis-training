"""Confidence intervals for scores and paired differences (workflow §11.8).

Spots are not independent: one weather episode, one transmitter, one receiver or one path appears in many rows,
and those dependences are crossed. So intervals come from a **multi-way (pigeonhole) bootstrap** (Owen 2007, Annals
of Applied Statistics 1; Owen and Eckles 2012): each level of each factor (weather episode, transmitter group,
receiver group, path) gets an independent Poisson(1) weight per replicate, and a row's weight is the product of its
factors' weights. Paired differences reuse the same weights for both models, so shared difficulty cancels.

Effective sample size is reported as n × (iid variance of the mean) / (bootstrap variance of the mean): how many
independent rows the data are worth for that score.
"""

import numpy as np
import pandas as pd

EPISODE_DAYS = 5     # ionospheric weather decorrelates over 3–7 days (§11.2)
MIN_LEVELS = 10      # a factor with fewer independent levels cannot carry its share of the uncertainty


def episodes(days, length=EPISODE_DAYS):
    """Contiguous weather episodes: consecutive blocks of `length` UTC days from the first day."""
    if type(length) is not int or length < 1:
        raise ValueError("length must be a positive whole number of days")
    d = pd.to_datetime(pd.Series(days), utc=True).dt.floor("D")
    return ((d - d.min()).dt.days // length).to_numpy()


def _codes(factors):
    if not factors:
        raise ValueError("name at least one factor (e.g. episode, tx group, rx group, path)")
    out = []
    for f in factors:
        codes, _ = pd.factorize(pd.Series(f), use_na_sentinel=True)
        if (codes < 0).any():
            raise ValueError("a factor has a missing value: every row needs its episode, stations and path")
        out.append(codes)
    n = len(out[0])
    if n == 0 or any(len(c) != n for c in out):
        raise ValueError("every factor needs the same, nonzero number of rows")
    return out


def _weights(codes, rng):
    w = np.ones(len(codes[0]))
    for c in codes:
        w *= rng.poisson(1.0, c.max() + 1)[c]
    return w


def interval(losses, factors, reps=1000, seed=0, level=0.95, reference=None, min_levels=MIN_LEVELS):
    """A score's point value and its bootstrap interval.

    `losses`: per-row loss of the model (a Brier term, a squared dB error, a CRPS value ...); the score is their
    mean. With `reference` (the same rows' losses for a reference, e.g. climatology), the statistic is the skill
    score 1 − mean(loss) / mean(reference) instead, each replicate using the same weights for both.
    Returns point, low, high, reps, n and effective n. Replicates whose weights are all zero are redrawn. For a
    skill score, a replicate whose reference loss is zero gives −inf if the model's loss is positive (no skill can
    be worse) and is counted as `undefined` if both are zero. If any factor has fewer than `min_levels` levels, the
    data hold too few independent units for an interval: `estimable` is False and low, high and effective n are
    NaN, never a confident-looking number."""
    x = np.asarray(losses, dtype=float)
    r = None if reference is None else np.asarray(reference, dtype=float)
    if x.size == 0 or not np.isfinite(x).all() or (r is not None and (r.shape != x.shape or not np.isfinite(r).all())):
        raise ValueError("losses (and reference) must be finite and the same length")
    codes = _codes(factors)
    if len(codes[0]) != x.size:
        raise ValueError("factors and losses differ in length")
    if not 0 < level < 1 or type(reps) is not int or reps < 100:
        raise ValueError("level in (0, 1), and at least 100 replicates")

    def stat(w):
        m = np.dot(w, x) / w.sum()
        if r is None:
            return m
        mr = np.dot(w, r) / w.sum()
        if mr > 0:
            return 1 - m / mr
        return -np.inf if m > 0 else np.nan        # zero reference: no skill can be worse; 0/0 is undefined

    point = stat(np.ones(x.size))
    if r is not None and not np.isfinite(point):
        raise ValueError("the reference loss is not positive on these rows: skill is undefined")
    levels = [int(c.max()) + 1 for c in codes]
    base = {"point": float(point), "reps": reps, "n": int(x.size), "levels": levels}
    if min(levels) < min_levels:
        return dict(base, low=float("nan"), high=float("nan"), n_effective=float("nan"), undefined=0, estimable=False)
    rng = np.random.default_rng(seed)
    vals, undefined = [], 0
    while len(vals) + undefined < reps:
        w = _weights(codes, rng)
        if w.sum() == 0:
            continue
        v = stat(w)
        if np.isnan(v):
            undefined += 1
        else:
            vals.append(v)
    vals = np.asarray(vals)
    tail = (1 - level) / 2
    if undefined > tail * reps:          # too many 0/0 draws to place the interval's quantiles
        return dict(base, low=float("nan"), high=float("nan"), n_effective=float("nan"), undefined=undefined,
                    estimable=False)
    # an order statistic, never an interpolation: a −inf draw gives a −inf bound, not NaN
    lo, hi = np.quantile(vals, [tail, 1 - tail], method="inverted_cdf")
    # effective n from the statistic's own variance: for a skill score, the ratio's influence values carry the
    # reference's variation too (delta method), so a clustered reference shows up in n_effective
    if r is None:
        infl = x
    else:
        mx, mr = x.mean(), r.mean()
        infl = (x - (mx / mr) * r) / mr
    var_boot = np.var(vals, ddof=1) if np.isfinite(vals).all() and vals.size > 1 else float("nan")
    var_iid = np.var(infl, ddof=1) / x.size if x.size > 1 else 0.0
    n_eff = x.size * var_iid / var_boot if np.isfinite(var_boot) and var_boot > 0 else float("nan")
    return dict(base, low=float(lo), high=float(hi), n_effective=float(min(n_eff, x.size)) if np.isfinite(n_eff) else n_eff,
                undefined=undefined, estimable=True)


def paired_difference(losses_a, losses_b, factors, reps=1000, seed=0, level=0.95):
    """Mean(loss_a) − mean(loss_b) on the same rows, with the same bootstrap weights for both (§11.8: models are
    compared by paired differences). Negative means model a has the lower loss."""
    a, b = np.asarray(losses_a, dtype=float), np.asarray(losses_b, dtype=float)
    if a.shape != b.shape:
        raise ValueError("the two models must be scored on the same rows")
    return interval(a - b, factors, reps=reps, seed=seed, level=level)
