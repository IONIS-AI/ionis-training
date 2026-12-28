"""The scores of the training workflow's evaluation design (ionis-devel planning/IONIS-TRAINING-WORKFLOW.md §11.7).

One implementation, used for every model and every baseline alike, so that V28, the statistical baseline,
climatology, persistence, V22-gamma and VOACAP are scored by the same code. `metrics_check` is the second,
minimal implementation that recomputes the headline figures (§5b).

Every function refuses zero rows and non-finite inputs: a score over nothing, or over infinity, is not a score.
"""

import math

import numpy as np
import torch


def _arrays(*xs):
    out = [np.asarray(x, dtype=np.float64).ravel() for x in xs]
    n = out[0].size
    if n == 0:
        raise ValueError("refusing to score zero rows")
    for a in out:
        if a.size != n:
            raise ValueError(f"length mismatch: {a.size} rows against {n}")
        if not np.isfinite(a).all():
            raise ValueError("refusing to score non-finite inputs")
    return out


def _binary(y):
    if not np.isin(y, (0.0, 1.0)).all():
        raise ValueError("outcomes must be 0 or 1")


def _probability(p):
    if (p < 0).any() or (p > 1).any():
        raise ValueError("probabilities must lie in [0, 1]")


def _bins(p, bins):
    """Equal-width bin of each probability against exact edges b/bins: a forecast on an edge goes to the bin it
    opens (0.29 is in [0.29, 0.30) with 100 bins, though 0.29 × 100 is 28.999…), and 1.0 to the last bin."""
    if not isinstance(bins, int) or bins < 1:
        raise ValueError("bins must be a positive integer")
    edges = np.arange(bins + 1, dtype=np.float64) / bins
    return np.minimum(np.searchsorted(edges, p, side="right") - 1, bins - 1)


# ── Heard or not (Part 1) ──────────────────────────────────────────────────────────────────────────────

def brier(p, y):
    """Mean squared difference between the forecast probability and the 0/1 outcome."""
    p, y = _arrays(p, y)
    _probability(p); _binary(y)
    return float(np.mean((p - y) ** 2))


def brier_decomposition(p, y, bins=10):
    """Murphy's decomposition over equal-width probability bins: BS ≈ reliability − resolution + uncertainty.

    With forecasts that vary inside a bin the identity is not exact; the remainder is returned as
    `within_bin` (Stephenson et al. 2008, Weather and Forecasting 23), so the three terms never silently fail
    to add up.
    """
    p, y = _arrays(p, y)
    _probability(p); _binary(y)
    n = p.size
    idx = _bins(p, bins)
    count = np.bincount(idx, minlength=bins).astype(np.float64)
    sum_p = np.bincount(idx, weights=p, minlength=bins)
    sum_y = np.bincount(idx, weights=y, minlength=bins)
    used = count > 0
    mean_p = sum_p[used] / count[used]
    freq = sum_y[used] / count[used]
    base = float(y.mean())
    rel = float(np.sum(count[used] * (mean_p - freq) ** 2) / n)
    res = float(np.sum(count[used] * (freq - base) ** 2) / n)
    unc = base * (1.0 - base)
    bs = float(np.mean((p - y) ** 2))
    return {"n": n, "brier": bs, "reliability": rel, "resolution": res, "uncertainty": unc,
            "within_bin": bs - (rel - res + unc), "base_rate": base}


def reliability_diagram(p, y, bins=10):
    """Per bin: its range, the mean forecast, the observed frequency and the count (§11.7: with counts)."""
    p, y = _arrays(p, y)
    _probability(p); _binary(y)
    idx = _bins(p, bins)
    rows = []
    for b in range(bins):
        m = idx == b
        k = int(m.sum())
        rows.append({"bin": [b / bins, (b + 1) / bins], "n": k,
                     "mean_forecast": float(p[m].mean()) if k else None,
                     "observed": float(y[m].mean()) if k else None})
    return rows


def skill(score, reference):
    """Skill score 1 − S / S_reference (§11.6): positive beats the reference, 0 matches it.

    Both are losses (lower is better), so the reference must be finite and strictly positive."""
    if not (math.isfinite(score) and math.isfinite(reference)):
        raise ValueError("scores must be finite")
    if reference <= 0:
        raise ValueError("the reference loss must be positive: skill is undefined")
    return 1.0 - score / reference


# ── Signal strength (Part 2) ───────────────────────────────────────────────────────────────────────────

def db_error(predicted, measured):
    """ITU-R P.1148 style: the bias and spread of predicted minus measured, in dB, with the RMSE.

    The spread is the sample SD (n − 1, P.1148-1 §4.2), so one row has none: it is None, never 0."""
    pr, me = _arrays(predicted, measured)
    d = pr - me
    return {"n": int(d.size), "bias_db": float(d.mean()), "sd_db": float(d.std(ddof=1)) if d.size > 1 else None,
            "rmse_db": float(np.sqrt(np.mean(d ** 2)))}


def pearson(x, y):
    """Correlation (the primary cross-source unseen-region score, §11.8). Undefined, and refused, when either
    side is constant."""
    x, y = _arrays(x, y)
    if (x == x[0]).all() or (y == y[0]).all():          # before centring: a rounded mean fakes variance
        raise ValueError("correlation is undefined for a constant input")
    xm, ym = x - x.mean(), y - y.mean()
    sx, sy = np.sqrt(np.sum(xm ** 2)), np.sqrt(np.sum(ym ** 2))
    if sx == 0 or sy == 0:
        raise ValueError("correlation is undefined for a constant input")
    return float(np.sum(xm * ym) / (sx * sy))


def crps_gaussian(mu, sigma, y):
    """Mean CRPS of normal predictive distributions, closed form (Gneiting et al. 2005, MWR 133, eq. 5).

    Written as (y − μ)(2Φ(z) − 1) + σ(2φ(z) − 1/√π) so a tiny σ cannot overflow: z may be infinite, the
    score stays finite and tends to |y − μ|."""
    mu, sigma, y = _arrays(mu, sigma, y)
    if (sigma <= 0).any():
        raise ValueError("sigma must be positive")
    with np.errstate(over="ignore", divide="ignore"):
        z = (y - mu) / sigma
        cdf = torch.special.ndtr(torch.from_numpy(z)).numpy()
        pdf = np.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)
    return float(np.mean((y - mu) * (2 * cdf - 1) + sigma * (2 * pdf - 1 / math.sqrt(math.pi))))


def crps_quantiles(levels, quantiles, y):
    """Mean CRPS from predicted quantiles: CRPS = ∫₀¹ 2·pinball_τ dτ (Gasthaus et al. 2019, eq. 5), by the
    midpoint rule.

    So the levels must be the midpoint grid τ_k = (k − ½)/K, k = 1 … K: equal weights then cover the whole of
    [0, 1] and the sum converges to the CRPS as K grows. Any other set of levels is refused, rather than
    scored with weights that would misrank forecasts. `quantiles` is (n, K), non-decreasing in each row.
    """
    tau = np.asarray(levels, dtype=np.float64).ravel()
    q = np.asarray(quantiles, dtype=np.float64)
    (y,) = _arrays(y)
    k = tau.size
    if k == 0 or not np.isfinite(tau).all() or not np.allclose(tau, (np.arange(1, k + 1) - 0.5) / k, rtol=0, atol=1e-12):
        raise ValueError("levels must be the midpoint grid (k - 0.5)/K, k = 1..K")
    if q.ndim != 2 or q.shape != (y.size, k):
        raise ValueError(f"quantiles must be ({y.size}, {k}), got {q.shape}")
    if not np.isfinite(q).all():
        raise ValueError("refusing to score non-finite quantiles")
    if (np.diff(q, axis=1) < 0).any():
        raise ValueError("quantiles must be non-decreasing across the levels (crossed quantiles)")
    u = y[:, None] - q
    pinball = np.maximum(tau * u, (tau - 1) * u)
    return float(2 * pinball.mean())


def coverage(lower, upper, y):
    """Share of outcomes inside the closed interval [lower, upper]: an 80 % interval should hold about 0.8."""
    lo, hi, y = _arrays(lower, upper, y)
    if (lo > hi).any():
        raise ValueError("lower bound above upper bound")
    return float(np.mean((y >= lo) & (y <= hi)))


# ── Rare openings: the contingency table ───────────────────────────────────────────────────────────────

def contingency(forecast, observed):
    """POD, FAR, ETS, Peirce and SEDI for a yes/no forecast of a rare event (§11.7).

    FAR is the false-alarm *ratio* b/(a+b). SEDI follows Ferro and Stephenson (2011, Weather and Forecasting
    26) and is undefined when the hit rate or the false-alarm rate is 0 or 1; it is then returned as None.
    """
    f, o = _arrays(forecast, observed)
    _binary(f); _binary(o)
    a = float(np.sum((f == 1) & (o == 1)))
    b = float(np.sum((f == 1) & (o == 0)))
    c = float(np.sum((f == 0) & (o == 1)))
    d = float(np.sum((f == 0) & (o == 0)))
    n = a + b + c + d
    out = {"n": int(n), "hits": int(a), "false_alarms": int(b), "misses": int(c), "correct_negatives": int(d)}
    H = a / (a + c) if a + c else None
    F = b / (b + d) if b + d else None
    out["pod"] = H
    out["far"] = b / (a + b) if a + b else None
    ar = (a + b) * (a + c) / n
    out["ets"] = (a - ar) / (a + b + c - ar) if (a + b + c - ar) else None
    out["peirce"] = H - F if H is not None and F is not None else None
    if H is not None and F is not None and 0 < H < 1 and 0 < F < 1:
        lF, lH, l1F, l1H = math.log(F), math.log(H), math.log(1 - F), math.log(1 - H)
        out["sedi"] = (lF - lH - l1F + l1H) / (lF + lH + l1F + l1H)
    else:
        out["sedi"] = None
    return out
