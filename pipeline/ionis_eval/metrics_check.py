"""The second, minimal implementation of the headline scores (workflow §5b).

Deliberately plain Python over lists, written from the definitions and sharing no code with `metrics`, so a
mistake in one is not repeated in the other. It validates its own inputs: a checker that scores a missing
prediction as perfect certifies the very failure it exists to catch. Slow by design: it rechecks a sample,
never a whole run.
"""

import math


def _rows(*xs):
    cols = [[float(v) for v in x] for x in xs]
    n = len(cols[0])
    if n == 0 or any(len(c) != n for c in cols):
        raise ValueError("every input needs the same, nonzero number of rows")
    if not all(math.isfinite(v) for c in cols for v in c):
        raise ValueError("non-finite input")
    return cols


def brier(p, y):
    p, y = _rows(p, y)
    if any(not 0 <= a <= 1 for a in p) or any(b not in (0.0, 1.0) for b in y):
        raise ValueError("probabilities in [0, 1], outcomes 0 or 1")
    return sum((a - b) ** 2 for a, b in zip(p, y)) / len(p)


def brier_terms(p, y, bins=10):
    if not isinstance(bins, int) or bins < 1:
        raise ValueError("bins must be a positive integer")
    p, y = _rows(p, y)
    brier(p, y)
    groups = {}
    for a, b in zip(p, y):
        k = 0                                  # the last edge j/bins at or below the forecast
        while k + 1 < bins and (k + 1) / bins <= a:
            k += 1
        groups.setdefault(k, []).append((a, b))
    n = len(p)
    base = sum(y) / n
    rel = res = 0.0
    for rows in groups.values():
        m = len(rows)
        fp = sum(r[0] for r in rows) / m
        fo = sum(r[1] for r in rows) / m
        rel += m * (fp - fo) ** 2
        res += m * (fo - base) ** 2
    return {"reliability": rel / n, "resolution": res / n, "uncertainty": base * (1 - base)}


def db_error(predicted, measured):
    predicted, measured = _rows(predicted, measured)
    d = [a - b for a, b in zip(predicted, measured)]
    n = len(d)
    bias = sum(d) / n
    sd = math.sqrt(sum((x - bias) ** 2 for x in d) / (n - 1)) if n > 1 else None
    return {"bias_db": bias, "sd_db": sd, "rmse_db": math.sqrt(sum(x * x for x in d) / n)}


def pearson(x, y):
    x, y = _rows(x, y)
    if all(a == x[0] for a in x) or all(b == y[0] for b in y):
        raise ValueError("constant input")
    mx, my = sum(x) / len(x), sum(y) / len(y)
    sx = math.sqrt(sum((a - mx) ** 2 for a in x))
    sy = math.sqrt(sum((b - my) ** 2 for b in y))
    return sum(((a - mx) / sx) * ((b - my) / sy) for a, b in zip(x, y))


def crps_gaussian(mu, sigma, y):
    mu, sigma, y = _rows(mu, sigma, y)
    if any(s <= 0 for s in sigma):
        raise ValueError("sigma must be positive")
    total = 0.0
    for m, s, v in zip(mu, sigma, y):
        z = (v - m) / s
        cdf = 0.5 * (1 + math.erf(z / math.sqrt(2)))
        pdf = math.exp(-0.5 * z * z) if math.isfinite(z) else 0.0
        total += (v - m) * (2 * cdf - 1) + s * (2 * pdf / math.sqrt(2 * math.pi) - 1 / math.sqrt(math.pi))
    return total / len(y)


def crps_quantiles(quantile_rows, y):
    """From the midpoint grid of len(row) levels, the pinball loss summed level by level."""
    (y,) = _rows(y)
    if len(quantile_rows) != len(y):
        raise ValueError("one row of quantiles per outcome")
    rows = [[float(q) for q in row] for row in quantile_rows]
    width = len(rows[0])
    for row in rows:
        if len(row) != width or width == 0:
            raise ValueError("every row needs the same, nonzero number of quantiles")
        if not all(math.isfinite(q) for q in row) or any(b < a for a, b in zip(row, row[1:])):
            raise ValueError("quantiles must be finite and non-decreasing")
    quantile_rows = rows
    total = 0.0
    for row, v in zip(quantile_rows, y):
        k = len(row)
        for j, q in enumerate(row):
            t = (j + 0.5) / k
            total += 2 * (t * (v - q) if v >= q else (1 - t) * (q - v)) / k
    return total / len(y)


def coverage(lower, upper, y):
    lower, upper, y = _rows(lower, upper, y)
    inside = 0
    for lo, hi, v in zip(lower, upper, y):
        if lo > hi:
            raise ValueError("lower above upper")
        if lo <= v <= hi:
            inside += 1
    return inside / len(y)
