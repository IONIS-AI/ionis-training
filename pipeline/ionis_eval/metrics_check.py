"""The second, minimal implementation of the headline scores (workflow §5b).

Deliberately plain Python over lists, written from the definitions and sharing no code with `metrics`, so a
mistake in one is not repeated in the other. Slow by design: it rechecks a sample, never a whole run.
"""

import math


def brier(p, y):
    p, y = list(map(float, p)), list(map(float, y))
    return sum((a - b) ** 2 for a, b in zip(p, y)) / len(p)


def brier_terms(p, y, bins=10):
    groups = {}
    for a, b in zip(map(float, p), map(float, y)):
        k = min(int(a * bins), bins - 1)
        groups.setdefault(k, []).append((a, b))
    n = len(p)
    base = sum(map(float, y)) / n
    rel = res = 0.0
    for rows in groups.values():
        m = len(rows)
        fp = sum(r[0] for r in rows) / m
        fo = sum(r[1] for r in rows) / m
        rel += m * (fp - fo) ** 2
        res += m * (fo - base) ** 2
    return {"reliability": rel / n, "resolution": res / n, "uncertainty": base * (1 - base)}


def db_error(predicted, measured):
    d = [float(a) - float(b) for a, b in zip(predicted, measured)]
    n = len(d)
    bias = sum(d) / n
    sd = math.sqrt(sum((x - bias) ** 2 for x in d) / (n - 1)) if n > 1 else 0.0
    return {"bias_db": bias, "sd_db": sd, "rmse_db": math.sqrt(sum(x * x for x in d) / n)}


def crps_gaussian(mu, sigma, y):
    total = 0.0
    for m, s, v in zip(mu, sigma, y):
        z = (float(v) - float(m)) / float(s)
        cdf = 0.5 * (1 + math.erf(z / math.sqrt(2)))
        pdf = math.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)
        total += float(s) * (z * (2 * cdf - 1) + 2 * pdf - 1 / math.sqrt(math.pi))
    return total / len(y)
