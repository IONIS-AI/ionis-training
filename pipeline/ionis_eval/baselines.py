"""The reference baselines of the evaluation design: climatology and persistence (workflow §11.6).

Both are fitted the same way for every model they are compared with, from training-period rows only (climatology)
or from the observed previous day (persistence). "Heard or not" uses Tier A trials, non-decodes included and
unknown trials excluded (`heard` NaN); strength uses path loss (P_TX − S) of decoded trials, labelled conditional
on decode.

Rows are a pandas DataFrame; the key columns are named by the caller, so the same code serves known paths and the
pooled cells used for unseen paths and regions.
"""

import math

import numpy as np
import pandas as pd

# fixed physical bands (§11.6): below 90; 90 to under 130; 130 to 170 inclusive; above 170
QUANTILE_LEVELS = (np.arange(1, 21) - 0.5) / 20   # the midpoint grid metrics.crps_quantiles requires


def sfi_band(sfi):
    """0: below 90, 1: 90 to under 130, 2: 130 to 170, 3: above 170 (§11.6). Refuses a missing value."""
    if sfi is None or not math.isfinite(sfi) or sfi < 0:
        raise ValueError(f"not a solar flux value: {sfi!r}")
    return 0 if sfi < 90 else 1 if sfi < 130 else 2 if sfi <= 170 else 3


def season(month, tx_lat, rx_lat, mid_lat):
    """Local hemispheric season (§11.6): 'transequatorial' when the two ends are in different hemispheres;
    otherwise summer (Jun–Aug north, Dec–Feb south), winter (the opposite) or equinox, by the midpoint's
    hemisphere. Never calendar month across hemispheres."""
    if type(month) is not int or not 1 <= month <= 12:
        raise ValueError(f"not a month: {month!r}")
    if (tx_lat >= 0) != (rx_lat >= 0):
        return "transequatorial"
    north = {6: "summer", 7: "summer", 8: "summer", 12: "winter", 1: "winter", 2: "winter"}
    s = north.get(month, "equinox")
    if mid_lat < 0 and s != "equinox":
        s = "winter" if s == "summer" else "summer"
    return s


class Climatology:
    """Decode rate and path-loss distribution per cell, with a fixed chain of coarser cells for sparse ones.

    `chain` lists the key columns of each level, finest first, e.g.
    [["path", "band", "lst", "month", "sfi_band"], ["path", "band", "lst", "season", "sfi_band"],
     ["dist_bin", "band", "lst", "season", "gmlat_band", "sfi_band"], ["band", "lst"], ["band"]].
    A cell is used only if it holds at least `min_n` rows (decided at fit time, frozen with the fit); a row falls to
    the first level whose cell qualifies. Prediction records the level used, so fallbacks are counted, not hidden.
    """

    def __init__(self, chain, min_n=30):
        if not chain or any(not level for level in chain):
            raise ValueError("chain must be a non-empty list of non-empty key lists")
        if type(min_n) is not int or min_n < 1:
            raise ValueError("min_n must be a positive integer")
        self.chain, self.min_n = [list(level) for level in chain], min_n
        self.heard, self.loss = None, None

    def fit(self, rows):
        """Fit on training-period rows only: `heard` (1, 0, or NaN for unknown) and `path_loss` (decoded rows)."""
        need = sorted({c for level in self.chain for c in level} | {"heard", "path_loss"})
        missing = [c for c in need if c not in rows.columns]
        if missing:
            raise ValueError(f"missing columns: {missing}")
        known = rows[rows["heard"].notna()]
        if not set(known["heard"].unique()) <= {0, 1}:
            raise ValueError("heard must be 0, 1 or NaN")
        if known.empty:
            raise ValueError("no known trials to fit on")
        decoded = known[(known["heard"] == 1) & known["path_loss"].notna()]
        self.heard, self.loss = [], []
        for level in self.chain:
            g = known.groupby(level, dropna=False)["heard"].agg(["mean", "size"])
            self.heard.append(g[g["size"] >= self.min_n])
            if decoded.empty:
                self.loss.append(pd.DataFrame())
                continue
            gl = decoded.groupby(level, dropna=False)["path_loss"]
            q = gl.quantile(list(QUANTILE_LEVELS)).unstack()
            stats = pd.concat([gl.mean().rename("mean"), gl.size().rename("size"), q], axis=1)
            self.loss.append(stats[stats["size"] >= self.min_n])
        return self

    def _lookup(self, rows, tables, cols):
        if self.heard is None:
            raise ValueError("fit before predicting")
        n = len(rows)
        vals = np.full((n, len(cols)), np.nan)
        lev = np.full(n, np.nan)
        todo = np.ones(n, dtype=bool)                 # by position: a repeated index label can't leak a value
        for i, (level, table) in enumerate(zip(self.chain, tables)):
            if not todo.any() or table.empty:
                continue
            pos = np.flatnonzero(todo)
            keys = rows.iloc[pos][level]
            idx = pd.MultiIndex.from_frame(keys) if len(level) > 1 else pd.Index(keys[level[0]].to_numpy())
            hit = idx.isin(table.index)
            if not hit.any():
                continue
            vals[pos[hit]] = table.loc[idx[hit], cols].to_numpy(dtype=float)
            lev[pos[hit]] = i
            todo[pos[hit]] = False
        out = pd.DataFrame(vals, columns=cols, index=rows.index)
        out["level"] = lev
        return out

    def predict_heard(self, rows):
        """Per row: `p` (the cell's decode rate) and `level` (which chain level answered; NaN if none did)."""
        out = self._lookup(rows, self.heard, ["mean"])
        return out.rename(columns={"mean": "p"})

    def predict_loss(self, rows):
        """Per row: `mean` path loss (for squared-error scores), the 20 midpoint-grid quantiles (for CRPS), and
        `level`. Conditional on decode, and labelled so wherever it is reported."""
        cols = ["mean"] + list(QUANTILE_LEVELS)
        return self._lookup(rows, self.loss, cols)


def _day(series):
    """One calendar-date representation for both sides, whatever the input: dates, naive or UTC timestamps.
    Timestamps with a zone are taken in UTC."""
    s = pd.to_datetime(series, utc=True)
    return s.dt.date


def persistence(history, targets, keys=("path", "band", "hour"), loss_keys=("path", "band")):
    """The same path's previous day (§11.6): its decode rate in the same hour (`keys`), and its median decoded path
    loss over that whole day (`loss_keys`, no hour).

    `history`: observed rows with the keys, `day` (a date or a timestamp), `heard` (1, 0, NaN) and `path_loss`.
    `targets`: rows with the keys and `day`. A target gets the previous day's values only if that day had known
    trials there (the matched subset); otherwise NaN, never imputed. Returns `rate`, `n` (yesterday's known trials
    in that hour) and `median_loss` per target row, labelled conditional on decode where reported."""
    keys, loss_keys = list(keys), list(loss_keys)
    for df, cols in ((history, keys + ["day", "heard", "path_loss"]), (targets, keys + ["day"])):
        missing = [c for c in cols if c not in df.columns]
        if missing:
            raise ValueError(f"missing columns: {missing}")
    known = history[history["heard"].notna()].assign(day=lambda d: _day(d["day"]))
    rate = known.groupby(keys + ["day"])["heard"].agg(["mean", "size"])
    dec = known[(known["heard"] == 1) & known["path_loss"].notna()]
    med = dec.groupby(loss_keys + ["day"])["path_loss"].median()
    yday = (pd.to_datetime(_day(targets["day"])) - pd.Timedelta(days=1)).dt.date
    r = rate.reindex(pd.MultiIndex.from_frame(targets[keys].assign(day=yday.to_numpy())))
    m = med.reindex(pd.MultiIndex.from_frame(targets[loss_keys].assign(day=yday.to_numpy())))
    return pd.DataFrame({"rate": r["mean"].to_numpy(), "n": r["size"].to_numpy(),
                         "median_loss": m.to_numpy()}, index=targets.index)
