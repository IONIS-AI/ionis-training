"""V28's first fit: rows to Stan, made-up rows at known answers, and the run.

    python -m ionis_m3.first_fit {simulate,fit} ROWS OUT [--seed N] [--every N] [--fault-db X] [--warmup N] [--draws N] [--depth N]

The model is first_fit.stan; its reasons are in ionis-devel, planning/V28-FIRST-FIT.md. What it calls path loss is **effective attenuation** beyond free space: the path's ionosphere with whatever the two antennas do on it.
"""

import json
import math
from pathlib import Path

import numpy as np

from ionis_extract import manifest

KNOTS, WAVES, MHZ, USUAL_NOISE, BLOCK_H = 5, 4, 7.0401, -132.0, 3
HERE = Path(__file__).parent


def spline(x, knots):
    """Natural cubic spline, without its constant: one column less than there are knots."""
    d = lambda k: (np.maximum(x - knots[k], 0) ** 3 - np.maximum(x - knots[-1], 0) ** 3) / (knots[-1] - knots[k])
    return np.stack([x] + [d(k) - d(len(knots) - 2) for k in range(len(knots) - 2)], 1)


def curve(km, hour, fixed):
    """The population columns at a distance and local solar hour. `fixed` holds the knots and the map to columns of mean 0 and spread 1 over the paths."""
    s = (spline(np.log(np.asarray(km, float)), np.array(fixed["knots"])) - fixed["mean"]) @ np.array(fixed["map"])
    near = np.column_stack([np.ones(len(s)), s])
    a = 2 * np.pi * np.asarray(hour, float) / 24
    waves = [f(c * a)[:, None] * near for c in range(1, WAVES + 1) for f in (np.cos, np.sin)]
    return np.column_stack([s, *waves])


SPREAD = np.r_[np.full(KNOTS - 1, 10.0), np.concatenate([np.full(KNOTS, 6.0 / c) for c in range(1, WAVES + 1) for _ in range(2)])]


def build(rows, every=1):
    """(Stan's data, what its numbers stand for). `every` keeps one clock cycle in that many, picked by a scramble of its number: stations send in fixed minutes, so a plain step would drop some whole."""
    import duckdb
    r = duckdb.execute("SELECT * FROM read_parquet(?) WHERE (slot * 7919 % 22343) % ? = 0 ORDER BY rx, slot, tx", [str(rows), every]).fetch_df()
    num = lambda v: np.unique(v, return_inverse=True)
    txs, tx = num(r.tx.to_numpy())
    rxs, rx = num(r.rx.to_numpy())
    slot = r.slot.to_numpy()
    versions, ver = num(r.generation.to_numpy().astype(str))
    path_key = tx * 1000 + rx
    paths, path = num(path_key)
    hour = slot // 30
    first = np.unique(path, return_index=True)[1]
    km = r.km.to_numpy(float)[first]
    # a path's local solar hour at the middle of each hour of the day: the clock hour plus a constant for the month
    gap = (r.mid_solar_hour.to_numpy(float) - (slot % 720) / 30 + 48) % 24
    ang = np.bincount(path, np.exp(2j * np.pi * gap / 24).real), np.bincount(path, np.exp(2j * np.pi * gap / 24).imag)
    shift = np.arctan2(ang[1], ang[0]) / 2 / np.pi * 24
    cells, cell = num(path * 24 + hour % 24)
    cell_path, local = cells // 24, (cells % 24 + 0.5 + shift[cells // 24]) % 24
    knots = np.quantile(np.log(km), (0.02, 0.27, 0.5, 0.73, 0.98))
    s = spline(np.log(km), knots)
    mean = s.mean(0)
    u, d, vt = np.linalg.svd(s - mean, full_matrices=False)
    fixed = {"knots": knots.tolist(), "mean": mean.tolist(), "map": (vt.T / d * math.sqrt(len(km))).tolist()}
    a = 2 * np.pi * local / 24
    rc, which = num(rx * 100_000 + slot)
    start = np.r_[np.flatnonzero(np.r_[True, which[1:] != which[:-1]]), len(r)]
    rh, rh_of = num(rx[start[:-1]] * 1000 + hour[start[:-1]])
    pb, pb_of = num(path * 1000 + hour // BLOCK_H)
    follows = lambda k: np.r_[0, (np.diff(k) == 1).astype(int)]             # keys of one group run on; a gap starts afresh
    noise = r.noise.to_numpy(float)
    usual = np.array([np.median(noise[rx == j]) for j in range(len(rxs))])
    free = 32.45 + 20 * np.log10(MHZ) + 20 * np.log10(km)
    base = r.power.to_numpy(float) - free[path] - (noise - usual[rx] + USUAL_NOISE) - 34
    dec = r.decoded.to_numpy().astype(int)
    data = {"N": len(r), "C": len(rc), "I": len(txs), "J": len(rxs), "K": len(paths), "D": 31, "V": len(versions), "RH": len(rh), "PB": len(pb), "M": len(cells), "B": len(SPREAD),
            "from": start + 1, "rx": rx[start[:-1]] + 1, "ver": ver[start[:-1]] + 1, "rx_hour": rh_of + 1, "cell": cell + 1, "tx": tx + 1, "day": slot // 720 + 1, "path_block": pb_of + 1, "decoded": dec,
            "y": np.where(dec == 1, np.nan_to_num(r.snr.to_numpy(float), nan=0), 0.0), "base": base, "X": curve(km[cell_path], local, fixed), "X_sd": SPREAD, "cell_path": cell_path + 1,
            "cell_hour": cells % 24 + 0.5, "H": np.column_stack([np.cos(a), np.sin(a), np.cos(2 * a), np.sin(2 * a)]), "rh_follows": follows(rh), "pb_follows": follows(pb)}
    names = {"tx": txs.tolist(), "rx": rxs.tolist(), "versions": versions.tolist(), "path_tx": (paths // 1000).tolist(), "path_rx": (paths % 1000).tolist(), "km": km.tolist(), "fixed": fixed, "usual_noise": usual.tolist()}
    return data, names


def chain(raw, follows, r, s):
    out = np.zeros(len(raw))
    for n, x in enumerate(raw):
        out[n] = r * out[n - 1] + math.sqrt(1 - r * r) * s * x if follows[n] else s * x
    return out


def simulate(d, seed, fault_db=0.0):
    """New outcomes on the real design, from known answers. `fault_db`: a daily error in every receiver's noise reading that the model isn't told of, highest at 15 h UTC."""
    g = np.random.default_rng(seed)
    d, z0 = dict(d), lambda n, s: (lambda v: v - v.mean())(g.normal(0, s, n))
    t = {"level": 12.0, "beta_raw": g.normal(0, 0.4, d["B"]), "g_tx": z0(d["I"], 3), "g_rx": z0(d["J"], 5), "s_u": 5.0, "s_v": 2.5, "s_w": 1.5, "s_z": 4.0, "s_e": 1.0, "r_z": 0.5, "r_e": 0.5, "sigma": 4.0, "width_raw": 1.5,
         "theta": -29 + g.normal(0, 1, d["V"]), "p": 1 / (1 + np.exp(3 - g.normal(0, 0.8, d["J"]))), "q": 1 / (1 + np.exp(5 - g.normal(0, 0.8, d["J"])))}
    k = d["cell_path"] - 1
    t["u"], t["v"], t["w"] = g.normal(0, t["s_u"], d["K"]), g.normal(0, t["s_v"], (d["K"], 4)), z0(31, t["s_w"])
    t["at_cell"] = t["level"] + d["X"] @ (d["X_sd"] * t["beta_raw"]) + t["u"][k] + (d["H"] * t["v"][k]).sum(1)
    share = d["decoded"].mean()                                               # the level is set so that about as many are heard as in the real rows
    z, e = chain(g.normal(size=d["PB"]), d["pb_follows"], t["r_z"], t["s_z"]), chain(g.normal(size=d["RH"]), d["rh_follows"], t["r_e"], t["s_e"])
    c = np.repeat(np.arange(d["C"]), np.diff(d["from"]))
    j, v = d["rx"][c] - 1, d["ver"][c] - 1
    m = d["base"] - t["at_cell"][d["cell"] - 1] + t["g_tx"][d["tx"] - 1] + t["g_rx"][j] - t["w"][d["day"] - 1] - z[d["path_block"] - 1] - e[d["rx_hour"][c] - 1]
    if fault_db:
        m = m - fault_db * np.cos(2 * np.pi * ((d["cell_hour"][d["cell"] - 1]) - 15) / 24)
    low, high = -60.0, 60.0
    for _ in range(40):
        mid = (low + high) / 2
        low, high = (mid, high) if (m - mid > t["theta"][v]).mean() > share else (low, mid)
    t["level"] += low
    t["at_cell"] += low
    m = m - low
    y = np.rint(g.normal(m, t["sigma"]))
    reach = np.array([0.5 * math.erfc(-x / math.sqrt(2)) for x in (y - t["theta"][v]) / t["width_raw"]])
    ok = (g.random(d["N"]) < reach) & (g.random(d["N"]) >= t["p"][j]) & ~(g.random(d["C"]) < t["q"][d["rx"] - 1])[c]
    d["decoded"], d["y"] = ok.astype(int), np.where(ok, y, 0.0)
    return d, t


def start(d, seed):
    g = np.random.default_rng(seed)
    s = lambda *n: g.normal(0, 0.05, n)
    return {"level": 30 + g.normal(), "beta_raw": s(d["B"]), "g_tx": s(d["I"]) * 0, "g_rx": s(d["J"]) * 0, "u_raw": s(d["K"]), "v_raw": s(d["K"], 4), "w_raw": s(31) * 0, "z_raw": s(d["PB"]), "e_raw": s(d["RH"]),
            "s_u": 5.0, "s_v": 2.5, "s_w": 1.5, "s_z": 4.0, "s_e": 1.0, "sigma": 5.0, "width_raw": 1.5, "r_z": 0.5, "r_e": 0.5, "theta": -29 + s(d["V"]), "p_raw": s(d["J"]), "q_raw": s(d["J"])}


def model():
    import cmdstanpy
    return cmdstanpy.CmdStanModel(stan_file=str(HERE / "first_fit.stan"), user_header=str(HERE / "rows.hpp"), cpp_options={"STAN_THREADS": True, "CXXFLAGS_OPTIM": "-O3 -march=native"})


def sample(d, out, seed, warmup, draws, threads=5, chains=4, depth=9):
    import cmdstanpy
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    f = out / "data.json"
    cmdstanpy.write_stan_json(str(f), {k: v for k, v in d.items() if k != "cell_hour"})
    return model().sample(data=str(f), chains=chains, parallel_chains=chains, threads_per_chain=threads, seed=seed, iter_warmup=warmup, iter_sampling=draws, max_treedepth=depth, adapt_delta=0.85,
                          inits=[start(d, seed + i) for i in range(chains)], output_dir=str(out), show_progress=False, show_console=True, refresh=10)


SINGLES = ("level", "s_u", "s_v", "s_w", "s_z", "s_e", "sigma", "width_raw", "r_z", "r_e")
AT_KM, HOURS = (500, 1000, 2000, 4000, 8000), np.arange(24) + 0.5


def daily(level, beta, fixed):
    """[draw, distance, hour]: the population curve through the day."""
    x = np.stack([curve(np.full(24, k), HOURS, fixed) * SPREAD for k in AT_KM])
    return np.atleast_1d(level)[:, None, None] + np.einsum("khb,db->dkh", x, np.atleast_2d(beta))


def settled(f, names, fixed):
    """Worst R-hat and smallest effective sample sizes over what is reported, and what the sampler said."""
    import arviz as az
    c = {k: np.moveaxis(f.stan_variable(k).reshape(f.chains, -1, *f.stan_variable(k).shape[1:], order="C"), 0, 0) for k in (*SINGLES, "beta_raw", "at_cell", "g_tx", "g_rx", "p", "q", "theta")}
    c["daily"] = np.stack([daily(a, b, fixed) for a, b in zip(c["level"], c.pop("beta_raw"))])
    v, out = f.method_variables(), {}
    for k, x in c.items():
        r, b, t = (np.asarray(g({"x": x})["x"]) for g in (az.rhat, lambda y: az.ess(y, method="bulk"), lambda y: az.ess(y, method="tail")))
        out[k] = {"r_hat": round(float(r.max()), 4), "over_1.01": round(float((r > 1.01).mean()), 4), "bulk": round(float(b.min())), "tail": round(float(t.min()))}
    return {"reported": out, "divergences": int(v["divergent__"].sum()), "at_depth": round(float((v["treedepth__"] >= v["treedepth__"].max()).mean()), 3), "steps_a_draw": float(v["n_leapfrog__"].mean()),
            "energy": [round(float(np.mean(np.diff(e) ** 2) / np.var(e)), 3) for e in v["energy__"].T]}


def scored(f, t, fixed):
    """How near the truth the fit came."""
    inside = lambda a, x: round(float(((np.quantile(a, 0.05, 0) <= x) & (x <= np.quantile(a, 0.95, 0))).mean()), 3)
    out = {}
    for k in ("at_cell", "g_tx", "g_rx", "p", "q", "theta"):
        a = f.stan_variable(k)
        e = a.mean(0) - t[k]
        out[k] = {"inside_90": inside(a, t[k]), "mean_error": round(float(e.mean()), 3), "rms_error": round(float(np.sqrt((e ** 2).mean())), 3), "largest_error": round(float(np.abs(e).max()), 3)}
    a, b = daily(f.stan_variable("level"), f.stan_variable("beta_raw"), fixed), daily(t["level"], t["beta_raw"], fixed)[0]
    m = a.mean(0)
    gap = (m.argmax(1) - b.argmax(1) + 12) % 24 - 12
    out["daily_by_km"] = {k: {"swing_true": round(float(np.ptp(b[i])), 2), "swing_fitted": round(float(np.ptp(m[i])), 2), "peak_off_h": int(gap[i]), "rms_error_through_the_day": round(float(np.sqrt((((m[i] - m[i].mean()) - (b[i] - b[i].mean())) ** 2).mean())), 2)} for i, k in enumerate(AT_KM)}
    out["singles"] = {k: [round(float(t[k]), 3), round(float(f.stan_variable(k).mean()), 3), round(float(f.stan_variable(k).std()), 3)] for k in SINGLES}
    return out


def main(argv=None):
    import argparse
    import time
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("what", choices=("simulate", "fit"))
    p.add_argument("rows")
    p.add_argument("out")
    for a, v in (("--seed", 1), ("--every", 1), ("--warmup", 600), ("--draws", 600), ("--depth", 9)):
        p.add_argument(a, type=int, default=v)
    p.add_argument("--fault-db", type=float, default=0.0)
    a = p.parse_args(argv)
    d, names = build(a.rows, a.every)
    t = None
    if a.what == "simulate":
        d, t = simulate(d, a.seed, a.fault_db)
    print({k: v for k, v in d.items() if isinstance(v, int)}, "heard", round(float(d["decoded"].mean()), 3), flush=True)
    began = time.time()
    f = sample(d, a.out, a.seed, a.warmup, a.draws, depth=a.depth)
    result = {"what": a.what, "arguments": vars(a), "rows_sha256": manifest.sha256_file(Path(a.rows)), "seconds": round(time.time() - began), "settled": settled(f, names, names["fixed"])}
    if t:
        result["against_the_truth"] = scored(f, t, names["fixed"])
    (Path(a.out) / "names.json").write_text(json.dumps(names))
    (Path(a.out) / "result.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1), flush=True)


if __name__ == "__main__":
    main()
