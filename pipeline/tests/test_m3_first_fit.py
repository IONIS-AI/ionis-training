"""first_fit.stan's density against a separate numpy version written from the model document, and its gradient against finite differences, on a small made-up design."""
import math
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
from ionis_m3 import first_fit as F  # noqa: E402


def Phi(x):
    return 0.5 * math.erfc(-x / math.sqrt(2))


def design(g):
    I, J, C = 3, 4, 60
    rx = np.sort(g.integers(0, J, C))
    hour = np.concatenate([np.sort(g.integers(0, 12, (rx == j).sum())) for j in range(J)])
    n = g.integers(1, I + 1, C)
    at = np.repeat(np.arange(C), n)
    tx = np.concatenate([np.sort(g.choice(I, k, replace=False)) for k in n])
    num = lambda v: np.unique(v, return_inverse=True)
    path_keys, path = num(tx * 1000 + rx[at])
    cells, cell = num(path * 24 + hour[at])
    rh, rh_of = num(rx * 1000 + hour)
    pb, pb_of = num(path * 1000 + hour[at] // 3)
    follows = lambda k: np.r_[0, (np.diff(k) == 1).astype(int)]
    N, M, B = len(at), len(cells), len(F.SPREAD)
    dec = g.integers(0, 2, N)
    return {"N": N, "C": C, "I": I, "J": J, "K": len(path_keys), "D": 31, "V": 2, "RH": len(rh), "PB": len(pb), "M": M, "B": B, "from": np.r_[0, np.cumsum(n)] + 1, "rx": rx + 1, "ver": g.integers(1, 3, C),
            "rx_hour": rh_of + 1, "cell": cell + 1, "tx": tx + 1, "day": g.integers(1, 32, N), "path_block": pb_of + 1, "decoded": dec, "y": np.where(dec, np.rint(g.normal(-20, 5, N)), 0.0), "base": g.normal(5, 5, N),
            "X": g.normal(0, 1, (M, B)), "X_sd": F.SPREAD, "cell_path": cells // 24 + 1, "H": g.normal(0, 1, (M, 4)), "rh_follows": follows(rh), "pb_follows": follows(pb)}


def by_hand(d, t):
    """Log density without constants that don't depend on the parameters, and without the Jacobian of the limits."""
    normal = lambda x, s: -0.5 * float(np.sum((np.asarray(x) / s) ** 2))
    k = d["cell_path"] - 1
    A = t["level"] + d["X"] @ (d["X_sd"] * t["beta_raw"]) + t["s_u"] * t["u_raw"][k] + t["s_v"] * (d["H"] * t["v_raw"][k]).sum(1)
    z, e = F.chain(t["z_raw"], d["pb_follows"], t["r_z"], t["s_z"]), F.chain(t["e_raw"], d["rh_follows"], t["r_e"], t["s_e"])
    width = math.sqrt(t["width_raw"] ** 2 + 1 / 12)
    p, q = 1 / (1 + np.exp(3 - t["p_raw"])), 1 / (1 + np.exp(5 - t["q_raw"]))
    total = 0.0
    for c in range(d["C"]):
        j, th, up, heard = d["rx"][c] - 1, t["theta"][d["ver"][c] - 1], 0.0, False
        for n in range(d["from"][c] - 1, d["from"][c + 1] - 1):
            m = d["base"][n] - A[d["cell"][n] - 1] + t["g_tx"][d["tx"][n] - 1] + t["g_rx"][j] - t["s_w"] * t["w_raw"][d["day"][n] - 1] - z[d["path_block"][n] - 1] - e[d["rx_hour"][c] - 1]
            if d["decoded"][n]:
                heard = True
                up += math.log((1 - p[j]) * math.exp(-0.5 * ((d["y"][n] - m) / t["sigma"]) ** 2) / t["sigma"] * Phi((d["y"][n] - th) / width))
            else:
                up += math.log(p[j] + (1 - p[j]) * Phi((th - m) / math.hypot(t["sigma"], width)))
        total += math.log(1 - q[j]) + up if heard else math.log(q[j] + (1 - q[j]) * math.exp(up))
    total += normal(t["level"], 30) + normal(t["g_tx"], 5) + normal(t["g_rx"], 8) + normal(t["theta"] + 29, 2)
    total += sum(normal(t[x], 1) for x in ("beta_raw", "u_raw", "v_raw", "w_raw", "z_raw", "e_raw", "p_raw", "q_raw"))
    total += sum(normal(t[x], s) for x, s in (("s_u", 8), ("s_v", 5), ("s_w", 3), ("s_z", 8), ("s_e", 2), ("sigma", 6), ("width_raw", 2)))
    return total + sum(math.log(t[x]) + math.log(1 - t[x]) for x in ("r_z", "r_e"))


def main():
    import cmdstanpy
    g = np.random.default_rng(7)
    d, m = design(g), F.model()
    zero = lambda n, s: (lambda v: v - v.mean())(g.normal(0, s, n))
    def point():
        s = lambda *n: g.normal(0, 0.3, n)
        return {"level": 8 + g.normal(), "beta_raw": s(d["B"]) / 5, "g_tx": zero(d["I"], 2), "g_rx": zero(d["J"], 2), "u_raw": s(d["K"]), "v_raw": s(d["K"], 4), "w_raw": zero(31, 1), "z_raw": s(d["PB"]), "e_raw": s(d["RH"]),
                **{k: float(g.uniform(1, 4)) for k in ("s_u", "s_v", "s_w", "s_z", "s_e", "sigma", "width_raw")}, "r_z": float(g.uniform(.2, .8)), "r_e": float(g.uniform(.2, .8)), "theta": -25 + s(d["V"]), "p_raw": s(d["J"]), "q_raw": s(d["J"])}
    with tempfile.TemporaryDirectory() as f:
        data = str(Path(f) / "d.json")
        cmdstanpy.write_stan_json(data, d)
        points = [point() for _ in range(6)]
        stan = [float(m.log_prob(t, data=data, jacobian=False, sig_figs=17).iloc[0, 0]) for t in points]
        mine = [by_hand(d, t) for t in points]
        # constants may differ, so differences between points are compared
        a, b = np.diff(stan), np.diff(mine)
        assert np.allclose(a, b, rtol=1e-6, atol=1e-6), (a, b)
        r = m.diagnose(data=data, inits=points[0], epsilon=1e-6, error=1e-3, require_gradients_ok=False)
        worst = np.abs(r["error"]).max()
        assert worst < 1e-3, worst
    print(f"density equal at 6 points, largest gradient error {worst:.1e} over {len(r)} parameters")
    print("all pass")


if __name__ == "__main__":
    main()
