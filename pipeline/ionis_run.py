#!/usr/bin/env python3
"""
ionis_run.py — the one training entry point (planning/IONIS-TRAINING-WORKFLOW.md, ionis-devel).

Started only through the `ionis-run` wrapper, which checks the git tree is clean, keeps the Mac awake and
copies the finished run folder to backed-up storage. This file does the data, training, scoring and report.

What it guarantees for every run (workflow section in brackets):
  - inputs frozen and recorded: data files verified by SHA-256, the commit, the lockfile, backend and versions (§3)
  - the sample and the split come from fixed seeds; the split is saved as a file (§3, §4)
  - the model's constraints are checked before training, on every optimizer update, and after every restore (§2, §5b)
  - the whole dataset lives on the GPU; batches are slices of a seeded permutation; no per-row loader (§9)
  - one checkpoint per epoch, written atomically, with everything needed to resume (§7b)
  - metrics refuse to report on zero rows, are labelled, and the headline figures are recomputed independently (§5, §5b)
  - every validation prediction is saved with its row ID (§6)

The model, features, constraints and optimizer groups are V22's own code (versions/common/train_common.py);
only data loading and the loop are new.
"""
import argparse
import datetime as dt
import hashlib
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "0")  # a silent CPU fallback changes speed and numerics (§7b)

import duckdb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from safetensors.torch import save_file as save_safetensors

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "versions"))
sys.path.insert(0, str(REPO / "versions" / "common"))
from common.train_common import (  # noqa: E402  (V22's own code)
    IonisGate, clamp_sidecars, engineer_features, get_optimizer_groups, init_defibrillator,
)

from ionis_extract import preflight as data_preflight  # noqa: E402

MIN_TORCH = (2, 14)
CLAMP_LO, CLAMP_HI = 0.5, 2.0


def log(msg, fh=None):
    line = f"{dt.datetime.now(dt.timezone.utc).strftime('%H:%M:%S')} | {msg}"
    print(line, flush=True)
    if fh:
        fh.write(line + "\n")
        fh.flush()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_bytes(path, data):
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_write_json(path, obj):
    atomic_write_bytes(path, json.dumps(obj, indent=2, sort_keys=True).encode())


def atomic_torch_save(path, obj):
    tmp = Path(str(path) + ".tmp")
    torch.save(obj, tmp)
    with open(tmp, "rb") as f:
        os.fsync(f.fileno())
    os.replace(tmp, path)


# ── Preflight ───────────────────────────────────────────────────────────────────────────────────────────

def preflight(cfg, recipe, data_root):
    """Refuse to start unless the environment, data and model constraints are what the config says."""
    problems = []
    tv = tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2])
    if tv < MIN_TORCH:
        problems.append(f"PyTorch {torch.__version__} is older than {MIN_TORCH[0]}.{MIN_TORCH[1]}")
    if cfg["backend"] == "mps" and not torch.backends.mps.is_available():
        problems.append("MPS backend not available")
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") not in (None, "0"):
        problems.append("PYTORCH_ENABLE_MPS_FALLBACK must be 0 (no silent CPU fallback)")
    if not os.environ.get("IONIS_GIT_COMMIT"):
        problems.append("IONIS_GIT_COMMIT not set: start runs through the ionis-run wrapper, which checks the tree is clean")
    checksums = {}
    for src in cfg["data"]["sources"]:
        p = data_root / src["file"]
        if not p.exists():
            problems.append(f"missing data file {p}")
            continue
        got = sha256_file(p)
        checksums[src["file"]] = got
        if got != src["sha256"]:
            problems.append(f"checksum mismatch for {src['file']}: {got} != {src['sha256']}")
    m = build_model(recipe, "cpu")
    n = sum(p.numel() for p in m.parameters())
    if n != cfg["expected_params"]:
        problems.append(f"model has {n} parameters, expected {cfg['expected_params']}")
    if not constraints_hold(m):
        problems.append("model constraints do not hold after the Defibrillator initialisation")
    if problems:
        raise SystemExit("Preflight refused:\n  - " + "\n  - ".join(problems))
    return checksums


def preflight_only(cfg, run_dir, logf):
    """Check a V28 configuration's frozen inputs and record the result. Trains nothing."""
    problems = [f"{k} not set: start through the ionis-run wrapper" for k in ("IONIS_GIT_COMMIT", "IONIS_LOCK_SHA256") if not os.environ.get(k)]
    got = None
    try:
        got = data_preflight.check(cfg, REPO / "pipeline" / "configs")
    except ValueError as e:
        problems.append(str(e))
    if problems:
        raise SystemExit("Preflight refused:\n  - " + "\n  - ".join(problems))
    path = run_dir / "manifest.json"
    atomic_write_json(path, {
        "kind": "preflight only: nothing was trained", "config": cfg, "verified": got, "git_commit": os.environ["IONIS_GIT_COMMIT"],
        "lockfile_sha256": os.environ["IONIS_LOCK_SHA256"], "torch": torch.__version__, "numpy": np.__version__, "duckdb": duckdb.__version__,
        "python": platform.python_version(), "os": platform.mac_ver()[0] or platform.platform(), "machine": platform.node(),
        "finished_utc": dt.datetime.now(dt.timezone.utc).isoformat()})
    os.chmod(path, 0o444)
    log("preflight passed: claim, extract, solar, training dates, sealed exclusion, registry check, metrics file", logf)


def build_model(recipe, device):
    mc = recipe["model"]
    m = IonisGate(dnn_dim=mc["dnn_dim"], sidecar_hidden=mc["sidecar_hidden"],
                  sfi_idx=mc["sfi_idx"], kp_penalty_idx=mc["kp_penalty_idx"])
    init_defibrillator(m)
    return m.to(device)


def sidecar_weights(m):
    return [s.fc1.weight for s in (m.sun_sidecar, m.storm_sidecar)] + \
           [s.fc2.weight for s in (m.sun_sidecar, m.storm_sidecar)]


def constraints_hold(m):
    """The V16 constraints the loop maintains: sidecar weights in [0.5, 2.0], fc1 biases frozen."""
    ok = all(bool(((w >= CLAMP_LO) & (w <= CLAMP_HI)).all()) for w in sidecar_weights(m))
    ok = ok and not m.sun_sidecar.fc1.bias.requires_grad and not m.storm_sidecar.fc1.bias.requires_grad
    return ok


def constraint_flag(m):
    """Device-side check with no CPU sync: 1.0 while every sidecar weight is in range, else 0."""
    f = None
    for w in sidecar_weights(m):
        g = ((w >= CLAMP_LO) & (w <= CLAMP_HI)).all().float()
        f = g if f is None else f * g
    return f


# ── Data (deterministic, CPU) ───────────────────────────────────────────────────────────────────────────

COLS = ("tx_grid_4, rx_grid_4, band, hour, month, CAST(floor((month - 1) * 30.5 + 15) AS USMALLINT) AS day_of_year, "
        "median_snr, spot_count, snr_std, reliability, avg_sfi, avg_kp, avg_distance, avg_azimuth")


def load_source(path, where, sample_rows, seed):
    """V22's columns and filter. A sample is chosen by a seeded hash of each row's file position, so the same
    seed always gives the same rows (V22 used ORDER BY rand(), unseeded)."""
    con = duckdb.connect()
    con.execute("SET threads=8")
    rel = f"read_parquet('{path}', file_row_number=true)"
    if sample_rows:
        q = (f"SELECT {COLS}, file_row_number FROM {rel} WHERE {where} "
             f"ORDER BY hash(file_row_number + {int(seed)} * 1000003), file_row_number LIMIT {int(sample_rows)}")
    else:
        q = f"SELECT {COLS}, file_row_number FROM {rel} WHERE {where} ORDER BY file_row_number"
    df = con.execute(q).df()
    con.close()
    return df


def normalize_snr_per_band(df, source, norm_constants):
    """V22's per-source, per-band z-score (versions/v22/train_v22.py), with fixed published constants."""
    snr = df["median_snr"].values.astype(np.float32).copy()
    band = df["band"].values
    for band_str, sources in norm_constants.items():
        mask = band == int(band_str)
        if mask.sum() > 0 and source in sources:
            snr[mask] = (snr[mask] - sources[source]["mean"]) / sources[source]["std"]
    return snr


def build_dataset(cfg, recipe, data_root, logf):
    Xs, ys, ws, ids = [], [], [], []
    for k, src in enumerate(cfg["data"]["sources"]):
        t0 = time.perf_counter()
        df = load_source(data_root / src["file"], cfg["data"]["where"], src["sample_rows"], cfg["data"]["sample_seed"])
        X = engineer_features(df, recipe).astype(np.float32)
        y = normalize_snr_per_band(df, src["norm_source"], recipe["norm_constants_per_band"])
        w = df["spot_count"].values.astype(np.float32)
        w /= w.mean()
        rid = (np.int64(k) << 40) | df["file_row_number"].values.astype(np.int64)  # source + file row = row ID
        up = int(src["upsample"])
        if up > 1:
            X, y, w, rid = np.tile(X, (up, 1)), np.tile(y, up), np.tile(w, up), np.tile(rid, up)
        log(f"  {src['name']:8s} {len(df):>11,} rows -> {len(y):>11,} after x{up}  ({time.perf_counter()-t0:.0f}s)", logf)
        Xs.append(X); ys.append(y); ws.append(w); ids.append(rid)
        del df
    X = np.vstack(Xs); y = np.concatenate(ys).reshape(-1, 1); w = np.concatenate(ws).reshape(-1, 1)
    rid = np.concatenate(ids)
    return X, y, w, rid


def make_split(n, cfg):
    """V22's random split, but seeded and saved: the first 80 % of a seeded permutation train, the rest validate."""
    g = torch.Generator().manual_seed(int(cfg["split"]["split_seed"]))
    perm = torch.randperm(n, generator=g).numpy()
    n_val = int(n * cfg["split"]["val_fraction"])
    return np.sort(perm[: n - n_val]), np.sort(perm[n - n_val:])


# ── Metrics (one implementation, plus an independent recomputation) ────────────────────────────────────

def metrics_device(pred, target, huber_delta, batch):
    """Primary scorer, on the device. Refuses zero rows."""
    n = pred.shape[0]
    if n == 0:
        raise ValueError("refusing to report a metric on zero validation rows")
    crit = nn.HuberLoss(reduction="mean", delta=huber_delta)
    batch_means = [crit(pred[i:i + batch], target[i:i + batch]) for i in range(0, n, batch)]
    v22_val_loss = torch.stack(batch_means).mean()           # V22's figure: mean of per-batch Huber means
    p, t = pred.flatten(), target.flatten()
    pm, tm = p - p.mean(), t - t.mean()
    r = (pm * tm).sum() / torch.sqrt((pm ** 2).sum() * (tm ** 2).sum())
    rmse = torch.sqrt(((p - t) ** 2).mean())
    mean_rmse = torch.sqrt(((t - t.mean()) ** 2).mean())
    return {"n": int(n), "val_loss_huber": float(v22_val_loss), "val_rmse_sqrt_huber": math.sqrt(float(v22_val_loss)),
            "val_rmse_true": float(rmse), "val_pearson": float(r), "rmse_predicting_mean": float(mean_rmse)}


def metrics_independent(pred, target):
    """Second, minimal implementation in float64 numpy, used only to check the primary one (§5b)."""
    p = pred.astype(np.float64).ravel(); t = target.astype(np.float64).ravel()
    if p.size == 0:
        raise ValueError("refusing to report a metric on zero validation rows")
    return {"val_pearson": float(np.corrcoef(p, t)[0, 1]), "val_rmse_true": float(np.sqrt(np.mean((p - t) ** 2)))}


# ── One seed ────────────────────────────────────────────────────────────────────────────────────────────

def run_seed(seed, cfg, recipe, data, run_dir, args, logf):
    Xtr, ytr, wtr, Xva, yva, va_ids = data
    sd = run_dir / f"seed-{seed}"
    sd.mkdir(parents=True, exist_ok=True)
    device = torch.device(cfg["backend"])
    tr = recipe["training"]
    epochs = args.epochs or tr["epochs"]
    B = tr["batch_size"]

    torch.manual_seed(seed)                                   # initial weights generated on the CPU (§9)
    model = build_model(recipe, "cpu").to(device)
    optimizer = optim.AdamW(get_optimizer_groups(model, trunk_lr=tr["trunk_lr"], scaler_lr=tr["scaler_lr"],
                                                 sidecar_lr=tr["sidecar_lr"]), weight_decay=tr["weight_decay"])
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    criterion = nn.HuberLoss(reduction="none", delta=tr["huber_delta"])
    lam = tr["lambda_var"]

    start_epoch, best = 1, {"val_loss_huber": float("inf")}
    ck = sd / "checkpoint.pt"
    if ck.exists():                                           # resume (§7b)
        s = torch.load(ck, map_location="cpu", weights_only=False)
        model.load_state_dict(s["model"]); optimizer.load_state_dict(s["optimizer"])
        scheduler.load_state_dict(s["scheduler"]); torch.set_rng_state(s["cpu_rng"])
        start_epoch, best = s["epoch"] + 1, s["best"]
        if not constraints_hold(model):
            raise SystemExit(f"seed {seed}: constraints do not hold after restoring {ck}")
        log(f"seed {seed}: resumed after epoch {s['epoch']}", logf)

    n_tr = Xtr.shape[0]
    ep_log = open(sd / "epochs.jsonl", "a")
    for epoch in range(start_epoch, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        g = torch.Generator().manual_seed(seed * 100003 + epoch)   # each epoch's shuffle, from the seed (§9)
        perm = torch.randperm(n_tr, generator=g).to(device)
        loss_sum = torch.zeros((), device=device)
        ok = torch.ones((), device=device)
        steps = 0
        for i in range(0, n_tr, B):
            idx = perm[i:i + B]
            bx, by, bw = Xtr[idx], ytr[idx], wtr[idx]
            optimizer.zero_grad(set_to_none=True)
            out, sun_gate, storm_gate = model.forward_with_gates(bx)
            primary = (criterion(out, by) * bw).mean()
            loss = primary - lam * (sun_gate.var() + storm_gate.var())
            loss.backward()
            optimizer.step()
            clamp_sidecars(model)
            ok = ok * constraint_flag(model)                    # checked on every update, no sync (§5b)
            loss_sum += primary.detach()
            steps += 1
        if float(ok) != 1.0:
            raise SystemExit(f"seed {seed}: a constraint was violated during epoch {epoch}")
        scheduler.step()

        model.eval()
        with torch.no_grad():
            pred = torch.cat([model(Xva[i:i + B]) for i in range(0, Xva.shape[0], B)])
            m = metrics_device(pred, yva, tr["huber_delta"], B)
            sfi = float(model.get_sun_effect(200.0 / 300.0, device) - model.get_sun_effect(70.0 / 300.0, device))
            kp = float(model.get_storm_effect(1.0, device) - model.get_storm_effect(0.0, device))
        m.update({"epoch": epoch, "train_loss": float(loss_sum) / steps, "sfi_benefit": sfi, "storm_cost": kp,
                  "seconds": round(time.perf_counter() - t0, 1)})
        ep_log.write(json.dumps(m) + "\n"); ep_log.flush()
        if m["val_loss_huber"] < best["val_loss_huber"]:
            best = dict(m)
            save_safetensors(model.state_dict(), str(sd / "best.safetensors.tmp"))
            os.replace(sd / "best.safetensors.tmp", sd / "best.safetensors")
            np.savez(sd / "val_predictions_best.tmp.npz", row_id=va_ids,
                     pred=pred.float().cpu().numpy().ravel(), target=yva.cpu().numpy().ravel())
            os.replace(sd / "val_predictions_best.tmp.npz", sd / "val_predictions_best.npz")
        atomic_torch_save(ck, {"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                               "scheduler": scheduler.state_dict(), "cpu_rng": torch.get_rng_state(), "best": best})
        log(f"seed {seed} ep {epoch:3d}  train {m['train_loss']:.4f}  val {m['val_loss_huber']:.4f}  "
            f"r {m['val_pearson']:+.4f}  rmse {m['val_rmse_true']:.4f}  sfi {sfi:+.3f}  kp {kp:+.3f}  "
            f"{m['seconds']:.0f}s", logf)
    ep_log.close()

    # Reconcile and recompute (§5b): every validation row has one prediction, matched by ID.
    z = np.load(sd / "val_predictions_best.npz")
    if not (z["row_id"].shape[0] == z["pred"].shape[0] == best["n"] == len(va_ids)) or not np.array_equal(z["row_id"], va_ids):
        raise SystemExit(f"seed {seed}: saved predictions do not reconcile with the validation split")
    ind = metrics_independent(z["pred"], z["target"])
    for k in ("val_pearson", "val_rmse_true"):
        if abs(ind[k] - best[k]) > 1e-3:
            raise SystemExit(f"seed {seed}: {k} disagrees with independent recomputation ({best[k]} vs {ind[k]})")
    best["independent"] = ind
    best["label"] = cfg["split"]["label"]
    best["selection"] = cfg["selection"]
    atomic_write_json(sd / "metrics.json", best)
    return best


# ── Report ──────────────────────────────────────────────────────────────────────────────────────────────

def write_report(run_dir, cfg, results, manifest):
    rec = cfg["recorded"]
    r = np.array([results[s]["val_pearson"] for s in results])
    h = np.array([results[s]["val_rmse_sqrt_huber"] for s in results])
    t = np.array([results[s]["val_rmse_true"] for s in results])
    def band(a):
        return (a.mean() - 2 * a.std(ddof=1), a.mean() + 2 * a.std(ddof=1)) if len(a) > 1 else (a[0], a[0])
    rb, hb = band(r), band(h)
    r_ok = rb[0] <= rec["val_pearson"] <= rb[1]
    h_ok = hb[0] <= rec["val_rmse_sqrt_huber"] <= hb[1]
    lines = [f"# {cfg['name']} — run {manifest['run_id']}", "",
             f"{cfg['purpose']}", "",
             f"- Commit `{manifest['git_commit']}`; data `{cfg['data']['snapshot']}` (checksums verified); "
             f"PyTorch {manifest['torch']} on {manifest['backend']}, macOS {manifest['os']}.",
             f"- Training rows {manifest['n_train']:,}; validation rows {manifest['n_val']:,}. "
             f"Figures are **{cfg['split']['label']}**; epoch selected by {cfg['selection']}.", "",
             "| seed | best epoch | Pearson | √Huber (V22's 'RMSE') | true RMSE | RMSE, predicting the mean | SFI+ | Kp cost |",
             "|---|---|---|---|---|---|---|---|"]
    for s, m in results.items():
        lines.append(f"| {s} | {m['epoch']} | {m['val_pearson']:+.4f} | {m['val_rmse_sqrt_huber']:.4f} | "
                     f"{m['val_rmse_true']:.4f} | {m['rmse_predicting_mean']:.4f} | {m['sfi_benefit']:+.3f} | {m['storm_cost']:+.3f} |")
    lines += ["",
              f"- Pearson over seeds: {r.mean():+.4f} ± {r.std(ddof=1) if len(r) > 1 else 0:.4f}; recorded V22-gamma "
              f"{rec['val_pearson']:+.4f} → {'**within**' if r_ok else '**outside**'} mean ± 2 SD.",
              f"- √Huber over seeds: {h.mean():.4f} ± {h.std(ddof=1) if len(h) > 1 else 0:.4f}; recorded "
              f"{rec['val_rmse_sqrt_huber']:.4f} → {'**within**' if h_ok else '**outside**'} mean ± 2 SD.",
              f"- True RMSE over seeds: {t.mean():.4f} (V22 never reported this; its 'RMSE' was √Huber).", "",
              f"**Gate (recipe reproduction): {'PASS' if (r_ok and h_ok) else 'FAIL'}.** "
              "Physics tests and the 3Y0K check are separate gate items."]
    atomic_write_bytes(run_dir / "report.md", ("\n".join(lines) + "\n").encode())
    return r_ok and h_ok


# ── Main ────────────────────────────────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="IONIS training entry point (use the ionis-run wrapper)")
    ap.add_argument("config")
    ap.add_argument("--runs-dir", default=os.path.expanduser("~/ionis-runs"))
    ap.add_argument("--run-id", help="resume this run")
    ap.add_argument("--seeds", help="comma-separated subset of the config's seeds")
    ap.add_argument("--epochs", type=int, help="override epochs (smoke tests only; labelled in the manifest)")
    ap.add_argument("--fraction", type=float, default=1.0, help="use this fraction of training rows (smoke tests only)")
    ap.add_argument("--preflight-only", action="store_true", help="check a V28 configuration's frozen inputs, record the result, train nothing")
    args = ap.parse_args()

    cfg_path = Path(args.config).resolve()
    cfg = json.loads(cfg_path.read_text())
    if args.preflight_only or "tier_a" in cfg["data"]:
        if not args.preflight_only:
            raise SystemExit("refusing to train: there is no V28 run type yet; use --preflight-only")
        if args.run_id:
            raise SystemExit("a preflight is never resumed: leave --run-id out")
        run_dir = Path(args.runs_dir) / cfg["name"] / dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run_dir.mkdir(parents=True)
        with open(run_dir / "run.log", "a") as logf:
            log(f"preflight of {cfg_path.name}", logf)
            preflight_only(cfg, run_dir, logf)
        print(f"RUN_DIR={run_dir}")
        return
    recipe = json.loads((REPO / cfg["recipe"]).read_text())
    data_root = Path(os.environ.get(cfg["data"]["root_env"], os.path.expanduser(cfg["data"]["root_default"])))
    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else cfg["seeds"]
    smoke = bool(args.epochs) or args.fraction < 1.0

    run_id = args.run_id or (dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + ("-smoke" if smoke else ""))
    run_dir = Path(args.runs_dir) / cfg["name"] / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    logf = open(run_dir / "run.log", "a")
    log(f"run {run_id}  config {cfg_path.name}  seeds {seeds}{'  SMOKE' if smoke else ''}", logf)

    checksums = preflight(cfg, recipe, data_root)
    log("preflight passed: environment, data checksums, model constraints", logf)

    log("building dataset (CPU, deterministic)", logf)
    X, y, w, rid = build_dataset(cfg, recipe, data_root, logf)
    tr_idx, va_idx = make_split(len(y), cfg)
    if args.fraction < 1.0:
        tr_idx = tr_idx[: int(len(tr_idx) * args.fraction)]
    np.savez(run_dir / "split.npz", train_row_index=tr_idx, val_row_index=va_idx)
    if len(va_idx) == 0 or len(tr_idx) == 0:
        raise SystemExit("refusing to train or score on an empty split")

    manifest_path = run_dir / "manifest.json"
    if not manifest_path.exists():                            # written once, never changed (§5b)
        manifest = {
            "run_id": run_id, "config": cfg, "recipe_file": cfg["recipe"], "recipe": recipe,
            "git_commit": os.environ["IONIS_GIT_COMMIT"], "lockfile_sha256": os.environ.get("IONIS_LOCK_SHA256"),
            "data_checksums": checksums, "torch": torch.__version__, "numpy": np.__version__,
            "duckdb": duckdb.__version__, "python": platform.python_version(), "os": platform.mac_ver()[0] or platform.platform(),
            "machine": platform.node(), "backend": cfg["backend"],
            "mps_fallback": os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK"),
            "n_rows": int(len(y)), "n_train": int(len(tr_idx)), "n_val": int(len(va_idx)),
            "split_sha256": sha256_file(run_dir / "split.npz"),
            "smoke": smoke, "epochs_override": args.epochs, "fraction": args.fraction,
            "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        }
        atomic_write_json(manifest_path, manifest)
        os.chmod(manifest_path, 0o444)
    manifest = json.loads(manifest_path.read_text())

    device = torch.device(cfg["backend"])
    t0 = time.perf_counter()
    Xt = torch.from_numpy(X); yt = torch.from_numpy(y); wt = torch.from_numpy(w)
    data = (Xt[tr_idx].to(device), yt[tr_idx].to(device), wt[tr_idx].to(device),
            Xt[va_idx].to(device), yt[va_idx].to(device), rid[va_idx])
    del X, y, w, Xt, yt, wt
    log(f"dataset on {device}: {len(tr_idx):,} train, {len(va_idx):,} val ({time.perf_counter()-t0:.0f}s)", logf)

    results = {}
    for s in seeds:
        results[s] = run_seed(s, cfg, recipe, data, run_dir, args, logf)
    passed = write_report(run_dir, cfg, results, manifest)
    log(f"report written: {run_dir / 'report.md'}  gate {'PASS' if passed else 'FAIL'}", logf)
    print(f"RUN_DIR={run_dir}")


if __name__ == "__main__":
    main()
