#!/usr/bin/env python3
"""
score_checkpoints.py — the M0b gate's remaining checks, run on a finished run folder.

For each seed's best checkpoint, and for the published V22-gamma checkpoint as the baseline:
  - the KI7MT operator paths (raw, and with the PhysicsOverrideLayer) and the TST-900 band x time tests, using
    the published ionis-validate test code unchanged, pointed at the checkpoint in-process;
  - the 3Y0K DXpedition: predictions recomputed from the published file, Pearson against observed SNR, by source.

The fixed tests are regression checks, not evidence of skill (workflow §11.10); 3Y0K is a development
diagnostic (plan M0). Writes <run>/gate-checks.json and <run>/gate-checks.md, atomically.

    uv run --frozen --project pipeline python pipeline/score_checkpoints.py <run_dir>
"""
import contextlib
import hashlib
import io
import json
import os
import re
import sqlite3
import sys
from datetime import date
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "0")

import numpy as np
import torch
import ionis_validate
from ionis_validate import _data_path
from ionis_validate.model import (BAND_FREQ_HZ, build_features, grid4_to_latlon, haversine_km, load_model,
                                  solar_elevation_deg)
from ionis_validate.physics_override import apply_override_to_prediction
from ionis_validate.tests import test_ki7mt_override as ki7mt
from ionis_validate.tests import test_tst900_band_time as tst900
from ionis_validate.tests.run_predict import sigma_to_approx_db

ADIF_BAND = {102: "160m", 103: "80m", 104: "60m", 105: "40m", 106: "30m",
             107: "20m", 108: "17m", 109: "15m", 110: "12m", 111: "10m"}
DXE_FILE = Path(os.path.expanduser("~/ionis-data/dxpeditions/3y0k-bouvet-island-2026.sqlite"))
DXE_SHA256 = "926b424c0d59f9d626bb40753b16f17a923eff0fe87c02668761ffe1c89902dc"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def grab(pattern, text, cast=int):
    m = re.search(pattern, text)
    if not m:
        raise SystemExit(f"could not read '{pattern}' from the test output")
    return tuple(cast(g) for g in m.groups())


def run_ki7mt(ckpt):
    ki7mt.V22_CHECKPOINT = str(ckpt)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ki7mt.run_validation(verbose=True)
    out = buf.getvalue()
    raw = grab(r"Raw baseline:\s+(\d+)/(\d+) hard pass", out)
    ovr = grab(r"With override:\s+(\d+)/(\d+) hard pass", out)
    (reg,) = grab(r"Regressions:\s+(\d+)", out)
    (acid,) = grab(r"Raw prediction:\s+([+-]?\d+\.\d+)s", out, float)
    return {"raw_pass": raw[0], "raw_total": raw[1], "override_pass": ovr[0], "override_total": ovr[1],
            "regressions": reg, "acid_raw_sigma": acid}


def run_tst900(ckpt):
    tst900.CHECKPOINT_PATH = str(ckpt)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        try:
            tst900.main()
        except SystemExit:
            pass
    passed, total = grab(r"TALLY (\d+)/(\d+)", buf.getvalue())
    return {"pass": passed, "total": total}


def run_3y0k(ckpt):
    """V22-gamma's predictions for 3Y0K recomputed from the published file, as ionis-validate's predict does."""
    device = torch.device("cpu")
    model, _, _ = load_model(checkpoint_path=str(ckpt), device=device)
    db = sqlite3.connect(f"file:{DXE_FILE}?mode=ro", uri=True)
    start, end = db.execute("SELECT * FROM dxpedition_info").fetchone()[3:5]
    mid = date.fromordinal((date.fromisoformat(start).toordinal() + date.fromisoformat(end).toordinal()) // 2)
    doy = mid.timetuple().tm_yday
    out = {}
    for src, table in (("RBN", "rbn_signatures"), ("PSKR", "pskr_signatures")):
        rows = db.execute(f"SELECT tx_grid_4, rx_grid_4, band, hour, month, median_snr, avg_sfi, avg_kp FROM {table}").fetchall()
        feats, meta, obs = [], [], []
        for tx, rx, band, hour, month, snr, sfi, kp in rows:
            tlat, tlon = grid4_to_latlon(tx)
            rlat, rlon = grid4_to_latlon(rx)
            f = BAND_FREQ_HZ[ADIF_BAND[band]]
            feats.append(build_features(tlat, tlon, rlat, rlon, f, sfi, kp, hour, month, day_of_year=doy,
                                        include_solar_depression=True))
            meta.append((f / 1e6, solar_elevation_deg(tlat, tlon, hour, doy), solar_elevation_deg(rlat, rlon, hour, doy),
                         haversine_km(tlat, tlon, rlat, rlon)))
            obs.append(snr)
        with torch.no_grad():
            raw = model(torch.tensor(np.array(feats), dtype=torch.float32)).squeeze(-1).numpy()
        pred = [sigma_to_approx_db(apply_override_to_prediction(float(s), f, ts, rs, distance_km=d)[0])
                for s, (f, ts, rs, d) in zip(raw, meta)]
        if not obs:
            raise SystemExit(f"3Y0K {src}: zero rows")
        out[src] = {"n": len(obs), "pearson": float(np.corrcoef(np.array(obs, float), np.array(pred, float))[0, 1])}
    db.close()
    return out


def main():
    run_dir = Path(sys.argv[1]).resolve()
    if sha256_file(DXE_FILE) != DXE_SHA256:
        raise SystemExit("3Y0K file checksum mismatch")
    targets = {"V22-gamma (published)": Path(_data_path("ionis_v22_gamma.safetensors"))}
    for sd in sorted(run_dir.glob("seed-*")):
        targets[sd.name] = sd / "best.safetensors"
    results = {}
    for name, ckpt in targets.items():
        print(f"scoring {name} ...", flush=True)
        results[name] = {"checkpoint": str(ckpt), "checkpoint_sha256": sha256_file(ckpt),
                         "ki7mt": run_ki7mt(ckpt), "tst900": run_tst900(ckpt), "3y0k": run_3y0k(ckpt)}
    meta = {"ionis_validate": ionis_validate.__version__, "torch": torch.__version__,
            "3y0k_file_sha256": DXE_SHA256, "results": results}
    tmp = run_dir / "gate-checks.json.tmp"
    tmp.write_text(json.dumps(meta, indent=2, sort_keys=True)); os.replace(tmp, run_dir / "gate-checks.json")

    ref = results["V22-gamma (published)"]
    lines = ["# M0b gate checks: physics tests and 3Y0K", "",
             f"ionis-validate {ionis_validate.__version__} (published tests, unchanged); 3Y0K file verified by SHA-256.",
             "The fixed tests are regression checks, not skill; 3Y0K is a development diagnostic.", "",
             "| checkpoint | KI7MT raw | KI7MT + override | regressions | acid test raw σ | TST-900 | 3Y0K RBN r | 3Y0K PSKR r |",
             "|---|---|---|---|---|---|---|---|"]
    for name, r in results.items():
        k, t, d = r["ki7mt"], r["tst900"], r["3y0k"]
        lines.append(f"| {name} | {k['raw_pass']}/{k['raw_total']} | {k['override_pass']}/{k['override_total']} | "
                     f"{k['regressions']} | {k['acid_raw_sigma']:+.3f} | {t['pass']}/{t['total']} | "
                     f"{d['RBN']['pearson']:+.3f} | {d['PSKR']['pearson']:+.3f} |")
    seeds = {n: r for n, r in results.items() if n.startswith("seed-")}
    ovr_ok = all(r["ki7mt"]["override_pass"] == r["ki7mt"]["override_total"] and r["ki7mt"]["regressions"] == 0
                 for r in seeds.values())
    lines += ["", f"- With the override, every seed passes all KI7MT hard tests with no regressions: "
                  f"**{'yes' if ovr_ok else 'no'}**.",
              f"- Raw KI7MT and TST-900 over seeds, against V22-gamma's {ref['ki7mt']['raw_pass']}/"
              f"{ref['ki7mt']['raw_total']} and {ref['tst900']['pass']}/{ref['tst900']['total']}: see the table; a "
              "statistical reproduction is expected to vary around the published checkpoint, not match it test by test."]
    tmp = run_dir / "gate-checks.md.tmp"
    tmp.write_text("\n".join(lines) + "\n"); os.replace(tmp, run_dir / "gate-checks.md")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
