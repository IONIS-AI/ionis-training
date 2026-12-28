"""The M0 gate: the evaluation harness reproduces a recorded run's numbers (plan M0: "the harness runs end to end
and reproduces V22's known numbers").

For each seed of a run folder written by ionis-run, it reads the held-out predictions, checks their count against
the run's split file and recorded n (ionis-run itself verified, when writing, that the ids are exactly its held-out
ids), reports source rows that appear more than once (a recipe that upsamples by copying rows puts copies on both
sides of a random split), recomputes the recorded headline figures with
`ionis_eval.metrics` (and `metrics_check` on a sample), and compares them with what the run recorded. Any row
mismatch, or any figure outside the tolerance, fails the gate. Results go to a new folder; the run folder is only
read.

    uv run python -m ionis_eval.rescore RUN_DIR OUT_DIR
"""

import datetime as dt
import hashlib
import io
import json
import math
import os
import sys

import numpy as np

from . import metrics as M
from . import metrics_check as C

TOLERANCE = 1e-5          # the run scored in float32 on the device; the harness in float64
SAMPLE = 200_000          # rows rechecked by the independent implementation


def _snapshot(path):
    """Read a file once: the bytes that are hashed are the bytes that are scored."""
    with open(path, "rb") as f:
        data = f.read()
    return data, hashlib.sha256(data).hexdigest()


def rescore_seed(seed_dir, val_index, rng):
    """Re-score one seed. Returns (recomputed, recorded, problems, predictions sha256)."""
    data, digest = _snapshot(os.path.join(seed_dir, "val_predictions_best.npz"))
    z = np.load(io.BytesIO(data))
    ids, pred, target = z["row_id"], z["pred"].astype(np.float64), z["target"].astype(np.float64)
    with open(os.path.join(seed_dir, "metrics.json")) as f:
        rec = json.load(f)
    keep = ("n", "val_pearson", "val_rmse_true", "rmse_predicting_mean")
    recorded = {k: rec.get(k) for k in keep}
    problems = []
    if not (ids.ndim == pred.ndim == target.ndim == 1) or not (ids.size == pred.size == target.size):
        problems.append("ids, predictions and targets must be one-dimensional and the same length")
        return {"n": int(ids.size)}, recorded, problems, digest
    if ids.size != val_index.size:
        problems.append(f"held-out rows ({ids.size}) differ from the split file's ({val_index.size})")
    if ids.size != rec["n"]:
        problems.append(f"row count {ids.size} differs from the recorded n {rec['n']}")
    if ids.size == 0:
        problems.append("no held-out rows")
        return {"n": 0}, recorded, problems, digest
    mean_pred = np.full_like(target, target.mean())
    u, counts = np.unique(ids, return_counts=True)
    try:
        got = {"n": int(ids.size), "repeated_source_rows": int((counts > 1).sum()), "max_copies": int(counts.max()),
               "val_pearson": M.pearson(pred, target),
               "val_rmse_true": M.db_error(pred, target)["rmse_db"],
               "rmse_predicting_mean": M.db_error(mean_pred, target)["rmse_db"]}
        s = rng.choice(ids.size, size=min(SAMPLE, ids.size), replace=False)
        check = {"pearson": (C.pearson(pred[s], target[s]), M.pearson(pred[s], target[s])),
                 "rmse": (C.db_error(pred[s], target[s])["rmse_db"], M.db_error(pred[s], target[s])["rmse_db"])}
    except ValueError as e:                       # undefined figures (constant or non-finite predictions)
        problems.append(f"the figures cannot be computed: {e}")
        return {"n": int(ids.size)}, recorded, problems, digest
    for k, (a, b) in check.items():
        if not (math.isfinite(a) and math.isfinite(b)) or abs(a - b) > 1e-9:
            problems.append(f"the independent implementation disagrees on {k}: {a} against {b}")
    for k in ("val_pearson", "val_rmse_true", "rmse_predicting_mean"):
        r = rec.get(k)
        if not (isinstance(r, (int, float)) and math.isfinite(r) and math.isfinite(got[k])) or abs(got[k] - r) > TOLERANCE:
            problems.append(f"{k}: recomputed {got[k]!r}, recorded {r!r}")
    return got, recorded, problems, digest


def rescore_run(run_dir, out_dir, seed=0, source=None):
    """Re-score every seed of `run_dir`; write gate.json and gate.md to a new `out_dir`. Returns True if it passes.
    `source` names the original run folder when `run_dir` is a verified copy (the checksums tie the two)."""
    run_real, out_real = os.path.realpath(run_dir), os.path.realpath(out_dir)
    if os.path.exists(out_real):
        raise ValueError(f"{out_dir} exists: a gate record is written once")
    if out_real == run_real or out_real.startswith(run_real + os.sep):
        raise ValueError("the gate record goes outside the run folder: a run folder is only read")
    split_data, split_sha = _snapshot(os.path.join(run_dir, "split.npz"))
    val_index = np.load(io.BytesIO(split_data))["val_row_index"]
    seeds = sorted(d for d in os.listdir(run_dir) if d.startswith("seed-"))
    if not seeds:
        raise ValueError(f"no seed folders in {run_dir}")
    rng = np.random.default_rng(seed)
    rows, ok = [], True
    for sd in seeds:
        got, rec, problems, digest = rescore_seed(os.path.join(run_dir, sd), val_index, rng)
        ok &= not problems
        rows.append({"seed": sd, "recomputed": got, "recorded": rec, "problems": problems, "predictions_sha256": digest})
    record = {"gate": "M0: the evaluation harness reproduces a recorded run", "passed": bool(ok),
              "run_dir": source or run_dir, "read_from": run_dir,
              "source_verified": source is None,     # a copy: compare these checksums with the original's
              "tolerance": TOLERANCE, "checked_at": dt.datetime.now(dt.timezone.utc).isoformat(),
              "split_sha256": split_sha, "seeds": rows}
    def fmt(v, spec):
        return format(v, spec) if isinstance(v, (int, float)) and v is not None else "—"
    note = ([] if source is None else [f"Read from a copy ({run_dir}); the sha256 checksums in gate.json must equal the "
                                       f"original's.", ""])
    lines = [f"# M0 gate: re-scoring {source or run_dir}", ""] + note + [ f"**{'PASSED' if ok else 'FAILED'}** "
             f"(tolerance {TOLERANCE}; held-out count matches the split file and the recorded n)", "",
             "| seed | n | Pearson (recorded → recomputed) | true RMSE | RMSE, predicting the mean | repeated source rows | problems |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        g, c = r["recomputed"], r["recorded"]
        if "val_pearson" not in g:
            lines.append(f"| {r['seed']} | {g['n']:,} | — | — | — | — | {'; '.join(r['problems'])} |")
            continue
        lines.append(f"| {r['seed']} | {g['n']:,} | {fmt(c['val_pearson'], '+.6f')} → {g['val_pearson']:+.6f} | "
                     f"{fmt(c['val_rmse_true'], '.6f')} → {g['val_rmse_true']:.6f} | "
                     f"{fmt(c['rmse_predicting_mean'], '.6f')} → {g['rmse_predicting_mean']:.6f} | "
                     f"{g['repeated_source_rows']:,} (up to {g['max_copies']}×) | {'; '.join(r['problems']) or 'none'} |")
    # everything is built before anything is written, at the canonical path
    os.makedirs(out_real)
    with open(os.path.join(out_real, "gate.json"), "w") as f:
        json.dump(record, f, indent=2)
    with open(os.path.join(out_real, "gate.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    return ok


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4):
        sys.exit("usage: python -m ionis_eval.rescore RUN_DIR OUT_DIR [ORIGINAL_RUN_DIR]")
    passed = rescore_run(sys.argv[1], sys.argv[2], source=sys.argv[3] if len(sys.argv) == 4 else None)
    print(open(os.path.join(os.path.realpath(sys.argv[2]), "gate.md")).read())
    sys.exit(0 if passed else 1)
