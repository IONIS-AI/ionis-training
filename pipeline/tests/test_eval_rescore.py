"""The M0 gate script on a synthetic run folder: it passes a faithful record and fails each kind of mismatch.

Run from pipeline/:  uv run python tests/test_eval_rescore.py
"""

import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ionis_eval import metrics as M, rescore as R  # noqa: E402

failures = []


def check(name, got, want):
    ok = got == want
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {got!r} (want {want!r})")
    if not ok:
        failures.append(name)


def make_run(d, n=5000, seeds=2, tamper=None):
    rng = np.random.default_rng(1)
    val = np.sort(rng.choice(20000, size=n, replace=False))
    np.savez(os.path.join(d, "split.npz"), train_row_index=np.arange(10),
             val_row_index=np.append(val, 99999) if tamper == "split_count" else val)
    for s in range(1, seeds + 1):
        sd = os.path.join(d, f"seed-{s}")
        os.makedirs(sd)
        target = rng.normal(0, 1.5, n).astype(np.float32)
        pred = (0.5 * target + rng.normal(0, 1, n)).astype(np.float32)
        ids = val.copy()
        p64, t64 = pred.astype(np.float64), target.astype(np.float64)
        rec = {"n": n, "val_pearson": M.pearson(p64, t64), "val_rmse_true": M.db_error(p64, t64)["rmse_db"],
               "rmse_predicting_mean": M.db_error(np.full(n, t64.mean()), t64)["rmse_db"]}
        if tamper == "metric" and s == 2:
            rec["val_pearson"] += 0.001
        if tamper == "nan" and s == 2:
            rec["val_pearson"] = float("nan")
        if tamper == "recorded_n" and s == 1:
            rec["n"] += 1
        if tamper == "duplicate" and s == 1:
            ids[1] = ids[0]
        if tamper == "short_pred" and s == 1:
            pred = pred[:-1]
        if tamper == "null_recorded" and s == 1:
            rec["val_pearson"] = None
        if tamper == "constant_pred" and s == 1:
            pred = np.zeros_like(pred)
        np.savez(os.path.join(sd, "val_predictions_best.npz"), row_id=ids, pred=pred, target=target)
        with open(os.path.join(sd, "metrics.json"), "w") as f:
            json.dump(rec, f)


WANT = {"split_count": "differ from the split file", "recorded_n": "differs from the recorded n",
        "short_pred": "same length", "nan": "val_pearson", "metric": "val_pearson", "null_recorded": "val_pearson",
        "constant_pred": "cannot be computed"}
for tamper, want in [(None, True), ("metric", False), ("nan", False), ("duplicate", True), ("split_count", False),
                     ("recorded_n", False), ("short_pred", False), ("null_recorded", False), ("constant_pred", False)]:
    with tempfile.TemporaryDirectory() as d:
        run = os.path.join(d, "run")
        os.makedirs(run)
        make_run(run, tamper=tamper)
        out = os.path.join(d, "gate")
        check(f"gate on a run with {tamper or 'nothing'} wrong", R.rescore_run(run, out), want)
        rec = json.load(open(os.path.join(out, "gate.json")))
        check(f"  recorded as passed={want}", rec["passed"], want)
        if tamper in WANT:
            msgs = " ".join(p for r in rec["seeds"] for p in r["problems"])
            check(f"  and the problem is named ({WANT[tamper]!r})", WANT[tamper] in msgs, True)
        if tamper == "duplicate":
            check("  a repeated source row is reported, not failed", rec["seeds"][0]["recomputed"]["repeated_source_rows"], 1)
        try:
            R.rescore_run(run, os.path.join(run, "gate"))
            print("FAIL  a gate record inside the run folder: accepted")
            failures.append("inside")
        except ValueError:
            print("PASS  a gate record inside the run folder: refused")
        try:
            R.rescore_run(run, os.path.join(run, "new", "..", "..", "run", "gate2"))
            print("FAIL  a gate record reaching the run folder through '..': accepted")
            failures.append("dotdot")
        except ValueError:
            print("PASS  a gate record reaching the run folder through '..': refused")
        check("  and no folder was left inside the run", os.path.exists(os.path.join(run, "new")), False)
        try:
            R.rescore_run(run, out)
            print("FAIL  a second gate record into the same folder: accepted")
            failures.append("rewrite")
        except ValueError:
            print("PASS  a second gate record into the same folder: refused")

print(f"\n{len(failures)} failures" if failures else "\nall pass")
sys.exit(1 if failures else 0)
