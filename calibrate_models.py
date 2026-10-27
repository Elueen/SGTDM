"""
Post-hoc scalar calibration of the ego lane-change probability (and the opponent yield
probability) of every trained run: a Platt map  logit(p_cal) = a * logit(p) + b  fitted on the
run's own validation predictions by minimising the NLL. Applied identically to every model, so
closed-loop comparisons are made at calibrated probabilities (the training recipe with class
weights + label smoothing leaves all models under-estimating the human lane-change rate by
roughly a factor 2, see tables/behaviour_*.csv).

  python calibrate_models.py --roots results/offline_natural [--variants sgtdm mlp ...]

Writes <run>/calibration.json = {"ego": {"a":..,"b":..}, "opp": {...}, "before": {...}, "after": {...}}.
sim/closed_loop.py applies it when present.
"""
import os
import sys
import json
import glob
import argparse
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from sgtdm_metrics import all_metrics


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit_platt(p, y):
    z = logit(p)
    y = y.astype(float)

    def nll(theta):
        a, b = theta
        q = 1.0 / (1.0 + np.exp(-(a * z + b)))
        q = np.clip(q, 1e-7, 1 - 1e-7)
        return -np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))

    r = minimize(nll, x0=[1.0, 0.0], method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-7, "maxiter": 2000})
    return float(r.x[0]), float(r.x[1])


def apply(p, a, b):
    return 1.0 / (1.0 + np.exp(-(a * logit(p) + b)))


def calibrate_run(run):
    pv = os.path.join(run, "val_preds.csv")
    if not os.path.exists(pv) and os.path.exists(pv + ".gz"):
        pv = pv + ".gz"
    if not os.path.exists(pv):
        return None
    df = pd.read_csv(pv)
    out = {}
    for player, pcol, ycol in (("ego", "p", "y_e"), ("opp", "q", "y_o")):
        d = df[df[ycol].isin([0, 1])]
        if len(d) < 100 or d[ycol].nunique() < 2:
            continue
        p, y = d[pcol].to_numpy(dtype=float), d[ycol].to_numpy()
        a, b = fit_platt(p, y)
        before = all_metrics(y, p)
        after = all_metrics(y, apply(p, a, b))
        out[player] = dict(a=a, b=b, mean_p_before=float(p.mean()), mean_p_after=float(apply(p, a, b).mean()),
                           rate=float(y.mean()), brier_before=before["brier"], brier_after=after["brier"],
                           ece_before=before["ece"], ece_after=after["ece"], pr_auc=before["pr_auc"])
    with open(os.path.join(run, "calibration.json"), "w") as f:
        json.dump(out, f, indent=1)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", nargs="+", default=["results/offline_natural"])
    ap.add_argument("--variants", nargs="*", default=None)
    a = ap.parse_args()
    rows = []
    for root in a.roots:
        for run in sorted(glob.glob(os.path.join(root, "*", "*", "seed*"))):
            v = run.split(os.sep)[-2]
            if a.variants and v not in a.variants:
                continue
            res = calibrate_run(run)
            if res and "ego" in res:
                e = res["ego"]
                rows.append(dict(dataset=run.split(os.sep)[-3], variant=v, seed=run.split(os.sep)[-1], a=e["a"], b=e["b"],
                                 mean_p_before=e["mean_p_before"], mean_p_after=e["mean_p_after"], rate=e["rate"],
                                 ece_before=e["ece_before"], ece_after=e["ece_after"]))
    t = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(t.groupby(["dataset", "variant"])[["a", "b", "mean_p_before", "mean_p_after", "rate", "ece_before", "ece_after"]].mean().round(4).to_string())
