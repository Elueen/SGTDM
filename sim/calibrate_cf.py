"""
Calibrate the background traffic (Krauss car-following + LC2013) so that the simulated TTC
statistics match the datasets. Runs LC2013-only simulations for a grid of car-following
parameters and reports frame fractions with TTC < 2 / 3 / 5 s and per-vehicle min-TTC quantiles.

Targets (from the 10 Hz track files, same TTC definition):
  highD : frames TTC<2s 0.01 %, <3s 0.07 %, <5s 0.46 %; per-vehicle minTTC q10/q25/q50 = 9.1/18.6/50.4 s
  NGSIM : frames TTC<2s 0.66 %, <3s 1.72 %, <5s 5.03 %; per-vehicle minTTC q10/q25/q50 = 1.1/2.0/3.6 s

  python sim/calibrate_cf.py --scenario i80 --regimes medium dense --out results/cf_calibration
"""
import os
import sys
import json
import argparse
import itertools
import subprocess
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PY = sys.executable


def ttc_stats(traj_csv):
    d = pd.read_csv(traj_csv, usecols=["id", "ttc_front"])
    t = d["ttc_front"].to_numpy(dtype=float)
    v = np.isfinite(t) & (t > 0)
    t = t[v]
    mn = d.groupby("id")["ttc_front"].min()
    return dict(lt2=100 * np.mean(t < 2), lt3=100 * np.mean(t < 3), lt5=100 * np.mean(t < 5),
                q10=mn.quantile(0.1), q25=mn.quantile(0.25), q50=mn.quantile(0.5), n=len(mn))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="i80")
    ap.add_argument("--regimes", nargs="+", default=["medium", "dense"])
    ap.add_argument("--taus", nargs="+", type=float, default=[1.0, 0.8, 0.6])
    ap.add_argument("--action_steps", nargs="+", type=float, default=[0.1, 0.5, 1.0])
    ap.add_argument("--min_gaps", nargs="+", type=float, default=[2.5, 1.5])
    ap.add_argument("--sigma", type=float, default=0.5)
    ap.add_argument("--out", default="results/cf_calibration")
    ap.add_argument("--max_steps", type=int, default=8000)
    a = ap.parse_args()
    rows = []
    for tau, step, mg in itertools.product(a.taus, a.action_steps, a.min_gaps):
        tag = f"tau{tau}_as{step}_mg{mg}"
        sdir = os.path.join(a.out, "scenarios", tag)
        subprocess.run([PY, os.path.join(HERE, "make_scenarios.py"), "--out", sdir, "--tau", str(tau),
                        "--action_step", str(step), "--min_gap", str(mg), "--sigma", str(a.sigma)],
                       check=True, capture_output=True)
        for regime in a.regimes:
            odir = os.path.join(a.out, "runs", tag, f"{a.scenario}_{regime}")
            if not os.path.exists(os.path.join(odir, "trajectories.csv")):
                subprocess.run([PY, os.path.join(HERE, "closed_loop.py"), "--policy", "lc2013",
                                "--sumocfg", os.path.join(sdir, f"{a.scenario}_{regime}.sumocfg"),
                                "--seed", "0", "--out_dir", odir, "--max_steps", str(a.max_steps)],
                               check=True, capture_output=True)
            st = ttc_stats(os.path.join(odir, "trajectories.csv"))
            m = json.load(open(os.path.join(odir, "metrics.json")))
            rows.append(dict(tag=tag, tau=tau, action_step=step, min_gap=mg, regime=regime, **st,
                             speed=m["avg_speed_mean"], lc_per_km=m["lc_per_km_mean"], collisions=m["collisions"]))
            print(f"{tag:22s} {regime:10s} TTC<2s {st['lt2']:.2f}%  <3s {st['lt3']:.2f}%  <5s {st['lt5']:.2f}%  "
                  f"minTTC q10/q25/q50 {st['q10']:.1f}/{st['q25']:.1f}/{st['q50']:.1f}  speed {m['avg_speed_mean']:.1f}  "
                  f"LC/km {m['lc_per_km_mean']:.2f}  coll {m['collisions']}  nveh {st['n']}", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(a.out, f"cf_calibration_{a.scenario}.csv"), index=False)


if __name__ == "__main__":
    main()
