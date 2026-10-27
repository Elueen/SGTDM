"""
Aggregate closed-loop results (<root>/<scenario_regime>/<policy>/seed*/metrics.json) into the
markdown of Tables 15 and 17 (mean +- std over seeds) and a CSV.

  python sim/summarize_sim.py --root results/sim_faithful --out tables/sim_faithful.md
"""
import os
import glob
import json
import argparse
import numpy as np
import pandas as pd

COLS = [("min_ttc_mean", "MinTTC (s)"), ("near_miss_rate_mean", "NMR"), ("ttc_lt_2_mean", "TTC<2s"), ("ttc_lt_3_mean", "TTC<3s"),
        ("rear_ttc_lt_2_mean", "rearTTC<2s"), ("avg_speed_mean", "Speed (m/s)"),
        ("travel_time_mean", "Time (s)"), ("acc_rms_mean", "AccRMS"), ("jerk_rms_mean", "JerkRMS"),
        ("lc_per_km_mean", "LC/km"), ("lc_success_rate", "LC succ."), ("unnecessary_lc_ratio", "Unnec."),
        ("fol_brake_max_mean", "FolBrake"), ("collisions", "Coll.")]
ORDER = ["lc2013", "mobil", "mlp", "nash", "static_qre", "sgtdm_nogate", "sgtdm_no_risk", "sgtdm"]
LABEL = {"lc2013": "LC2013", "mobil": "MOBIL", "mlp": "MLP", "nash": "Nash", "static_qre": "Static-QRE",
         "sgtdm_nogate": "SGTDM w/o gate", "sgtdm_no_risk": "SGTDM w/o risk", "sgtdm": "SGTDM"}


def collect(root):
    rows = []
    for mf in sorted(glob.glob(os.path.join(root, "*", "*", "seed*", "metrics.json"))):
        parts = mf.split(os.sep)
        m = json.load(open(mf))
        rows.append(dict(scenario=parts[-4], policy=parts[-3], seed=parts[-2], **{k: m.get(k) for k, _ in COLS},
                         n_vehicles=m.get("n_vehicles"), lc_total=m.get("lc_total")))
    return pd.DataFrame(rows)


def fmt(mean, std, k):
    if not np.isfinite(mean):
        return "n/a"
    if k in ("near_miss_rate_mean", "ttc_lt_2_mean", "ttc_lt_3_mean", "rear_ttc_lt_2_mean"):
        return f"{100 * mean:.2f} ± {100 * std:.2f} %"
    if k in ("collisions",):
        return f"{mean:.1f}"
    return f"{mean:.2f} ± {std:.2f}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/sim_faithful")
    ap.add_argument("--out", default=None, help="markdown file to write")
    a = ap.parse_args()
    import io, contextlib
    buf = io.StringIO()
    df = collect(a.root)
    if df.empty:
        raise SystemExit("no results")
    df.to_csv(os.path.join(a.root, "all_runs.csv"), index=False)
    with contextlib.redirect_stdout(buf):
      for scen, d in df.groupby("scenario"):
          g = d.groupby("policy")
          mean = g[[k for k, _ in COLS]].mean()
          std = g[[k for k, _ in COLS]].std(ddof=0)
          n = g.size()
          pols = [p for p in ORDER if p in mean.index] + [p for p in mean.index if p not in ORDER]
          print(f"\n## {scen}\n")
          print("| Policy | seeds | " + " | ".join(lbl for _, lbl in COLS) + " |")
          print("|---|---|" + "---|" * len(COLS))
          for p in pols:
              cells = [fmt(mean.loc[p, k], std.loc[p, k], k) for k, _ in COLS]
              print(f"| {LABEL.get(p, p)} | {n[p]} | " + " | ".join(cells) + " |")

    text = buf.getvalue()
    print(text)
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        open(a.out, "w").write(f"# Closed-loop results from `{a.root}` (mean ± std over seeds)\n" + text)
