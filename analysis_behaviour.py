"""
Behavioural-distribution comparison (Sec. 4.4, Fig. 4) and calibration curves.

For every run directory that holds val_preds.csv, bin the validation windows by a traffic variable and
compare the empirical human lane-change rate with the model's mean predicted probability.

  python analysis_behaviour.py --runs results/offline_natural/highd/sgtdm/seed0 results/offline_natural/highd/mlp/seed0 \
         --out figures/behaviour_highd.png --table tables/behaviour_highd.csv

Output: a figure with one panel per binning variable (front TTC on the current lane, target-lane
rear DHW, speed advantage of the target lane) plus a reliability diagram, and a CSV with the
per-bin numbers (human rate, model mean p, n) for every run.
"""
import os
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BINS = {
    "ttc_c": ("Current-lane front TTC (s)", [0, 2, 4, 6, 10, 20, 50, 200.01]),
    "dhw_r": ("Target-lane rear DHW (m)", [0, 10, 20, 40, 60, 100, 200]),
    "dv_tar": ("Target-lane speed advantage v_f - v_c (m/s)", [-15, -5, -2, 0, 2, 5, 15]),
}


def load_preds(run):
    for name in ("val_preds.csv", "val_preds.csv.gz"):
        p = os.path.join(run, name)
        if os.path.exists(p):
            df = pd.read_csv(p)
            df = df[df["y_e"].isin([0, 1])].copy()
            # speed advantage of the target lane (vlim when a lane has no leader)
            v_f = np.where(df["has_f"] > 0.5, df["v_f"], 33.33)
            v_c = np.where(df["has_c"] > 0.5, df["v_c"], 33.33)
            df["dv_tar"] = v_f - v_c
            # rear DHW only meaningful with a rear vehicle; put "no rear vehicle" into the last bin
            df.loc[df["has_r"] < 0.5, "dhw_r"] = 199.0
            df.loc[df["has_c"] < 0.5, "ttc_c"] = 200.0
            return df, name
    return None, None


def label_of(run):
    parts = run.rstrip("/").split(os.sep)
    return parts[-2] if parts[-1].startswith("seed") else parts[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--table", default=None)
    a = ap.parse_args()

    fig, axes = plt.subplots(1, 4, figsize=(16, 3.6))
    rows = []
    first = True
    for run in a.runs:
        df, src = load_preds(run)
        if df is None:
            print("no predictions in", run)
            continue
        lab = label_of(run)
        for ax, (col, (title, edges)) in zip(axes[:3], BINS.items()):
            b = pd.cut(df[col], edges, include_lowest=True)
            g = df.groupby(b, observed=True)
            human = g["y_e"].mean()
            model = g["p"].mean()
            n = g.size()
            x = np.arange(len(human))
            if first:
                ax.plot(x, human.to_numpy(), "k-o", label="human LC rate")
            ax.plot(x, model.to_numpy(), "--s", label=f"{lab} mean p")
            ax.set_xticks(x)
            ax.set_xticklabels([str(i) for i in human.index], rotation=35, fontsize=7)
            ax.set_title(title, fontsize=9)
            ax.set_ylabel("P(change lane)")
            for i, (hv, mv, nv) in enumerate(zip(human, model, n)):
                rows.append(dict(run=lab, source=src, variable=col, bin=str(human.index[i]), n=int(nv),
                                 human_rate=float(hv), model_mean_p=float(mv)))
        # reliability diagram
        rb = pd.cut(df["p"], np.linspace(0, 1, 11), include_lowest=True)
        g = df.groupby(rb, observed=True)
        axes[3].plot(g["p"].mean(), g["y_e"].mean(), "-o", label=lab)
        first = False
    axes[3].plot([0, 1], [0, 1], "k--", lw=0.8)
    axes[3].set_xlabel("predicted p")
    axes[3].set_ylabel("observed LC rate")
    axes[3].set_title("Reliability diagram", fontsize=9)
    for ax in axes:
        ax.legend(fontsize=7)
    plt.tight_layout()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    plt.savefig(a.out, dpi=200)
    print("saved", a.out)
    if a.table:
        os.makedirs(os.path.dirname(a.table) or ".", exist_ok=True)
        pd.DataFrame(rows).to_csv(a.table, index=False)
        print("saved", a.table)


if __name__ == "__main__":
    main()
