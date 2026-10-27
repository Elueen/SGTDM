"""
Fig. 4: human lane-change frequency against the mean predicted probability of each model in
bins of three context variables (highD and NGSIM), from tables/behaviour_<dataset>.csv.

  python fig_behaviour_paper.py --out figures/fig_behaviour.pdf
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

COL = {"sgtdm": "#0072B2", "mlp": "#D55E00", "static_qre": "#E69F00"}
LAB = {"sgtdm": "SGTDM", "mlp": "MLP", "static_qre": "Static-QRE"}
CTX = [("ttc_c", "current-lane front TTC (s)"),
       ("dhw_r", "target-lane rear DHW (m)"),
       ("dv_tar", "target-lane speed adv. (m/s)")]


def bin_label(b):
    lo, hi = [float(v) for v in b.strip("()[]").split(",")]

    def f(v):
        return f"{v:g}".replace("-", "−")

    if -1 < lo <= -0.001:
        return f"≤ {f(hi)}"
    if lo <= -14:
        return f"< {f(hi)}"
    if hi >= 200:
        return f"> {f(lo)}"
    return f"{f(lo)} to {f(hi)}" if lo < 0 else f"{f(lo)}–{f(hi)}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", default="tables")
    ap.add_argument("--out", default="figures/fig_behaviour.pdf")
    a = ap.parse_args()

    plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.6})
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.6))
    for i, ds in enumerate(["highd", "ngsim"]):
        d = pd.read_csv(f"{a.tables}/behaviour_{ds}.csv")
        for j, (ctx, xl) in enumerate(CTX):
            ax = axes[i][j]
            s = d[(d.run == "sgtdm") & (d.variable == ctx)]
            x = np.arange(len(s))
            ax.plot(x, 100 * s.human_rate.to_numpy(), "-o", color="0.25", lw=1.6, ms=4, label="human drivers")
            for run in ["sgtdm", "mlp", "static_qre"]:
                r = d[(d.run == run) & (d.variable == ctx)]
                if r.empty:
                    continue
                ax.plot(x, 100 * r.model_mean_p.to_numpy(), "--o", color=COL[run], lw=1.2, ms=3, label=LAB[run])
            ax.set_yscale("log")
            ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
            ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            ax.set_xticks(x)
            ax.set_xticklabels([bin_label(b) for b in s.bin], rotation=30, ha="right")
            ax.grid(axis="y", color="0.9", lw=0.5)
            ax.set_axisbelow(True)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            if j == 0:
                ax.set_ylabel(("highD" if ds == "highd" else "NGSIM") + "\nLC rate / mean $p$ (% of windows)")
            if i == 1:
                ax.set_xlabel(xl)
            if i == 0:
                ax.set_title(xl, fontsize=8.5)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.01))
    plt.tight_layout(h_pad=0.8, w_pad=0.8, rect=(0, 0.05, 1, 1))
    plt.savefig(a.out, dpi=300)
    plt.savefig(a.out.replace(".pdf", ".png"), dpi=200)
    print("saved", a.out)


if __name__ == "__main__":
    main()
