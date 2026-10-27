"""
Fig. 3: context-dependent regime switch of the learned gate (highD SGTDM, seed 0).
Rows: ego terms, opponent terms, human lane-change rate. Columns: three context variables.

  python fig_regimes_paper.py --table tables/regimes_highd.csv --out figures/fig_regimes.pdf
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

COL = {"safety": "#0072B2", "efficiency": "#E69F00", "comfort": "#009E73", "risk": "#D55E00"}
TERMS = ["safety", "efficiency", "comfort", "risk"]
CTX = [("ttc_c", "current-lane front TTC (s)"),
       ("dv_tar", "target-lane speed advantage (m/s)"),
       ("dhw_r", "target-lane rear DHW (m)")]


def bin_label(b):
    lo, hi = [float(v) for v in b.strip("()[]").split(",")]

    def f(v):
        return f"{v:g}".replace("-", "−")

    if -1 < lo <= -0.001:          # first bin of a non-negative variable
        return f"≤ {f(hi)}"
    if lo <= -14:                  # first bin of the speed advantage
        return f"< {f(hi)}"
    if hi >= 200:
        return f"> {f(lo)}"
    return f"{f(lo)} to {f(hi)}" if lo < 0 else f"{f(lo)}–{f(hi)}"


def style(ax):
    ax.grid(axis="y", color="0.9", lw=0.5)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default="tables/regimes_highd.csv")
    ap.add_argument("--out", default="figures/fig_regimes.pdf")
    a = ap.parse_args()
    d = pd.read_csv(a.table)

    plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.6, "xtick.major.width": 0.5, "ytick.major.width": 0.5})
    fig, axes = plt.subplots(3, 3, figsize=(7.2, 5.6), sharey="row", gridspec_kw=dict(height_ratios=[1, 1, 0.55]))
    for j, (ctx, xl) in enumerate(CTX):
        for i, player in enumerate(["ego", "opp"]):
            ax = axes[i][j]
            for term in TERMS:
                s = d[(d.player == player) & (d.term == term) & (d.context == ctx)]
                ax.plot(range(len(s)), s.share_high.to_numpy(), "-o", color=COL[term], lw=1.4, ms=3.5, label=term)
            ax.set_ylim(-0.02, 1.02)
            ax.set_xticks(range(len(s)))
            ax.set_xticklabels([bin_label(b) for b in s.bin], rotation=30, ha="right")
            style(ax)
            if j == 0:
                ax.set_ylabel(("ego" if player == "ego" else "opponent") + ": share of windows\nin the high-weight regime")
            if i == 0:
                ax.set_title(xl, fontsize=8.5)
        ax = axes[2][j]
        s = d[(d.player == "ego") & (d.term == "safety") & (d.context == ctx)]
        rate = 100 * s.lc_rate.to_numpy()
        ax.bar(range(len(s)), rate, color="0.55", width=0.6)
        ax.set_yscale("log")
        ax.set_ylim(0.3, 100)
        ax.set_xticks(range(len(s)))
        ax.set_xticklabels([bin_label(b) for b in s.bin], rotation=30, ha="right")
        for k, v in enumerate(rate):
            ax.text(k, v * 1.25, f"{v:.1f}" if v < 10 else f"{v:.0f}", ha="center", va="bottom", fontsize=6.5, color="0.3")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        if j == 0:
            ax.set_ylabel("human lane-change\nrate (% of windows)")
        ax.set_xlabel(xl)
    axes[0][0].legend(frameon=False, fontsize=7.5, ncol=2, loc="lower left")
    plt.tight_layout(h_pad=0.6, w_pad=0.8)
    plt.savefig(a.out, dpi=300)
    plt.savefig(a.out.replace(".pdf", ".png"), dpi=200)
    print("saved", a.out)


if __name__ == "__main__":
    main()
