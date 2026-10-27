"""
Fig. 5: robustness under distribution shift.
(a, b) offline transfer: ego / opponent PR-AUC in-domain against cross-dataset, per model
       (tables/transfer.csv);
(c, d) closed loop: lane changes per km against the hazard multiplier k for two dense scenarios,
       with LC2013 and the human drivers as references (results/sim_faithful, results/sim_scale).

  python fig_robustness_paper.py --out figures/fig_robustness.pdf
"""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MODELS = ["mlp", "nash", "static_qre", "sgtdm_nogate", "sgtdm"]
LABEL = {"mlp": "MLP", "nash": "Nash", "static_qre": "Static-QRE", "sgtdm_nogate": "SGTDM w/o gate",
         "sgtdm": "SGTDM", "sgtdm_no_risk": "SGTDM w/o risk"}
COL = {"mlp": "#D55E00", "nash": "#CC79A7", "static_qre": "#E69F00", "sgtdm_nogate": "#56B4E9",
       "sgtdm": "#0072B2", "sgtdm_no_risk": "#009E73"}
HUMAN_LC_PER_KM = {"highd": 0.313, "ngsim": 0.961}
KS = [1, 2, 4, 8]


def style(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(axis="y", color="0.9", lw=0.5)
    ax.set_axisbelow(True)


def lc_per_km(root, scenario, policy):
    v = [json.load(open(f))["lc_per_km_mean"] for f in glob.glob(f"{root}/{scenario}/{policy}/seed*/metrics.json")]
    return np.mean(v) if v else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--transfer", default="tables/transfer.csv")
    ap.add_argument("--faith", default="results/sim_faithful")
    ap.add_argument("--scale", default="results/sim_scale")
    ap.add_argument("--out", default="figures/fig_robustness.pdf")
    a = ap.parse_args()

    plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.6})
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4))

    # (a, b) transfer
    tr = pd.read_csv(a.transfer)
    panels = [("ego_pr_auc", "(a) trained on NGSIM, ego decision"),
              ("opp_pr_auc", "(b) trained on NGSIM, opponent response")]
    for ax, (metric, title) in zip(axes[0], panels):
        x = np.arange(len(MODELS))
        w = 0.36
        for k, setting in enumerate(["in-domain", "transfer"]):
            series = [tr[(tr.train == "ngsim") & (tr.setting == setting) & (tr.variant == v)][metric] for v in MODELS]
            ax.bar(x + (k - 0.5) * w, [s.mean() for s in series], w - 0.04, color=[COL[v] for v in MODELS],
                   alpha=1.0 if k else 0.35, yerr=[s.std(ddof=0) for s in series],
                   error_kw=dict(lw=0.6, capsize=1.5), edgecolor="none")
        prior = 0.018 if metric == "ego_pr_auc" else 0.254
        ax.axhline(prior, color="0.4", lw=0.8, ls="--")
        ax.set_xticks(x)
        ax.set_xticklabels([LABEL[v] for v in MODELS], rotation=20, ha="right")
        ax.set_ylabel("PR-AUC")
        ax.set_title(title, fontsize=8.5, loc="left")
        style(ax)
    handles = [plt.Rectangle((0, 0), 1, 1, color="0.5", alpha=0.35),
               plt.Rectangle((0, 0), 1, 1, color="0.5"),
               plt.Line2D([0], [0], color="0.4", lw=0.8, ls="--")]
    axes[0][0].legend(handles, ["in-domain (NGSIM validation)", "transfer (highD validation)",
                                "chance level on highD (prevalence)"], frameon=False, fontsize=7, loc="upper right")

    # (c, d) closed-loop sweep
    panels = [("highd_dense", "highd", "(c) closed loop, highD-like dense"),
              ("i80_dense", "ngsim", "(d) closed loop, I-80-like dense")]
    for ax, (scenario, dataset, title) in zip(axes[1], panels):
        for pol in ["sgtdm", "sgtdm_nogate", "static_qre", "nash", "mlp"]:
            y = [lc_per_km(a.faith, scenario, pol)] + [lc_per_km(a.scale, scenario, f"{pol}_k{k}") for k in KS[1:]]
            ax.plot(KS, y, "-o", color=COL[pol], lw=1.4, ms=3.5, label=LABEL[pol])
        ref = lc_per_km(a.faith, scenario, "lc2013")
        ax.axhline(ref, color="0.4", lw=0.8, ls="--")
        ax.text(1.0, ref * 1.03, "LC2013", fontsize=6.5, color="0.3", va="bottom", ha="left")
        hum = HUMAN_LC_PER_KM[dataset]
        ax.axhline(hum, color="0.4", lw=0.8, ls=":")
        ax.text(1.0, hum * 1.03, "human drivers", fontsize=6.5, color="0.3", va="bottom", ha="left")
        ax.set_xscale("log", base=2)
        ax.set_xticks(KS)
        ax.set_xticklabels([str(k) for k in KS])
        ax.set_xlim(0.9, 9)
        if dataset == "highd":
            ax.legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(0.0, 1.0))
        ax.set_xlabel("hazard multiplier k")
        ax.set_ylabel("lane changes per km")
        ax.set_title(title, fontsize=8.5, loc="left")
        ax.set_ylim(bottom=-0.02)
        style(ax)

    plt.tight_layout(h_pad=1.0, w_pad=1.0)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    plt.savefig(a.out, dpi=300)
    plt.savefig(a.out.replace(".pdf", ".png"), dpi=200)
    print("saved", a.out)


if __name__ == "__main__":
    main()
