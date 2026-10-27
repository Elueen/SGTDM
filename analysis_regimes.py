"""
Regime analysis of the learned context gate: the gate is effectively binary (each payoff term
switches between a low and a high weight level); this script shows WHEN each term is in its
high regime, as a function of interpretable context variables.

  CUDA_VISIBLE_DEVICES= python analysis_regimes.py --run results/offline_natural/highd/sgtdm/seed0 \
        --out figures/regimes_highd.png --table tables/regimes_highd.csv

Context variables: current-lane front TTC (free flow vs car-following), target-lane rear DHW
(gap size), target-lane speed advantage, ego speed. For every (player, term) the table gives the
share of windows in the high regime per context bin and the two weight levels.
"""
import os
import sys
import json
import argparse
import numpy as np
import pandas as pd
import torch

from analysis_gates import load_run, gate_factors
from sgtdm_train import load_episodes
from sgtdm_model import LCEpisodeDataset
from sklearn.model_selection import GroupShuffleSplit

TERMS = ["safety", "efficiency", "comfort", "risk"]
CONTEXT = {
    "ttc_c": ("front TTC (s)", [0, 2, 4, 8, 15, 30, 200.1]),
    "dhw_r": ("rear DHW (m)", [0, 10, 20, 40, 80, 200]),
    "dv_tar": ("target-lane speed adv. (m/s)", [-15, -4, -1, 1, 4, 15]),
    "v_e": ("ego speed (m/s)", [0, 15, 22, 28, 33, 50]),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--table", required=True)
    a = ap.parse_args()
    torch.set_num_threads(2)
    model, cfg, stats = load_run(a.run)
    ds_name = cfg["dataset"]
    df, _ = load_episodes([f"episodes/{ds_name}/episodes_full_*.csv"], allow_full=True)
    _, iv = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=cfg["seed"]).split(df, groups=df["group"]))
    dfv = df.iloc[iv].reset_index(drop=True)
    ds = LCEpisodeDataset(dfv, stats=stats)
    base_e, base_o, F_e, F_o, W_e, W_o = gate_factors(model, ds)
    X = ds.X_raw.numpy()
    ctx = pd.DataFrame({
        "ttc_c": np.where(X[:, 10] > 0.5, X[:, 2], 200.0),
        "dhw_r": np.where(X[:, 12] > 0.5, X[:, 9], 199.0),
        "dv_tar": np.where(X[:, 11] > 0.5, X[:, 4], 33.33) - np.where(X[:, 10] > 0.5, X[:, 1], 33.33),
        "v_e": X[:, 0],
        "y_e": ds.y_e.numpy(),
    })
    rows = []
    s = float(cfg.get("gate_scale", 0.7))
    for player, base, F in (("ego", base_e, F_e), ("opp", base_o, F_o)):
        for k, term in enumerate(TERMS):
            high = F[:, k] > 1.0            # above the base weight = high regime
            lo_level, hi_level = float(base[k] * np.exp(-s)), float(base[k] * np.exp(s))
            for var, (label, edges) in CONTEXT.items():
                b = pd.cut(ctx[var], edges, include_lowest=True)
                g = pd.DataFrame({"b": b, "high": high, "y": ctx["y_e"]}).groupby("b", observed=True)
                for bin_, grp in g:
                    rows.append(dict(player=player, term=term, context=var, bin=str(bin_), n=len(grp),
                                     share_high=float(grp["high"].mean()), lc_rate=float(grp["y"].mean()),
                                     w_low=lo_level, w_high=hi_level, overall_share_high=float(high.mean())))
    tab = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(a.table) or ".", exist_ok=True)
    tab.to_csv(a.table, index=False)
    for player in ("ego", "opp"):
        print(f"\n== {ds_name} {player}: share of windows in the HIGH regime (weight = base * e^{s:.1f}) per context bin")
        for var, (label, _) in CONTEXT.items():
            piv = tab[(tab.player == player) & (tab.context == var)].pivot(index="bin", columns="term", values="share_high")
            n = tab[(tab.player == player) & (tab.context == var) & (tab.term == "safety")].set_index("bin")["n"]
            print(f"-- {label}")
            print(piv.join(n).round(2).to_string())
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(2, len(CONTEXT), figsize=(4.2 * len(CONTEXT), 6.5), squeeze=False)
        for i, player in enumerate(("ego", "opp")):
            for j, (var, (label, _)) in enumerate(CONTEXT.items()):
                ax = axes[i][j]
                sub = tab[(tab.player == player) & (tab.context == var)]
                bins = list(dict.fromkeys(sub["bin"]))
                x = np.arange(len(bins))
                for term in TERMS:
                    y = [float(sub[(sub.term == term) & (sub.bin == b)]["share_high"].iloc[0]) for b in bins]
                    ax.plot(x, y, marker="o", label=term)
                ax.set_xticks(x)
                ax.set_xticklabels(bins, rotation=35, fontsize=7)
                ax.set_ylim(0, 1)
                ax.set_ylabel("share in high regime")
                ax.set_title(f"{player}: {label}", fontsize=9)
                if j == 0:
                    ax.legend(fontsize=7)
        plt.tight_layout()
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        plt.savefig(a.out, dpi=200)
        print("saved", a.out)
    except Exception as e:
        print("figure skipped:", e)


if __name__ == "__main__":
    main()
