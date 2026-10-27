"""
Distribution of the learned context gates (how far the context actually re-scales the base
weights) and of the effective weights, on the validation windows of a trained SGTDM run.

  CUDA_VISIBLE_DEVICES= python analysis_gates.py --runs results/offline_natural/highd/sgtdm/seed0 \
        results/offline_natural/ngsim/sgtdm/seed0 --out figures/gates.png --table tables/gates.csv

Outputs quantiles (5/25/50/75/95 %) of the multiplicative gate factor per payoff term and player,
the fraction of windows with factor outside [1/2, 2] and [1/4, 4], and a figure of the factor
distributions. Also reports how the ego gates move with context (free-flow vs tight gap).
"""
import os
import sys
import json
import argparse
import numpy as np
import pandas as pd
import torch

from sgtdm_train import load_episodes
from sgtdm_model import LCEpisodeDataset, build_model
from sklearn.model_selection import GroupShuffleSplit

TERMS = ["safety", "efficiency", "comfort", "risk"]


def load_run(run_dir):
    cfg = json.load(open(os.path.join(run_dir, "config.json")))
    ns = json.load(open(os.path.join(run_dir, "norm_stats.json")))
    args = argparse.Namespace(**cfg)
    model = build_model(cfg["variant"], args)
    state = torch.load(os.path.join(run_dir, "model.pt"), map_location="cpu")
    model.load_state_dict(state["state_dict"] if "state_dict" in state else state, strict=False)
    model.eval()
    return model, cfg, (np.array(ns["mu"], dtype=np.float32), np.array(ns["std"], dtype=np.float32))


@torch.no_grad()
def gate_factors(model, ds, batch=4096):
    base_e = torch.nn.functional.softplus(model.payoff.w_e_logits).numpy()
    base_o = torch.nn.functional.softplus(model.payoff.w_o_logits).numpy()
    W_e, W_o = [], []
    dl = torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=False)
    for Xn, Xr, *_ in dl:
        out = model(Xn, Xr, return_terms=True)
        W_e.append(out["terms"]["w_e"].numpy())
        W_o.append(out["terms"]["w_o"].numpy())
    W_e, W_o = np.concatenate(W_e), np.concatenate(W_o)
    # mask of the utility (ablations) is 1 for the full model; factor = effective / base
    return base_e, base_o, W_e / np.maximum(base_e, 1e-9), W_o / np.maximum(base_o, 1e-9), W_e, W_o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", default="figures/gates.png")
    ap.add_argument("--table", default="tables/gates.csv")
    a = ap.parse_args()
    torch.set_num_threads(2)
    rows = []
    panels = []
    for run in a.runs:
        model, cfg, stats = load_run(run)
        ds_name = cfg["dataset"]
        df, _ = load_episodes([f"episodes/{ds_name}/episodes_full_*.csv"], allow_full=True)
        gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=cfg["seed"])
        _, idx_va = next(gss.split(df, groups=df["group"]))
        dfv = df.iloc[idx_va].reset_index(drop=True)
        ds = LCEpisodeDataset(dfv, stats=stats)
        base_e, base_o, F_e, F_o, W_e, W_o = gate_factors(model, ds)
        for player, base, F, W in (("ego", base_e, F_e, W_e), ("opp", base_o, F_o, W_o)):
            for k, term in enumerate(TERMS):
                q = np.quantile(F[:, k], [0.05, 0.25, 0.5, 0.75, 0.95])
                rows.append(dict(dataset=ds_name, player=player, term=term, base_weight=float(base[k]),
                                 f_q05=q[0], f_q25=q[1], f_q50=q[2], f_q75=q[3], f_q95=q[4],
                                 frac_outside_2x=float(np.mean((F[:, k] < 0.5) | (F[:, k] > 2.0))),
                                 frac_outside_4x=float(np.mean((F[:, k] < 0.25) | (F[:, k] > 4.0))),
                                 eff_w_median=float(np.median(W[:, k]))))
        # context dependence of the ego gates: tight current-lane gap vs free flow
        Xr = ds.X_raw.numpy()
        ttc_c, has_c = Xr[:, 2], Xr[:, 10]
        tight = (has_c > 0.5) & (ttc_c < 4.0)
        free = (has_c < 0.5) | (ttc_c > 20.0)
        for k, term in enumerate(TERMS):
            rows.append(dict(dataset=ds_name, player="ego_context", term=term, base_weight=float(base_e[k]),
                             f_q50=float(np.median(F_e[tight, k])), f_q25=float(np.median(F_e[free, k])),
                             frac_outside_2x=np.nan, frac_outside_4x=np.nan, eff_w_median=np.nan,
                             f_q05=np.nan, f_q75=np.nan, f_q95=np.nan))
        panels.append((ds_name, F_e, F_o))
    tab = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(a.table) or ".", exist_ok=True)
    tab.to_csv(a.table, index=False)
    pd.set_option("display.width", 200)
    print(tab[tab.player != "ego_context"].round(3).to_string(index=False))
    print("\nego gate factor, median in tight current-lane gap (TTC<4 s) [f_q50] vs free flow [f_q25]:")
    print(tab[tab.player == "ego_context"][["dataset", "term", "f_q50", "f_q25"]].round(2).to_string(index=False))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(len(panels), 2, figsize=(10, 3.2 * len(panels)), squeeze=False)
        for i, (ds_name, F_e, F_o) in enumerate(panels):
            for j, (player, F) in enumerate((("ego", F_e), ("opponent", F_o))):
                ax = axes[i][j]
                for k, term in enumerate(TERMS):
                    ax.hist(np.log2(np.clip(F[:, k], 1e-3, 1e3)), bins=60, histtype="step", label=term, density=True)
                ax.axvline(0, c="k", lw=0.8)
                ax.set_xlabel("log2(gate factor)")
                ax.set_title(f"{ds_name}: {player} gates")
                ax.legend(fontsize=8)
        plt.tight_layout()
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        plt.savefig(a.out, dpi=200)
        print("saved", a.out)
    except Exception as e:
        print("figure skipped:", e)


if __name__ == "__main__":
    main()
