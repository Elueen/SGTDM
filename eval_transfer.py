"""
Cross-dataset transfer: evaluate models trained on one dataset on the validation vehicles of the
other dataset (same vehicle split as the in-domain runs, so the sample sets are identical).

  python eval_transfer.py --root results/offline_natural --out tables/transfer.md

Probabilities are prior-corrected with the TRAINING dataset's class weights (what a deployed
model would do without target-domain labels); ranking metrics are unaffected, calibration
metrics therefore include the prior shift between the datasets.
"""
import os
import sys
import json
import glob
import argparse
import numpy as np
import pandas as pd
import torch

from sgtdm_train import load_episodes, predict, preds_frame, eval_metrics
from sgtdm_model import LCEpisodeDataset, build_model
from sklearn.model_selection import GroupShuffleSplit

VARIANTS = ["mlp", "nash", "static_qre", "sgtdm", "sgtdm_nogate"]
LABEL = {"mlp": "MLP", "nash": "Nash", "static_qre": "Static-QRE", "sgtdm": "SGTDM", "sgtdm_nogate": "SGTDM w/o gate"}
OTHER = {"highd": "ngsim", "ngsim": "highd"}


def val_split(ds_name, seed):
    df, _ = load_episodes([f"episodes/{ds_name}/episodes_full_*.csv"], allow_full=True)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    _, idx_va = next(gss.split(df, groups=df["group"]))
    return df.iloc[idx_va].reset_index(drop=True)


def load_run(run_dir):
    cfg = json.load(open(os.path.join(run_dir, "config.json")))
    ns = json.load(open(os.path.join(run_dir, "norm_stats.json")))
    args = argparse.Namespace(**cfg)
    model = build_model(cfg["variant"], args)
    state = torch.load(os.path.join(run_dir, "model.pt"), map_location="cpu")
    model.load_state_dict(state["state_dict"] if "state_dict" in state else state, strict=False)
    model.eval()
    stats = (np.array(ns["mu"], dtype=np.float32), np.array(ns["std"], dtype=np.float32))
    return model, args, stats, cfg.get("pos_weight_e"), cfg.get("pos_weight_o")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/offline_natural")
    ap.add_argument("--out", default="tables/transfer.md")
    ap.add_argument("--seeds", default="0,1,2")
    a = ap.parse_args()
    torch.set_num_threads(2)
    seeds = [int(s) for s in a.seeds.split(",")]
    cache = {}
    rows = []
    for src in ("highd", "ngsim"):
        tgt = OTHER[src]
        for v in VARIANTS:
            for seed in seeds:
                run = os.path.join(a.root, src, v, f"seed{seed}")
                if not os.path.exists(os.path.join(run, "model.pt")):
                    continue
                model, args, stats, pw_e, pw_o = load_run(run)
                for ds_name in (src, tgt):
                    key = (ds_name, seed)
                    if key not in cache:
                        cache[key] = val_split(ds_name, seed)
                    df = cache[key]
                    ds = LCEpisodeDataset(df, stats=stats)
                    res = predict(model, ds, args, pw_e=pw_e, pw_o=pw_o)
                    m = eval_metrics(preds_frame(ds, res))
                    rows.append(dict(train=src, test=ds_name, variant=v, seed=seed, setting="in-domain" if ds_name == src else "transfer",
                                     **{k: m[k] for k in ["ego_pr_auc", "ego_brier", "ego_ece", "ego_nll", "opp_pr_auc", "opp_brier", "opp_ece"]}))
                    print(f"{src}->{ds_name} {v} s{seed}: ego PR-AUC {m['ego_pr_auc']:.3f} opp {m['opp_pr_auc']:.3f}", flush=True)
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    df.to_csv(a.out.replace(".md", ".csv"), index=False)
    md = ["# Cross-dataset transfer (validation vehicles of the target dataset; mean ± std over seeds)\n"]
    for src in ("highd", "ngsim"):
        tgt = OTHER[src]
        md.append(f"\n## trained on {src}: in-domain ({src}) vs transfer ({tgt})\n")
        md.append("| Method | ego PR-AUC in-domain | ego PR-AUC transfer | retained | opp PR-AUC in-domain | opp PR-AUC transfer | retained |")
        md.append("|---|---|---|---|---|---|---|")
        for v in VARIANTS:
            d_in = df[(df.train == src) & (df.setting == "in-domain") & (df.variant == v)]
            d_tr = df[(df.train == src) & (df.setting == "transfer") & (df.variant == v)]
            if d_in.empty or d_tr.empty:
                continue
            f = lambda d, c: f"{d[c].mean():.3f} ± {d[c].std(ddof=0):.3f}"
            r_e = d_tr.ego_pr_auc.mean() / max(d_in.ego_pr_auc.mean(), 1e-6)
            r_o = d_tr.opp_pr_auc.mean() / max(d_in.opp_pr_auc.mean(), 1e-6)
            md.append(f"| {LABEL[v]} | {f(d_in, 'ego_pr_auc')} | {f(d_tr, 'ego_pr_auc')} | {100 * r_e:.0f} % | "
                      f"{f(d_in, 'opp_pr_auc')} | {f(d_tr, 'opp_pr_auc')} | {100 * r_o:.0f} % |")
    open(a.out, "w").write("\n".join(md) + "\n")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
