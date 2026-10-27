"""
Offline result tables (Tables 8-10 of the paper) from a results root.

  python freeze_tables.py --root results/offline_natural --out tables/offline_tables.md

Main comparison (MLP, Nash, Static-QRE, SGTDM) per dataset, ego and opponent, then the payoff
ablation and the component ablation.  Metrics: PR-AUC, ROC-AUC (if present),
Brier, ECE, NLL for ego; PR-AUC, Brier, ECE for the opponent. Mean ± std over seeds.
Also writes a CSV with every number and a JSON with the learned parameters (mean over seeds).
"""
import os, json, glob, argparse
import numpy as np, pandas as pd

MAIN = ["mlp", "nash", "static_qre", "sgtdm"]
PAYOFF = ["sgtdm_no_efficiency", "sgtdm_no_comfort", "sgtdm_no_risk", "sgtdm_safety_only", "sgtdm"]
COMP = ["sgtdm_noent", "sgtdm_nogate", "sgtdm_nolsch", "sgtdm"]
LABEL = {"mlp": "MLP", "nash": "Nash", "static_qre": "Static-QRE", "sgtdm": "SGTDM (full)",
         "sgtdm_no_efficiency": "w/o efficiency", "sgtdm_no_comfort": "w/o comfort", "sgtdm_no_risk": "w/o risk",
         "sgtdm_safety_only": "only safety", "sgtdm_noent": "w/o entropy", "sgtdm_nogate": "w/o gate",
         "sgtdm_nolsch": "w/o lambda schedule"}
EGO = [("ego_pr_auc", "PR-AUC"), ("ego_brier", "Brier"), ("ego_ece", "ECE"), ("ego_nll", "NLL")]
OPP = [("opp_pr_auc", "PR-AUC"), ("opp_brier", "Brier"), ("opp_ece", "ECE")]


def collect(root, ds):
    rows = []
    for mf in sorted(glob.glob(os.path.join(root, ds, "*", "seed*", "metrics.json"))):
        v = mf.split(os.sep)[-3]
        m = json.load(open(mf))
        r = dict(dataset=ds, variant=v, seed=mf.split(os.sep)[-2], best_epoch=m["best_epoch"])
        r.update({k: m["val"].get(k, np.nan) for k, _ in EGO + OPP})
        r.update({f"lp_{k}": v2 for k, v2 in m.get("learned_params", {}).items() if isinstance(v2, (int, float))})
        rows.append(r)
    return pd.DataFrame(rows)


def block(df, variants, cols, title):
    sub = df[df.variant.isin(variants)]
    g = sub.groupby("variant")
    mean, std, n = g[[c for c, _ in cols]].mean(), g[[c for c, _ in cols]].std(ddof=0), g.size()
    lines = [f"**{title}**", "", "| Method | seeds | " + " | ".join(l for _, l in cols) + " |", "|---|---|" + "---|" * len(cols)]
    for v in variants:
        if v not in mean.index:
            continue
        cells = [f"{mean.loc[v, c]:.3f} ± {std.loc[v, c]:.3f}" for c, _ in cols]
        lines.append(f"| {LABEL[v]} | {n[v]} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--protocol", default=None, help="protocol label for the table titles")
    a = ap.parse_args()
    proto = a.protocol or ("balanced protocol (relevant negatives, 1:1)" if "balanced" in a.root else "natural protocol")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    md = [f"# Offline results frozen from `{a.root}`\n"]
    allrows = []
    for ds, name in (("highd", "highD"), ("ngsim", "NGSIM")):
        df = collect(a.root, ds)
        if df.empty:
            continue
        allrows.append(df)
        md.append(f"\n## {name}\n")
        md.append(block(df, MAIN, EGO, f"Main comparison ({name}): ego lane-change decision, {proto}"))
        md.append(block(df, MAIN, OPP, f"Main comparison ({name}): opponent yield response"))
        md.append(block(df, PAYOFF, EGO, f"Payoff ablation ({name}): ego decision"))
        md.append(block(df, PAYOFF, OPP, f"Payoff ablation ({name}): opponent response"))
        md.append(block(df, COMP, EGO, f"Component ablation ({name}): ego decision"))
        md.append(block(df, COMP, OPP, f"Component ablation ({name}): opponent response"))
    open(a.out, "w").write("\n".join(md))
    big = pd.concat(allrows, ignore_index=True)
    big.to_csv(a.out.replace(".md", ".csv"), index=False)
    lp = big[big.variant == "sgtdm"].groupby("dataset")[[c for c in big.columns if c.startswith("lp_")]].agg(["mean", "std"])
    lp.to_csv(a.out.replace(".md", "_learned_params.csv"))
    print("wrote", a.out)
