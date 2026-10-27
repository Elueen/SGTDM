"""
Confusion matrices at a rate-matched working point and gap-acceptance statistics
(Sec. 4.2 and 4.4, Tables 19 and 20).

Each model is thresholded so that it predicts as many lane changes on the validation vehicles
as the human drivers made, so that precision and recall coincide. Reads val_preds.csv(.gz) of
the natural-protocol runs and writes tables/confusion_rate_matched.csv and tables/gap_acceptance.csv.

  python analysis_confusion_gap.py --root results/offline_natural
"""
import argparse
import os

import numpy as np
import pandas as pd

MODELS = [("MLP", "mlp"), ("Nash", "nash"), ("Static-QRE", "static_qre"), ("SGTDM", "sgtdm")]
TTC_CAP = 60.0


def preds_path(root, dataset, variant, seed):
    p = f"{root}/{dataset}/{variant}/seed{seed}/val_preds.csv"
    return p if os.path.exists(p) else p + ".gz"


def gap_stats(x):
    """Rear-gap and speed-advantage statistics of a set of windows with a rear vehicle present."""
    x = x[x.has_r > 0.5]
    adv = x.v_f.where(x.has_f > 0.5, np.nan) - x.v_e
    ttc_c = x.ttc_c.where(x.has_c > 0.5, np.nan).dropna()
    return dict(
        n=len(x),
        ttc_r_med=np.median(np.minimum(x.ttc_r, TTC_CAP)),
        dhw_r_med=np.median(x.dhw_r),
        ttc_c_med=np.median(np.minimum(ttc_c, TTC_CAP)) if len(ttc_c) else np.nan,
        adv_med=np.nanmedian(adv),
        share_ttc_r_lt3=float((x.ttc_r < 3).mean()),
        share_dhw_r_lt10=float((x.dhw_r < 10).mean()),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/offline_natural")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--out_dir", default="tables")
    a = ap.parse_args()

    out_cm, out_gap = [], []
    for ds in ["highd", "ngsim"]:
        for name, variant in MODELS:
            rows, gaps = [], []
            for s in range(a.seeds):
                df = pd.read_csv(preds_path(a.root, ds, variant, s))
                y = df.y_e.values.astype(int)
                p = df.p.values
                k = int(y.sum())                      # predicted positives = number of human LC
                thr = np.sort(p)[::-1][k - 1]
                yhat = (p >= thr).astype(int)
                tp = int(((yhat == 1) & (y == 1)).sum())
                fp = int(((yhat == 1) & (y == 0)).sum())
                fn = int(((yhat == 0) & (y == 1)).sum())
                tn = int(((yhat == 0) & (y == 0)).sum())
                rows.append(dict(TP=tp, FP=fp, FN=fn, TN=tn, prec=tp / max(tp + fp, 1),
                                 rec=tp / max(tp + fn, 1), acc=(tp + tn) / len(y)))
                gaps.append((gap_stats(df[y == 1]), gap_stats(df[yhat == 1])))
            cm, cm_sd = pd.DataFrame(rows).mean(), pd.DataFrame(rows).std()
            out_cm.append(dict(dataset=ds, model=name, **{c: cm[c] for c in cm.index}, prec_sd=cm_sd["prec"]))
            hm = pd.DataFrame([g[0] for g in gaps]).mean()
            sm = pd.DataFrame([g[1] for g in gaps]).mean()
            out_gap.append(dict(dataset=ds, model=name,
                                **{"sel_" + c: sm[c] for c in sm.index},
                                **{"hum_" + c: hm[c] for c in hm.index}))

    cm = pd.DataFrame(out_cm)
    gp = pd.DataFrame(out_gap)
    os.makedirs(a.out_dir, exist_ok=True)
    cm.to_csv(os.path.join(a.out_dir, "confusion_rate_matched.csv"), index=False)
    gp.to_csv(os.path.join(a.out_dir, "gap_acceptance.csv"), index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.float_format", "{:.3f}".format)
    print(cm[["dataset", "model", "TP", "FP", "FN", "TN", "prec", "prec_sd", "rec", "acc"]])
    print()
    print(gp.T)


if __name__ == "__main__":
    main()
