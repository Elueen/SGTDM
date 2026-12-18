"""
Train / evaluate SGTDM, its ablations and the baselines on episode CSVs.

Example:
  python sgtdm_train.py --episodes 'episodes/highd/episodes_[0-9]*.csv' --dataset highd \
         --variant sgtdm --seed 0 --out_root results/offline_natural
  python sgtdm_train.py ... --variant sgtdm --utility_mask no_risk
  python sgtdm_train.py ... --variant sgtdm --no_gating | --no_entropy | --no_lambda_schedule
  python sgtdm_train.py ... --variant mlp | nash | static_qre

Outputs (in <out_root>/<dataset>/<run_name>/seed<k>/):
  model.pt, norm_stats.json, config.json, train_log.csv, val_preds.csv, metrics.json
  and optionally test_preds.csv / metrics on --test_episodes (e.g. natural-distribution set)

Split: vehicles (file, id) are assigned to train / val with GroupShuffleSplit so that no
vehicle contributes windows to both sides.
"""
import os
import sys
import glob
import json
import math
import time
import argparse
import random
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.model_selection import GroupShuffleSplit

from sam import SAM
from sgtdm_model import LCEpisodeDataset, build_model, FEATURE_NAMES
from sgtdm_metrics import all_metrics


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_episodes(patterns, allow_full=False):
    files = []
    for pat in patterns:
        files.extend(sorted(glob.glob(pat)))
    if not allow_full:
        files = [f for f in files if "episodes_full_" not in os.path.basename(f)] or files
    if not files:
        raise SystemExit(f"no episode files for {patterns}")
    dfs = [pd.read_csv(f) for f in files]
    df = pd.concat(dfs, ignore_index=True)
    df["group"] = df["file"].astype(str) + "/" + df["id"].astype(str)
    return df, files


def valid_mask(y):
    return ((y == 0) | (y == 1)) & (~torch.isnan(y))


def bce_masked(pred, target, mask, pos_weight=None, weight=None, label_smoothing=0.0):
    pred = pred[mask].clamp(1e-6, 1 - 1e-6)
    target = target[mask].float()
    if pred.numel() == 0:
        return pred.sum() * 0.0
    if label_smoothing > 0:
        target = target * (1 - label_smoothing) + 0.5 * label_smoothing
    w = torch.ones_like(pred) if weight is None else weight[mask].float()
    if pos_weight is not None:
        w = w * ((1.0 - target) + pos_weight * target)
    return F.binary_cross_entropy(pred, target, weight=w, reduction="mean")


def bce_asym(pred, target, mask, w_neg=3.0, w_pos=1.0, weight=None, label_smoothing=0.0):
    pred = pred[mask].clamp(1e-6, 1 - 1e-6)
    target = target[mask].float()
    if pred.numel() == 0:
        return pred.sum() * 0.0
    if label_smoothing > 0:
        target = target * (1 - label_smoothing) + 0.5 * label_smoothing
    cls_w = torch.where(target > 0.5, torch.full_like(pred, w_pos), torch.full_like(pred, w_neg))
    if weight is not None:
        cls_w = cls_w * weight[mask].float()
    return F.binary_cross_entropy(pred, target, weight=cls_w, reduction="mean")


def entropy(r):
    return -(r * torch.log(r + 1e-8) + (1 - r) * torch.log(1 - r + 1e-8))


def pos_weight_of(y):
    pos = (y == 1).sum().item(); neg = (y == 0).sum().item()
    return None if pos == 0 else torch.tensor(neg / max(1, pos), dtype=torch.float32, device=y.device)


def opp_prob(out, args):
    """opponent probability used for supervision / reporting: conditional response (default) or equilibrium q"""
    return out["q_cond"] if (args.opp_target == "cond" and "q_cond" in out) else out["q"]


def compute_loss(out, y_e, y_o, w, args, pw_e, pw_o=None):
    p, q = out["p"], opp_prob(out, args)
    m_e, m_o = valid_mask(y_e), valid_mask(y_o)
    loss_e = bce_masked(p, y_e, m_e, pos_weight=pw_e, weight=w, label_smoothing=args.label_smooth)
    if args.loss_o_type == "asym_bce":
        loss_o = bce_asym(q, y_o, m_o, w_neg=args.w_neg_o, w_pos=args.w_pos_o, weight=w, label_smoothing=args.label_smooth)
    else:
        loss_o = bce_masked(q, y_o, m_o, pos_weight=pw_o, weight=w, label_smoothing=args.label_smooth)
    Hp = entropy(p).mean()
    mo = m_o.float()
    Hq = (entropy(q) * mo).sum() / torch.clamp(mo.sum(), min=1.0)
    tau = 0.0 if args.no_entropy else args.entropy_tau
    return loss_e + args.alpha_o * loss_o - tau * (Hp + Hq), loss_e, loss_o


def prior_correct(p, w):
    """Undo the positive-class re-weighting of the training loss: a weighted-BCE minimiser outputs
    p' = w pi / (w pi + 1 - pi); the calibrated estimate of pi is p' / (p' + w (1 - p'))."""
    if w is None or w <= 1.0:
        return p
    return p / (p + w * (1.0 - p))


@torch.no_grad()
def predict(model, ds, args=None, batch_size=1024, pw_e=None, pw_o=None):
    model.eval()
    dl = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=False)
    dev = device()
    P, Q, QE, dUe, dUo = [], [], [], [], []
    for Xn, Xr, y_e, y_o, w in dl:
        out = model(Xn.to(dev), Xr.to(dev))
        p, q_eq = out["p"], out["q"]
        q = opp_prob(out, args) if args is not None else q_eq
        P.append(p.cpu()); Q.append(q.cpu()); QE.append(q_eq.cpu())
        if "A" in out:
            A, B = out["A"], out["B"]
            dUe.append((q_eq * A[:, 1, 1] + (1 - q_eq) * A[:, 1, 0] - (q_eq * A[:, 0, 1] + (1 - q_eq) * A[:, 0, 0])).cpu())
            dUo.append((p * B[:, 1, 1] + (1 - p) * B[:, 0, 1] - (p * B[:, 1, 0] + (1 - p) * B[:, 0, 0])).cpu())
    p_raw = torch.cat(P).numpy(); q_raw = torch.cat(Q).numpy()
    calibrate = args is None or not getattr(args, "no_prior_correction", False)
    res = {"p": prior_correct(p_raw, pw_e) if calibrate else p_raw, "p_raw": p_raw,
           "q": prior_correct(q_raw, pw_o) if calibrate else q_raw, "q_raw": q_raw,
           "q_eq": torch.cat(QE).numpy()}
    if dUe:
        res["dUe"] = torch.cat(dUe).numpy(); res["dUo"] = torch.cat(dUo).numpy()
    return res


def preds_frame(ds, res):
    df = ds.df[["file", "id", "frame0", "side", "y_e", "y_o", "sample_weight"]].copy()
    raw = ds.X_raw.numpy()
    for j, name in enumerate(FEATURE_NAMES):
        df[name] = raw[:, j]
    for k, v in res.items():
        df[k] = v
    return df


def eval_metrics(df, thr=0.5):
    m = all_metrics(df["y_e"].to_numpy(), df["p"].to_numpy(), thr, prefix="ego_")
    m.update(all_metrics(df["y_o"].to_numpy(), df["q"].to_numpy(), thr, prefix="opp_"))
    return m


def train(args):
    set_seed(args.seed)
    torch.set_num_threads(max(1, args.threads))
    dev = device()
    df, files = load_episodes(args.episodes)
    gss = GroupShuffleSplit(n_splits=1, test_size=args.val_ratio, random_state=args.seed)
    idx_tr, idx_va = next(gss.split(df, groups=df["group"]))
    df_tr, df_va = df.iloc[idx_tr].reset_index(drop=True), df.iloc[idx_va].reset_index(drop=True)
    if args.train_fraction < 1.0:
        # low-data regime: keep a random fraction of the TRAINING vehicles (validation set unchanged)
        groups = df_tr["group"].unique()
        rng = np.random.RandomState(args.seed + 1000)
        keep = set(rng.choice(groups, size=max(1, int(round(len(groups) * args.train_fraction))), replace=False))
        df_tr = df_tr[df_tr["group"].isin(keep)].reset_index(drop=True)
        print(f"[low-data] train_fraction={args.train_fraction}: {len(keep)} vehicles, {len(df_tr)} windows, "
              f"{int((df_tr.y_e == 1).sum())} lane changes", flush=True)
    ds_tr = LCEpisodeDataset(df_tr)
    stats = (ds_tr.mu, ds_tr.std)
    ds_va = LCEpisodeDataset(df_va, stats=stats)

    run_name = args.run_name or make_run_name(args)
    out_dir = os.path.join(args.out_root, args.dataset, run_name, f"seed{args.seed}")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump({**vars(args), "files": files, "n_train": len(ds_tr), "n_val": len(ds_va),
                   "train_pos_rate": float(df_tr["y_e"].mean()), "val_pos_rate": float(df_va["y_e"].mean())}, f, indent=2)
    with open(os.path.join(out_dir, "norm_stats.json"), "w") as f:
        json.dump({"mu": ds_tr.mu.tolist(), "std": ds_tr.std.tolist(), "features": FEATURE_NAMES}, f)

    model = build_model(args.variant, args).to(dev)
    use_schedule = (args.variant == "sgtdm") and (not args.no_lambda_schedule)
    if args.variant == "sgtdm" and args.no_lambda_schedule:
        model.qre.set_lambda(args.lambda_end)
    if args.variant == "static_qre":
        model.qre.set_lambda(args.lambda_start)   # learned from here by MLE

    opt = SAM(model.parameters(), base_optimizer=torch.optim.AdamW, lr=args.lr, weight_decay=args.weight_decay, rho=0.05)
    dl_tr = torch.utils.data.DataLoader(ds_tr, batch_size=args.batch_size, shuffle=True, drop_last=False)
    total_steps = max(1, args.epochs * len(dl_tr))

    def lr_lambda(step):
        wf = int(total_steps * args.warmup_frac)
        if step < wf:
            return (step + 1) / max(1, wf)
        t = (step - wf) / max(1, total_steps - wf)
        return args.min_lr / args.lr + (1 - args.min_lr / args.lr) * 0.5 * (1 + math.cos(math.pi * t))
    sched = torch.optim.lr_scheduler.LambdaLR(opt.base_optimizer, lr_lambda=lr_lambda)

    pw_e = pos_weight_of(ds_tr.y_e.to(dev)) if args.pos_weight else None
    m_o_all = valid_mask(ds_tr.y_o.to(dev))
    pw_o = pos_weight_of(ds_tr.y_o.to(dev)[m_o_all]) if (args.pos_weight and m_o_all.any()) else None
    if pw_e is not None:
        pw_e = torch.clamp(pw_e, max=args.pos_weight_cap)
    if pw_o is not None:
        pw_o = torch.clamp(pw_o, max=args.pos_weight_cap)
    pw_e_f = float(pw_e) if pw_e is not None else None
    pw_o_f = float(pw_o) if pw_o is not None else None
    print(f"[{run_name} s{args.seed}] pos_weight ego={pw_e_f} opp={pw_o_f} opp_target={args.opp_target}", flush=True)
    with open(os.path.join(out_dir, "config.json")) as f:
        cfg = json.load(f)
    cfg.update({"pos_weight_e": pw_e_f, "pos_weight_o": pw_o_f})
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    log_rows, best, best_state, step = [], float("inf"), None, 0
    t_start = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        tr_loss, nb = 0.0, 0
        for Xn, Xr, y_e, y_o, w in dl_tr:
            Xn, Xr, y_e, y_o, w = Xn.to(dev), Xr.to(dev), y_e.to(dev), y_o.to(dev), w.to(dev)
            if use_schedule:
                prog = step / max(1, total_steps - 1)
                model.qre.set_lambda(args.lambda_start + (args.lambda_end - args.lambda_start) * prog)
            loss, _, _ = compute_loss(model(Xn, Xr), y_e, y_o, w, args, pw_e, pw_o)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.first_step(zero_grad=True)
            loss2, _, _ = compute_loss(model(Xn, Xr), y_e, y_o, w, args, pw_e, pw_o)
            loss2.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.second_step(zero_grad=True)
            sched.step()
            tr_loss += loss.item(); nb += 1; step += 1
        # validation
        res = predict(model, ds_va, args, pw_e=pw_e_f, pw_o=pw_o_f)
        dfv = preds_frame(ds_va, res)
        m = eval_metrics(dfv)
        row = {"epoch": ep, "train_loss": tr_loss / max(1, nb), "lambda": float(model.qre.lam()) if hasattr(model, "qre") else None,
               **{k: m[k] for k in ["ego_nll", "ego_acc", "ego_f1", "ego_brier", "opp_nll", "opp_acc", "ego_mean_p", "opp_mean_p"] if k in m}}
        log_rows.append(row)
        if ep % args.log_every == 0 or ep == args.epochs:
            print(f"[{run_name} s{args.seed}] ep {ep:3d} loss={row['train_loss']:.4f} val ego nll={m['ego_nll']:.4f} acc={m['ego_acc']:.3f} f1={m['ego_f1']:.3f} brier={m['ego_brier']:.3f} | opp acc={m.get('opp_acc', float('nan')):.3f} | lam={row['lambda']}", flush=True)
        crit = m["ego_nll"]
        if crit < best:
            best = crit
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = ep
    if best_state is not None:
        model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})

    pd.DataFrame(log_rows).to_csv(os.path.join(out_dir, "train_log.csv"), index=False)
    torch.save(model.state_dict(), os.path.join(out_dir, "model.pt"))

    res = predict(model, ds_va, args, pw_e=pw_e_f, pw_o=pw_o_f)
    dfv = preds_frame(ds_va, res)
    dfv.to_csv(os.path.join(out_dir, "val_preds.csv"), index=False)
    metrics = {"val": eval_metrics(dfv), "best_epoch": best_epoch, "train_time_s": time.time() - t_start,
               "n_train": len(ds_tr), "n_val": len(ds_va)}
    if hasattr(model, "payoff"):
        metrics["learned_params"] = learned_params(model)
    if args.test_episodes:
        df_te, _ = load_episodes(args.test_episodes)
        ds_te = LCEpisodeDataset(df_te, stats=stats)
        dft = preds_frame(ds_te, predict(model, ds_te, args, pw_e=pw_e_f, pw_o=pw_o_f))
        dft.to_csv(os.path.join(out_dir, "test_preds.csv"), index=False)
        metrics["test"] = eval_metrics(dft)
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    v = metrics["val"]
    print(f"[{run_name} s{args.seed}] DONE best_epoch={best_epoch} val: acc={v['ego_acc']:.3f} f1={v['ego_f1']:.3f} "
          f"macroF1={v['ego_macro_f1']:.3f} prauc={v['ego_pr_auc']:.3f} brier={v['ego_brier']:.3f} ece={v['ego_ece']:.3f} "
          f"| opp acc={v.get('opp_acc', float('nan')):.3f} f1={v.get('opp_f1', float('nan')):.3f}", flush=True)
    return metrics


def learned_params(model):
    pb = model.payoff
    sp = torch.nn.functional.softplus
    d = {
        "w_e_global": sp(pb.w_e_logits).detach().cpu().tolist(),
        "w_o_global": sp(pb.w_o_logits).detach().cpu().tolist(),
        "alpha": float(torch.sigmoid(pb.alpha_logit)),
        "delta_s": float(sp(pb.delta_s)), "delta_s_ttc": float(sp(pb.delta_s_ttc)), "delta_s_dhw": float(sp(pb.delta_s_dhw)),
        "delta_s_mode": pb.delta_s_mode, "c_recovery": float(sp(pb.c_rec)), "c_opp": float(sp(pb.c_opp)),
        "kappa_lat": float(pb.kappa_lat), "alpha_y": float(sp(pb.wC_lat)), "alpha_x": float(sp(pb.wC_lon)),
        "T_min": pb.T_min, "T_max": pb.T_max,
        "k_ttc": float(sp(pb.sm.k_ttc)), "k_dhw": float(sp(pb.sm.k_dhw)),
        "thresholds_tau_d": pb.sm.thresholds(),
        "lambda": float(model.qre.lam()),
    }
    return d


def make_run_name(args):
    if args.variant != "sgtdm":
        return args.variant
    tags = []
    if args.utility_mask != "full":
        tags.append(args.utility_mask)
    if args.no_gating:
        tags.append("nogate")
    if args.no_entropy:
        tags.append("noent")
    if args.no_lambda_schedule:
        tags.append("nolsch")
    if args.shared_thresholds:
        tags.append("sharedthr")
    return "sgtdm" + ("_" + "_".join(tags) if tags else "")


def get_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", nargs="+", required=True)
    ap.add_argument("--test_episodes", nargs="*", default=None)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out_root", default="results/offline")
    ap.add_argument("--run_name", default=None)
    ap.add_argument("--variant", default="sgtdm", choices=["sgtdm", "mlp", "nash", "static_qre"])
    ap.add_argument("--utility_mask", default="full", choices=["full", "no_risk", "no_comfort", "no_efficiency", "safety_only"])
    ap.add_argument("--no_gating", action="store_true")
    ap.add_argument("--no_entropy", action="store_true")
    ap.add_argument("--no_lambda_schedule", action="store_true")
    ap.add_argument("--shared_thresholds", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val_ratio", type=float, default=0.2)
    ap.add_argument("--train_fraction", type=float, default=1.0, help="fraction of training vehicles to use")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--min_lr", type=float, default=3e-5)
    ap.add_argument("--warmup_frac", type=float, default=0.1)
    ap.add_argument("--weight_decay", type=float, default=5e-4)
    ap.add_argument("--alpha_o", type=float, default=0.5)
    ap.add_argument("--entropy_tau", type=float, default=1e-3)
    ap.add_argument("--label_smooth", type=float, default=0.05)
    ap.add_argument("--grad_clip", type=float, default=5.0)
    ap.add_argument("--loss_o_type", default="bce", choices=["bce", "asym_bce"])
    ap.add_argument("--opp_target", default="cond", choices=["cond", "eq"],
                    help="opponent probability supervised by y_o: response conditional on Change Lane, or equilibrium q")
    ap.add_argument("--pos_weight", type=int, default=1, help="1: class-balanced BCE (positive-class weight = neg/pos)")
    ap.add_argument("--pos_weight_cap", type=float, default=100.0)
    ap.add_argument("--no_prior_correction", action="store_true",
                    help="report raw (re-weighted) probabilities instead of prior-corrected ones")
    ap.add_argument("--w_neg_o", type=float, default=3.0)
    ap.add_argument("--w_pos_o", type=float, default=1.0)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--gate_scale", type=float, default=0.7)
    ap.add_argument("--delta_s_mode", default="const", choices=["const", "state"],
                    help="opponent contest penalty: learned constant, or state dependent (grows with closing / small gap)")
    ap.add_argument("--gate_form", default="linear", choices=["linear", "exp"],
                    help="linear: w=base*(1+s*tanh g); exp: w=base*exp(s*tanh g) (positive for any s)")
    ap.add_argument("--qre_iters", type=int, default=40)
    ap.add_argument("--adv_clip", type=float, default=5.0)
    ap.add_argument("--lambda_start", type=float, default=0.8)
    ap.add_argument("--lambda_end", type=float, default=2.0)
    ap.add_argument("--nash_lambda", type=float, default=50.0)
    ap.add_argument("--v_lim", type=float, default=33.33)
    ap.add_argument("--horizon", type=float, default=6.0)
    ap.add_argument("--risk_factor", type=float, default=0.8,
                    help="contested-merge factor: q(C,N)=f q(C,Y) and Risk_o(Y)=f Risk_o(N) (Sec. 3.4.4)")
    ap.add_argument("--log_every", type=int, default=10)
    return ap


if __name__ == "__main__":
    train(get_parser().parse_args())
