"""
Case-study figures from closed-loop trajectories (Sec. 5.3, Figs. 6 and 7).

  python sim/case_study.py --root results/sim_faithful --scenario highd_medium --seed 0 \
         --policies lc2013 mobil mlp sgtdm --out figures/case_highd_medium.png

The same inflow seed produces the same vehicle ids in every run, so a controlled vehicle
("flow_fast.<k>") can be followed under each policy. Unless --vehicle is given, the script picks
the vehicle for which SGTDM completed at least one lane change and the policies differ most
(max spread of completed lane changes, then longest common presence). Panels: lane index, speed,
front TTC, and the SGTDM decision probabilities (ego p_left / p_right, opponent conditional
yield q of the requested side) with the request instant marked.
"""
import os
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LABEL = {"lc2013": "LC2013", "mobil": "MOBIL", "sgtdm": "SGTDM", "mlp": "MLP", "nash": "Nash",
         "static_qre": "Static-QRE", "sgtdm_nogate": "SGTDM w/o gate", "sgtdm_no_risk": "SGTDM w/o risk"}
STYLE = {"lc2013": dict(c="0.45", ls="--"), "mobil": dict(c="tab:orange", ls="-."), "mlp": dict(c="tab:green", ls=":"),
         "sgtdm": dict(c="tab:blue", ls="-", lw=2.0)}


def load(root, scenario, policy, seed):
    p = os.path.join(root, scenario, policy, f"seed{seed}", "trajectories.csv")
    if not os.path.exists(p) and os.path.exists(p + ".gz"):
        p = p + ".gz"
    return pd.read_csv(p) if os.path.exists(p) else None


def pick_vehicle(trajs, prefer="sgtdm"):
    ids = None
    for df in trajs.values():
        s = set(df["id"].unique())
        ids = s if ids is None else ids & s
    n_lc = {p: (df.sort_values(["id", "t"]).groupby("id")["lane"].apply(lambda x: int((np.diff(x.to_numpy()) != 0).sum())))
            for p, df in trajs.items()}
    n_len = {p: df.groupby("id").size() for p, df in trajs.items()}
    best, best_key = None, None
    for vid in ids:
        lcs = [int(n_lc[p].get(vid, 0)) for p in trajs]
        lens = [int(n_len[p].get(vid, 0)) for p in trajs]
        key = (int(n_lc.get(prefer, {}).get(vid, 0) >= 1) if prefer in trajs else 0, max(lcs) - min(lcs), min(lens))
        if best_key is None or key > best_key:
            best, best_key = vid, key
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/sim_faithful")
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--policies", nargs="+", default=["lc2013", "mobil", "mlp", "sgtdm"])
    ap.add_argument("--vehicle", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    trajs = {p: load(a.root, a.scenario, p, a.seed) for p in a.policies}
    trajs = {p: d for p, d in trajs.items() if d is not None}
    if not trajs:
        raise SystemExit("no trajectories found")
    vid = a.vehicle or pick_vehicle(trajs)
    print("vehicle:", vid)

    fig, axes = plt.subplots(2, 2, figsize=(11, 6.4))
    ax_lane, ax_v, ax_ttc, ax_p = axes[0][0], axes[0][1], axes[1][0], axes[1][1]
    t0 = min(df[df["id"] == vid]["t"].min() for df in trajs.values())
    lanes_seen = set()
    for p, df in trajs.items():
        d = df[df["id"] == vid].sort_values("t")
        t = d["t"].to_numpy() - t0
        st = STYLE.get(p, {})
        ax_lane.step(t, d["lane"].to_numpy() + 1, where="post", label=LABEL.get(p, p), **st)
        lanes_seen |= set(int(v) + 1 for v in d["lane"].unique())
        ax_v.plot(t, d["v"].to_numpy(), label=LABEL.get(p, p), **st)
        ttc = d["ttc_front"].to_numpy(dtype=float)
        ttc = np.where(np.isfinite(ttc) & (ttc > 0), np.minimum(ttc, 20.0), np.nan)
        ax_ttc.plot(t, ttc, label=LABEL.get(p, p), **st)
    # decision probabilities of the structured policy
    pol_p = "sgtdm" if "sgtdm" in trajs else next((p for p in trajs if p not in ("lc2013", "mobil")), None)
    if pol_p is not None:
        d = trajs[pol_p][trajs[pol_p]["id"] == vid].sort_values("t")
        dd = d[d["p_left"].notna() | d["p_right"].notna()]
        t = dd["t"].to_numpy() - t0
        ax_p.plot(t, dd["p_left"].to_numpy(), "-", c="tab:blue", label="ego $p$(left)")
        ax_p.plot(t, dd["p_right"].to_numpy(), "-", c="tab:red", label="ego $p$(right)")
        ax_p.plot(t, dd["q_left"].to_numpy(), "--", c="tab:blue", alpha=0.7, label="opp. $q$ | left")
        ax_p.plot(t, dd["q_right"].to_numpy(), "--", c="tab:red", alpha=0.7, label="opp. $q$ | right")
        req = d[d["decided"].isin(["L", "R"])]
        for _, r in req.iterrows():
            ax_p.axvline(r["t"] - t0, c="k", lw=0.8, ls=":")
            ax_lane.axvline(r["t"] - t0, c="k", lw=0.8, ls=":")
            ax_p.annotate(f"request {r['decided']}", (r["t"] - t0, 0.95), fontsize=8, ha="left", va="top")
        ax_p.set_ylim(0, 1)
        ax_p.set_ylabel("probability")
        ax_p.set_title(f"{LABEL.get(pol_p, pol_p)}: decision probabilities")
        ax_p.legend(fontsize=7, ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    ax_lane.set_ylabel("Lane index")
    ax_lane.set_yticks(sorted(lanes_seen))
    ax_lane.set_title("lane")
    ax_v.set_ylabel("Speed (m/s)")
    ax_v.set_title("speed")
    ax_ttc.axhline(1.0, ls="--", c="k", lw=0.8)
    ax_ttc.set_ylabel("Front TTC (s, capped at 20)")
    ax_ttc.set_title("TTC to the leader")
    for ax in axes.ravel():
        ax.set_xlabel("Time since entry (s)")
    h, l = ax_lane.get_legend_handles_labels()
    fig.legend(h, l, fontsize=8, ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.955))
    fig.suptitle(f"{a.scenario}, vehicle {vid}", fontsize=10, y=0.99)
    plt.tight_layout(rect=(0, 0.02, 1, 0.93))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    plt.savefig(a.out, dpi=200)
    print("saved", a.out)


if __name__ == "__main__":
    main()
