"""
Decision-window (episode) construction (Sec. 4.1.2).

Input : unified 10 Hz track files produced by prep_highd_10hz.py / prep_ngsim_10hz.py
Output: one CSV per track file with one row per (vehicle, decision time, candidate side)

Protocol:
  * window = 1.5 s history + 6.0 s future at 10 Hz, decision time t0 at the window centre,
    windows placed every `stride_s` seconds along each trajectory
  * both candidate sides (left / right) are evaluated; a side is kept only if there is a
    preceding or following vehicle on that side at t0
  * y_e = 1 if the ego enters the candidate-side lane within the 6 s future and stays there
    for at least `min_lc_s` seconds, else 0
  * y_o: the opponent is the candidate-side rear vehicle identified at t0 and is followed BY ID
    through the window (bumper gap / speed / TTC recomputed from its own trajectory), medians of
    the pre window (1.5 s) vs the post window (0.2 s .. 6 s after t0):
        yield (1)     : gap grows >= dhw_th AND opponent slows >= vdec_th AND closing not worse;
                        with --maintain_rule safe also: gap already safe at t0 (TTC >= 1 s, DHW >= 8 m)
                        and kept (gap not shrinking by more than 1 m, no acceleration, TTC not worse)
        not yield (0) : gap shrinks, closing gets worse, or opponent accelerates >= vdec_th;
                        with --maintain_rule safe also: gap not safe at t0 and not opened
        ambiguous (-1): otherwise, no opponent at t0, or opponent coverage < fol_cov in a window
  * sample_weight = 0.5 + 0.5 * mean of clipped normalised (dDHW, dTTC, dV) scores
  * negatives are categorised (strong/weak opportunity, no benefit, unsafe benefit, no need);
    with --keep_relevant_only only categorised negatives are kept (paper protocol)
  * with --neg_max_ratio r >= 0, negatives are sub-sampled to at most r * positives
    (paper protocol used r = 1.0); r < 0 keeps the natural class ratio

CHANGE vs build_episodes_3.py: the candidate side is defined relative to the driving
direction via the normalised `lane` column (1 = left-most lane), which fixes the inverted
left/right labels of the upper highD carriageway in the old script.

Example:
  python build_episodes.py --files 'data/*_tracks_10hz.csv' --out_dir episodes/highd --neg_max_ratio 1.0
  python build_episodes.py --files 'dataN/*/*_10hz.csv' --out_dir episodes/ngsim --neg_max_ratio -1 --keep_all
"""
import os
import glob
import json
import argparse
import numpy as np
import pandas as pd

from lc_prep_common import TTC_CAP


def nanmed(a):
    return float(np.nanmedian(a)) if np.sum(~np.isnan(a)) > 0 else np.nan


def clip01(x):
    return float(np.minimum(np.maximum(x, 0.0), 1.0))


FEATURE_COLS = ["xVelocity", "precedingXVelocity", "ttc", "dhw",
                "leftPreceding_V", "rightPreceding_V", "leftPreceding_TTC", "rightPreceding_TTC",
                "leftPreceding_DHW", "rightPreceding_DHW", "leftFollowing_V", "rightFollowing_V",
                "leftFollowing_TTC", "rightFollowing_TTC", "leftFollowing_DHW", "rightFollowing_DHW",
                "has_c_preceding", "has_left_preceding", "has_right_preceding",
                "has_left_following", "has_right_following", "lane_width"]


def make_episode_rows(df, file_tag, fps=10, pre_s=1.5, post_s=6.0, stride_s=6.0, min_lc_s=3.0,
                      ttc_th=0.5, dhw_th=2.0, vdec_th=0.3, fol_cov=0.5,
                      v_lim=33.33, vf_h_s=4.0,
                      ttc_f_th=1.0, dhw_f_th=8.0, ttc_r_th=1.0, dhw_r_th=8.0,
                      dE_abs_strong=1.5, dE_rel_strong=0.8, dE_abs_weak=0.5, dE_rel_weak=0.3,
                      c_ttc_bad_th=1.5, c_dhw_bad_th=7.0, ve_margin=0.5, maintain_rule="safe"):
    pre = int(round(pre_s * fps))
    post = int(round(post_s * fps))
    stride = max(1, int(round(stride_s * fps)))
    min_lc = int(round(min_lc_s * fps))
    Hf = max(1, int(round(vf_h_s * fps)))
    vlim = v_lim if (v_lim and v_lim > 0) else 1e9
    rows = []

    # per-vehicle trajectory lookup: the opponent identified at t0 is followed BY ID through the
    # window, whatever neighbour role it takes afterwards (the "side-following" role changes as
    # soon as the ego moves over, which made almost every completed lane change ambiguous)
    traj = {}
    for vid, grp in df.groupby("id", sort=False):
        gs = grp.sort_values("frame")
        traj[int(vid)] = (gs["frame"].to_numpy(), gs["s"].to_numpy(dtype=float),
                          gs["xVelocity"].to_numpy(dtype=float), float(gs["length"].iloc[0]))

    def opponent_series(opp_id, frames_win):
        fr_o, s_o, v_o, len_o = traj[int(opp_id)]
        idx = np.clip(np.searchsorted(fr_o, frames_win), 0, len(fr_o) - 1)
        valid = fr_o[idx] == frames_win
        return np.where(valid, s_o[idx], np.nan), np.where(valid, v_o[idx], np.nan), len_o, valid

    for vid, grp in df.groupby("id", sort=False):
        g = grp.sort_values("frame").reset_index(drop=True)
        n = len(g)
        if n < pre + post + 3:
            continue
        frames = g["frame"].to_numpy()
        if np.any(np.diff(frames) != 1):
            continue
        v_e = g["xVelocity"].to_numpy(dtype=float)
        s_e = g["s"].to_numpy(dtype=float)
        len_e = float(g["length"].iloc[0])
        v_c = g["precedingXVelocity"].to_numpy(dtype=float)
        ttc_c = g["ttc"].to_numpy(dtype=float)
        dhw_c = g["dhw"].to_numpy(dtype=float)
        has_c = (g["precedingId"].to_numpy() != 0).astype(float)
        lane = g["lane"].to_numpy(dtype=int)
        lane_w = g["lane_width"].to_numpy(dtype=float)

        side_data = {}
        for side, prefix in (("left", "left"), ("right", "right")):
            side_data[side] = dict(
                v_f=g[f"{prefix}Preceding_V"].to_numpy(dtype=float),
                ttc_f=g[f"{prefix}Preceding_TTC"].to_numpy(dtype=float),
                dhw_f=g[f"{prefix}Preceding_DHW"].to_numpy(dtype=float),
                v_r=g[f"{prefix}Following_V"].to_numpy(dtype=float),
                ttc_r=g[f"{prefix}Following_TTC"].to_numpy(dtype=float),
                dhw_r=g[f"{prefix}Following_DHW"].to_numpy(dtype=float),
                has_f=(g[f"{prefix}PrecedingId"].to_numpy() != 0).astype(float),
                has_r=(g[f"{prefix}FollowingId"].to_numpy() != 0).astype(float),
                id_r=g[f"{prefix}FollowingId"].to_numpy().astype(int),
            )

        for t0 in range(pre, n - post - 1, stride):
            pre_idx = slice(t0 - pre, t0)
            post_idx = slice(t0 + 2, t0 + post)
            fut_idx = slice(t0, min(n, t0 + Hf))
            lane0 = lane[t0]
            lane_seg = lane[t0 + 1: t0 + post]

            for side in ("left", "right"):
                sd = side_data[side]
                if sd["has_r"][t0] < 0.5 and sd["has_f"][t0] < 0.5:
                    continue
                # the candidate lane must exist (lane 1 has no left neighbour lane)
                if side == "left" and lane0 <= 1:
                    continue

                has_r = sd["has_r"]
                # opponent = candidate-side rear vehicle at t0, followed by id through the window
                opp_id = int(sd["id_r"][t0])
                y_o, conf = -1.0, 0.5
                d_ttc = d_dhw = d_vr = np.nan
                pre_ttc_r = post_ttc_r = np.nan
                cov_pre = cov_post = 0.0
                if opp_id != 0:
                    win = slice(t0 - pre, t0 + post)
                    s_o, v_o, len_o, valid = opponent_series(opp_id, frames[win])
                    gap_o = s_e[win] - s_o - 0.5 * (len_e + len_o)       # > 0 : opponent behind the ego
                    closing_o = v_o - v_e[win]
                    ttc_o = np.where(closing_o > 0.1, np.maximum(gap_o, 0.5) / np.maximum(closing_o, 0.1), TTC_CAP)
                    ttc_o = np.where(valid, ttc_o, np.nan)
                    gap_pre, gap_post = gap_o[:pre], gap_o[pre + 2:]
                    v_pre, v_post = v_o[:pre], v_o[pre + 2:]
                    cov_pre = float(np.mean(valid[:pre]))
                    cov_post = float(np.mean(valid[pre + 2:]))
                    pre_ttc_r, post_ttc_r = nanmed(ttc_o[:pre]), nanmed(ttc_o[pre + 2:])
                    d_ttc = post_ttc_r - pre_ttc_r
                    d_dhw = nanmed(gap_post) - nanmed(gap_pre)
                    d_vr = nanmed(v_pre) - nanmed(v_post)                 # > 0 : opponent slowed down
                # the pre window only provides the baseline gap / speed: 3 frames (0.3 s) are enough
                cov_ok = (opp_id != 0) and (cov_pre >= min(fol_cov, 0.2)) and (cov_post >= fol_cov)
                if not (np.isnan(d_ttc) or np.isnan(d_dhw) or np.isnan(d_vr)):
                    ttc_ok = (d_ttc >= ttc_th) or (post_ttc_r >= TTC_CAP - 1e-6)
                    ttc_worse = (post_ttc_r < pre_ttc_r - 1e-6)
                    if cov_ok:
                        # active accommodation: opens the gap (and closing does not get worse)
                        cond_y = (d_dhw >= dhw_th) and (d_vr >= vdec_th) and ttc_ok
                        # active contest: closes the gap, or starts closing faster
                        cond_n = (d_dhw <= 0.0) or ttc_worse or (d_vr <= -vdec_th)
                        if maintain_rule == "safe":
                            # "maintain speed" is state dependent (Sec. 3.1):
                            #   gap already safe at t0 and kept    -> accommodates the merge (yield)
                            #   gap not safe at t0 and not opened  -> no merge opportunity created (not yield)
                            rear_safe_t0 = (sd["ttc_r"][t0] >= ttc_r_th) and (sd["dhw_r"][t0] >= dhw_r_th)
                            maintained = (d_dhw > -dhw_th / 2.0) and (d_vr > -vdec_th) and (not ttc_worse)
                            if rear_safe_t0 and maintained:
                                cond_y = True
                            elif (not rear_safe_t0) and (not cond_y):
                                cond_n = True
                        y_o = 1.0 if cond_y else (0.0 if (cond_n and not cond_y) else -1.0)
                    s_dhw = max(0.0, d_dhw) / max(1.0, dhw_th * 2.0)
                    s_ttc = 1.0 if post_ttc_r >= TTC_CAP - 1e-6 else max(0.0, d_ttc) / max(0.2, ttc_th * 2.0)
                    s_vr = max(0.0, d_vr) / max(0.2, vdec_th * 2.0)
                    score = np.mean([clip01(s_dhw), clip01(s_ttc), clip01(s_vr)])
                    conf = 0.5 + 0.5 * clip01(score)

                # ego label: enter candidate-side lane and stay >= min_lc frames
                if len(lane_seg) >= min_lc:
                    in_target = (lane_seg < lane0) if side == "left" else (lane_seg > lane0)
                    runs = np.convolve(in_target.astype(int), np.ones(min_lc, dtype=int), "valid")
                    y_e = 1.0 if runs.max() >= min_lc else 0.0
                else:
                    y_e = 0.0

                # future speeds and opportunity typing (unchanged from v3)
                v_c_fut = np.where(has_c > 0.5, v_c, np.nan)[fut_idx]
                v_f_fut = np.where(sd["has_f"] > 0.5, sd["v_f"], np.nan)[fut_idx]
                v_future_cur = nanmed(v_c_fut)
                v_future_tar = nanmed(v_f_fut)
                v_future_cur = vlim if np.isnan(v_future_cur) else min(vlim, v_future_cur)
                v_future_tar = vlim if np.isnan(v_future_tar) else min(vlim, v_future_tar)
                dE_abs = v_future_tar - v_future_cur
                dE_rel = v_future_tar - max(v_future_cur, v_e[t0])

                front_safe = (sd["has_f"][t0] > 0.5 and sd["ttc_f"][t0] >= ttc_f_th and sd["dhw_f"][t0] >= dhw_f_th) \
                    or (sd["has_f"][t0] < 0.5)
                rear_safe = (has_r[t0] > 0.5 and sd["ttc_r"][t0] >= ttc_r_th and sd["dhw_r"][t0] >= dhw_r_th) \
                    or (has_r[t0] < 0.5)
                both_safe = front_safe and rear_safe

                c_lane_constrained = False
                if has_c[t0] > 0.5:
                    bad_c_ttc = ttc_c[t0] < c_ttc_bad_th
                    bad_c_dhw = dhw_c[t0] < c_dhw_bad_th
                    bad_c_vel = v_e[t0] < v_future_cur - ve_margin
                    c_lane_constrained = bool(bad_c_ttc or bad_c_dhw or bad_c_vel)

                strong_opp = (dE_abs >= dE_abs_strong) and (dE_rel >= dE_rel_strong) and both_safe and c_lane_constrained
                weak_opp = (dE_abs >= dE_abs_weak) and (dE_rel >= dE_rel_weak) and front_safe and c_lane_constrained
                no_benefit = (dE_abs < 0.3) and both_safe
                unsafe_benefit = (dE_abs >= 1.0) and (not both_safe) and c_lane_constrained
                no_need = (dE_abs < 0.5) and (not c_lane_constrained)

                if y_e == 1.0:
                    neg_type = "positive"
                elif strong_opp:
                    neg_type = "strong_opportunity"
                elif weak_opp:
                    neg_type = "weak_opportunity"
                elif no_benefit:
                    neg_type = "no_benefit"
                elif unsafe_benefit:
                    neg_type = "unsafe_benefit"
                elif no_need:
                    neg_type = "no_need"
                else:
                    neg_type = "other"

                is_left = side == "left"
                rows.append({
                    "file": file_tag, "id": int(vid), "frame0": int(frames[t0]), "side": side,
                    "dir": int(g["dir"].iloc[0]), "lane0": int(lane0), "opp_id": opp_id,
                    "opp_cov_pre": float(cov_pre), "opp_cov_post": float(cov_post),
                    "xVelocity": float(v_e[t0]),
                    "precedingXVelocity": float(v_c[t0]) if has_c[t0] > 0.5 else 0.0,
                    "ttc": float(ttc_c[t0]), "dhw": float(dhw_c[t0]),
                    "leftPreceding_V": float(sd["v_f"][t0]) if is_left else 0.0,
                    "rightPreceding_V": float(sd["v_f"][t0]) if not is_left else 0.0,
                    "leftPreceding_TTC": float(sd["ttc_f"][t0]) if is_left else 0.0,
                    "rightPreceding_TTC": float(sd["ttc_f"][t0]) if not is_left else 0.0,
                    "leftPreceding_DHW": float(sd["dhw_f"][t0]) if is_left else 0.0,
                    "rightPreceding_DHW": float(sd["dhw_f"][t0]) if not is_left else 0.0,
                    "leftFollowing_V": float(sd["v_r"][t0]) if is_left else 0.0,
                    "rightFollowing_V": float(sd["v_r"][t0]) if not is_left else 0.0,
                    "leftFollowing_TTC": float(sd["ttc_r"][t0]) if is_left else 0.0,
                    "rightFollowing_TTC": float(sd["ttc_r"][t0]) if not is_left else 0.0,
                    "leftFollowing_DHW": float(sd["dhw_r"][t0]) if is_left else 0.0,
                    "rightFollowing_DHW": float(sd["dhw_r"][t0]) if not is_left else 0.0,
                    "has_c_preceding": float(has_c[t0]),
                    "has_left_preceding": float(sd["has_f"][t0]) if is_left else 0.0,
                    "has_right_preceding": float(sd["has_f"][t0]) if not is_left else 0.0,
                    "has_left_following": float(has_r[t0]) if is_left else 0.0,
                    "has_right_following": float(has_r[t0]) if not is_left else 0.0,
                    "lane_width": float(lane_w[t0]),
                    "y_e": float(y_e), "y_o": float(y_o), "sample_weight": float(conf),
                    "v_future_cur_med": float(v_future_cur), "v_future_tar_med": float(v_future_tar),
                    "dE_abs": float(dE_abs), "dE_rel": float(dE_rel),
                    "front_safe": float(front_safe), "rear_safe": float(rear_safe),
                    "c_lane_constrained": float(c_lane_constrained),
                    "neg_type": neg_type,
                    "d_dhw_r": float(d_dhw) if not np.isnan(d_dhw) else np.nan,
                    "d_ttc_r": float(d_ttc) if not np.isnan(d_ttc) else np.nan,
                    "d_v_r": float(d_vr) if not np.isnan(d_vr) else np.nan,
                })
    return pd.DataFrame(rows)


def select_rows(df, keep_relevant_only=True, neg_max_ratio=1.0, seed=42):
    """Apply the paper's negative filtering / sub-sampling protocol."""
    if len(df) == 0:
        return df
    out = df
    if keep_relevant_only:
        out = out[(out["y_e"] == 1.0) | (out["neg_type"] != "other")]
    if neg_max_ratio is not None and neg_max_ratio >= 0:
        pos = out[out["y_e"] == 1.0]
        neg = out[out["y_e"] == 0.0]
        max_neg = int(np.floor(neg_max_ratio * max(1, len(pos))))
        if len(neg) > max_neg:
            priority = {"weak_opportunity": 3, "unsafe_benefit": 3, "strong_opportunity": 3,
                        "no_benefit": 2, "no_need": 1, "other": 1}
            w = neg["neg_type"].map(priority).fillna(1).astype(float)
            neg = neg.sample(n=max_neg, replace=False, random_state=seed, weights=w / w.sum())
        out = pd.concat([pos, neg], axis=0)
    return out.sort_values(["file", "id", "frame0", "side"]).reset_index(drop=True)


def summarize(df):
    if len(df) == 0:
        return {"n": 0}
    return {
        "n": int(len(df)),
        "y_e": {str(int(k)): int(v) for k, v in df["y_e"].value_counts().items()},
        "y_o": {str(int(k)): int(v) for k, v in df["y_o"].value_counts().items()},
        "neg_type": {k: int(v) for k, v in df["neg_type"].value_counts().items()},
        "side": {k: int(v) for k, v in df["side"].value_counts().items()},
        "vehicles": int(df["id"].nunique()),
    }


def _process_one(job):
    path, out_dir, kwargs, keep_relevant_only, neg_max_ratio, seed = job
    tag = os.path.basename(path).replace("_10hz.csv", "").replace("_tracks", "")
    df = pd.read_csv(path)
    full = make_episode_rows(df, tag, **kwargs)
    sel = select_rows(full, keep_relevant_only=keep_relevant_only, neg_max_ratio=neg_max_ratio, seed=seed)
    full.to_csv(os.path.join(out_dir, f"episodes_full_{tag}.csv"), index=False)
    sel.to_csv(os.path.join(out_dir, f"episodes_{tag}.csv"), index=False)
    return tag, summarize(full), summarize(sel)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", nargs="+", required=True, help="track files or glob patterns")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--pre_s", type=float, default=1.5)
    ap.add_argument("--post_s", type=float, default=6.0)
    ap.add_argument("--stride_s", type=float, default=6.0)
    ap.add_argument("--min_lc_s", type=float, default=3.0)
    ap.add_argument("--ttc_th", type=float, default=0.5)
    ap.add_argument("--dhw_th", type=float, default=2.0)
    ap.add_argument("--vdec_th", type=float, default=0.3)
    ap.add_argument("--fol_cov", type=float, default=0.5)
    ap.add_argument("--maintain_rule", choices=["safe", "none"], default="safe",
                    help="'safe': maintaining speed counts as yield iff the gap was already safe at t0 "
                         "(and as not-yield iff it was not); 'none': maintaining speed is ambiguous")
    ap.add_argument("--v_lim", type=float, default=33.33)
    ap.add_argument("--neg_max_ratio", type=float, default=1.0, help="<0 keeps natural ratio")
    ap.add_argument("--keep_all", action="store_true", help="keep uncategorised negatives too")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()

    files = []
    for pat in a.files:
        files.extend(sorted(glob.glob(pat)))
    if not files:
        raise SystemExit("no input files")
    os.makedirs(a.out_dir, exist_ok=True)

    kwargs = dict(fps=a.fps, pre_s=a.pre_s, post_s=a.post_s, stride_s=a.stride_s, min_lc_s=a.min_lc_s,
                  ttc_th=a.ttc_th, dhw_th=a.dhw_th, vdec_th=a.vdec_th, fol_cov=a.fol_cov, v_lim=a.v_lim,
                  maintain_rule=a.maintain_rule)
    jobs = [(f, a.out_dir, kwargs, not a.keep_all, a.neg_max_ratio, a.seed) for f in files]

    if a.workers > 1:
        from multiprocessing import Pool
        with Pool(a.workers) as pool:
            results = list(pool.imap_unordered(_process_one, jobs))
    else:
        results = [_process_one(j) for j in jobs]

    stats = {}
    for tag, s_full, s_sel in sorted(results):
        stats[tag] = {"all_windows": s_full, "selected": s_sel}
        print(f"[{tag}] windows={s_full['n']} y_e1={s_full.get('y_e', {}).get('1', 0)} -> selected={s_sel['n']} "
              f"(y_e: {s_sel.get('y_e')}, y_o: {s_sel.get('y_o')})", flush=True)
    with open(os.path.join(a.out_dir, "episode_stats.json"), "w") as f:
        json.dump({"args": vars(a), "files": stats}, f, indent=2)
    tot_full = sum(v["all_windows"]["n"] for v in stats.values())
    tot_sel = sum(v["selected"]["n"] for v in stats.values())
    print(f"TOTAL windows={tot_full} selected={tot_sel}")
