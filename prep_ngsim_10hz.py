"""
NGSIM (US-101 / I-80) -> unified 10 Hz track files.

For each raw file:
  * converts feet to metres, uses the vehicle centre as longitudinal reference
  * splits re-used Vehicle_IDs at frame gaps so that every id is one contiguous trajectory
  * smooths the longitudinal position with a Savitzky-Golay filter and derives speed and
    acceleration from the SAME smoothed position (kinematically consistent); the lateral
    position is smoothed with the same filter
  * recomputes all neighbour relations and gap / TTC features
  * writes <base>_10hz.csv next to the input

Usage:
  python prep_ngsim_10hz.py --files dataN/us-101/trajectories-0750am-0805am.csv ... --workers 6
"""
import os
import argparse
import numpy as np
import pandas as pd
from multiprocessing import Pool
from scipy.signal import savgol_filter

from lc_prep_common import compute_neighbours, finalize_columns

FT = 0.3048
HZ = 10.0
DT = 1.0 / HZ
SG_WINDOW = 11      # 1.1 s at 10 Hz
SG_POLY = 2
LANE_WIDTH_M = 12.0 * FT   # 12 ft lanes on both sites


def sg_pos_vel_acc(p):
    """Smooth position and derive speed / acceleration from the smoothed signal."""
    n = len(p)
    w = SG_WINDOW
    if w > n:
        w = n if n % 2 == 1 else n - 1
    if w < SG_POLY + 2:
        v = np.gradient(p, DT)
        a = np.gradient(v, DT)
        return p, v, a
    ps = savgol_filter(p, w, SG_POLY, deriv=0)
    v = savgol_filter(p, w, SG_POLY, deriv=1, delta=DT)
    a = savgol_filter(p, w, SG_POLY, deriv=2, delta=DT)
    return ps, v, a


def process_file(path):
    out_path = path.replace(".csv", "_10hz.csv")
    cols = ["Vehicle_ID", "Frame_ID", "Local_X", "Local_Y", "v_Length", "v_Width", "v_Vel", "Lane_ID"]
    df = pd.read_csv(path, usecols=cols)
    df = df.sort_values(["Vehicle_ID", "Frame_ID"]).reset_index(drop=True)

    # split re-used ids at frame gaps
    fr = df["Frame_ID"].to_numpy()
    vid = df["Vehicle_ID"].to_numpy()
    new_seg = np.ones(len(df), dtype=bool)
    new_seg[1:] = (vid[1:] != vid[:-1]) | (fr[1:] != fr[:-1] + 1)
    seg_id = np.cumsum(new_seg)
    df["id"] = seg_id.astype(np.int64)
    df["frame"] = (df["Frame_ID"] - df["Frame_ID"].min()).astype(np.int64)

    df["length"] = df["v_Length"] * FT
    df["width"] = df["v_Width"] * FT
    s_front = df["Local_Y"].to_numpy() * FT
    df["s_raw"] = s_front - 0.5 * df["length"].to_numpy()
    df["y_raw"] = df["Local_X"].to_numpy() * FT
    df["v_raw"] = df["v_Vel"] * FT

    s_s = np.empty(len(df)); y_s = np.empty(len(df)); v_s = np.empty(len(df)); a_s = np.empty(len(df))
    n_short = 0
    for _, idx in df.groupby("id", sort=False).indices.items():
        p = df["s_raw"].to_numpy()[idx]
        ps, v, a = sg_pos_vel_acc(p)
        ys, _, _ = sg_pos_vel_acc(df["y_raw"].to_numpy()[idx])
        if len(idx) < SG_WINDOW:
            n_short += 1
        s_s[idx], y_s[idx], v_s[idx], a_s[idx] = ps, ys, v, a
    df["s"] = s_s
    df["y"] = y_s
    df["xVelocity"] = v_s
    df["xAcceleration"] = a_s

    df["dir"] = 1
    df["lane"] = df["Lane_ID"].astype(np.int64)
    df["lane_raw"] = df["Lane_ID"].astype(np.int64)
    df["lane_width"] = LANE_WIDTH_M

    out = df[["frame", "id", "dir", "lane", "lane_raw", "s", "y", "length", "width",
              "xVelocity", "xAcceleration", "lane_width"]].copy()
    out = out.sort_values(["frame", "id"]).reset_index(drop=True)
    out = compute_neighbours(out)
    out = finalize_columns(out)
    out.to_csv(out_path, index=False, float_format="%.4f")
    rmse_v = float(np.sqrt(np.mean((df["xVelocity"] - df["v_raw"]) ** 2)))
    return os.path.basename(path), f"rows={len(out)} ids={out['id'].nunique()} (raw Vehicle_IDs={df['Vehicle_ID'].nunique()}) short_tracks={n_short} rmse(v_sg - v_Vel)={rmse_v:.3f} m/s -> {out_path}"


DEFAULT_FILES = [
    "dataN/us-101/trajectories-0750am-0805am.csv",
    "dataN/us-101/trajectories-0805am-0820am.csv",
    "dataN/us-101/trajectories-0820am-0835am.csv",
    "dataN/i-80/trajectories-0400-0415.csv",
    "dataN/i-80/trajectories-0500-0515.csv",
    "dataN/i-80/trajectories-0515-0530.csv",
]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", nargs="*", default=DEFAULT_FILES)
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    if a.workers > 1:
        with Pool(a.workers) as pool:
            for name, msg in pool.imap_unordered(process_file, a.files):
                print(f"[{name}] {msg}", flush=True)
    else:
        for f in a.files:
            name, msg = process_file(f)
            print(f"[{name}] {msg}", flush=True)
