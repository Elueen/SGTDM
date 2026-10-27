"""
highD -> unified 10 Hz track files.

For each recording NN:
  * reads data/NN_tracks.csv, NN_tracksMeta.csv, NN_recordingMeta.csv
  * normalises driving direction (forward speed positive, lane 1 = left-most lane)
  * resamples every vehicle from 25 Hz to a global 10 Hz grid (linear interpolation of
    position / speed / acceleration, nearest sample for lane id)
  * recomputes all neighbour relations and gap / TTC features on the 10 Hz grid
  * writes data/NN_tracks_10hz.csv

Usage:
  python prep_highd_10hz.py --root data --recs 1-60 --workers 8
"""
import os
import argparse
import numpy as np
import pandas as pd
from multiprocessing import Pool

from lc_prep_common import resample_vehicle, compute_neighbours, finalize_columns

SRC_HZ = 25.0
TGT_HZ = 10.0


def parse_markings(s):
    return np.array([float(v) for v in str(s).split(";")], dtype=np.float64)


def lane_maps(upper, lower):
    """
    Return dict raw_laneId -> (dir, lane_index_left_is_1, lane_width).
    highD raw lane ids: 1 = above the upper carriageway, 2..n_up+1 upper lanes (top to bottom),
    n_up+2 = median, n_up+3 .. n_up+2+n_lo lower lanes, last = below.
    Upper carriageway (drivingDirection 1) travels towards -x, so its LEFT is +y (larger id).
    Lower carriageway (drivingDirection 2) travels towards +x, so its LEFT is -y (smaller id).
    """
    n_up = len(upper) - 1
    n_lo = len(lower) - 1
    m = {}
    for j in range(n_up):
        raw = j + 2
        m[raw] = (1, n_up - j, float(upper[j + 1] - upper[j]))
    for j in range(n_lo):
        raw = len(upper) + 2 + j
        m[raw] = (2, j + 1, float(lower[j + 1] - lower[j]))
    return m


def process_recording(args):
    root, rec, out_suffix = args
    tracks_path = os.path.join(root, f"{rec:02d}_tracks.csv")
    meta_path = os.path.join(root, f"{rec:02d}_tracksMeta.csv")
    recmeta_path = os.path.join(root, f"{rec:02d}_recordingMeta.csv")
    out_path = os.path.join(root, f"{rec:02d}_tracks{out_suffix}.csv")
    if not (os.path.exists(tracks_path) and os.path.exists(meta_path) and os.path.exists(recmeta_path)):
        return rec, "missing input"

    usecols = ["frame", "id", "x", "y", "width", "height", "xVelocity", "xAcceleration", "laneId"]
    df = pd.read_csv(tracks_path, usecols=usecols)
    meta = pd.read_csv(meta_path)
    rm = pd.read_csv(recmeta_path).iloc[0]
    assert int(rm["frameRate"]) == int(SRC_HZ), f"rec {rec}: frameRate {rm['frameRate']}"

    lmap = lane_maps(parse_markings(rm["upperLaneMarkings"]), parse_markings(rm["lowerLaneMarkings"]))
    dir_of = meta.set_index("id")["drivingDirection"].to_dict()

    df = df.sort_values(["id", "frame"]).reset_index(drop=True)
    df["dir"] = df["id"].map(dir_of).astype(np.int64)
    sign = np.where(df["dir"].to_numpy() == 1, -1.0, 1.0)
    df["s"] = (df["x"].to_numpy() + 0.5 * df["width"].to_numpy()) * sign
    df["v_fwd"] = df["xVelocity"].to_numpy() * sign
    df["a_fwd"] = df["xAcceleration"].to_numpy() * sign
    df["t"] = (df["frame"].to_numpy() - 1) / SRC_HZ

    # lane normalisation; rows whose lane id is not a drivable lane of their carriageway are dropped
    lane_dir = df["laneId"].map(lambda L: lmap.get(int(L), (0, 0, 0.0))[0]).to_numpy()
    ok = lane_dir == df["dir"].to_numpy()
    n_drop = int((~ok).sum())
    df = df[ok].reset_index(drop=True)
    df["lane"] = df["laneId"].map(lambda L: lmap[int(L)][1]).astype(np.int64)
    df["lane_width"] = df["laneId"].map(lambda L: lmap[int(L)][2]).astype(np.float64)

    # resample per vehicle
    parts = []
    for vid, g in df.groupby("id", sort=False):
        # split at frame gaps (tracks are normally contiguous)
        fr = g["frame"].to_numpy()
        breaks = np.flatnonzero(np.diff(fr) != 1) + 1
        for seg in np.split(np.arange(len(g)), breaks):
            if len(seg) < 2:
                continue
            gs = g.iloc[seg]
            frames10, r = resample_vehicle(
                gs["t"].to_numpy(),
                cont={"s": gs["s"].to_numpy(), "y": gs["y"].to_numpy(),
                      "xVelocity": gs["v_fwd"].to_numpy(), "xAcceleration": gs["a_fwd"].to_numpy()},
                disc={"lane": gs["lane"].to_numpy(), "lane_raw": gs["laneId"].to_numpy(),
                      "lane_width": gs["lane_width"].to_numpy()},
                target_hz=TGT_HZ,
            )
            if len(frames10) == 0:
                continue
            part = pd.DataFrame(r)
            part["frame"] = frames10
            part["id"] = int(vid)
            part["dir"] = int(gs["dir"].iloc[0])
            part["length"] = float(gs["width"].iloc[0])
            part["width"] = float(gs["height"].iloc[0])
            parts.append(part)
    if not parts:
        return rec, "no vehicles"
    out = pd.concat(parts, ignore_index=True)
    out = out.sort_values(["frame", "id"]).reset_index(drop=True)
    out["lane"] = out["lane"].astype(np.int64)
    out["lane_raw"] = out["lane_raw"].astype(np.int64)

    out = compute_neighbours(out)
    out = finalize_columns(out)
    out.to_csv(out_path, index=False, float_format="%.4f")
    return rec, f"rows={len(out)} vehicles={out['id'].nunique()} dropped_rows={n_drop}"


def parse_recs(s):
    recs = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            recs.extend(range(int(a), int(b) + 1))
        else:
            recs.append(int(part))
    return recs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data")
    ap.add_argument("--recs", default="1-60")
    ap.add_argument("--out_suffix", default="_10hz")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    jobs = [(a.root, r, a.out_suffix) for r in parse_recs(a.recs)]
    if a.workers > 1:
        with Pool(a.workers) as pool:
            for rec, msg in pool.imap_unordered(process_recording, jobs):
                print(f"[rec {rec:02d}] {msg}", flush=True)
    else:
        for job in jobs:
            rec, msg = process_recording(job)
            print(f"[rec {rec:02d}] {msg}", flush=True)
