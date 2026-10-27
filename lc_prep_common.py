"""
Shared preprocessing utilities (Sec. 4.1.2).

Conventions used by every output track file (highD and NGSIM alike):
  frame        : integer frame index on a 10 Hz grid (t = frame / 10 s), global per recording
  id           : vehicle id (int)
  dir          : driving direction code (highD 1/2, NGSIM always 1)
  lane         : lane index, 1 = left-most lane of the carriageway, increasing to the right
  s            : longitudinal position of the vehicle centre along the travel direction (m, increasing)
  y            : lateral position (m, dataset frame)
  length,width : vehicle dimensions (m)
  xVelocity    : forward speed (m/s, always >= 0 apart from noise)
  xAcceleration: forward acceleration (m/s^2)
  <role>Id     : neighbour vehicle id (0 = none) for role in
                 preceding, following, leftPreceding, leftAlongside, leftFollowing,
                 rightPreceding, rightAlongside, rightFollowing
  <role>_V     : neighbour forward speed (m/s, 0 if none)
  <role>_DHW   : bumper-to-bumper gap to the neighbour (m, >= 0, 0 if none)
  <role>_TTC   : time-to-collision (s). gap / closing speed when closing (> MIN_CLOSING),
                 TTC_CAP when not closing, 0 if none.
  dhw, thw, ttc, precedingXVelocity : same quantities for the same-lane preceding vehicle
  lane_width   : lane width at the ego position (m)

TTC definition:
  preceding-type neighbour : closing = v_ego - v_neigh
  following-type neighbour : closing = v_neigh - v_ego
  alongside                : closing = |v_ego - v_neigh|
"""
import numpy as np
import pandas as pd

TTC_CAP = 200.0
MIN_CLOSING = 0.1   # m/s
MIN_GAP = 0.5       # m, gaps below this are treated as touching

ROLES = ["preceding", "following",
         "leftPreceding", "leftAlongside", "leftFollowing",
         "rightPreceding", "rightAlongside", "rightFollowing"]

OUT_COLUMNS = (["frame", "id", "dir", "lane", "lane_raw", "s", "y", "length", "width",
                "xVelocity", "xAcceleration", "lane_width"]
               + [f"{r}Id" for r in ROLES]
               + [f"{r}_V" for r in ROLES] + [f"{r}_DHW" for r in ROLES] + [f"{r}_TTC" for r in ROLES]
               + ["precedingXVelocity", "dhw", "thw", "ttc"])


# --------------------------------------------------------------------------------------
# Resampling
# --------------------------------------------------------------------------------------
def resample_vehicle(t, cont, disc, target_hz=10.0):
    """
    Linearly interpolate continuous signals and nearest-sample discrete signals of one
    vehicle onto a global grid with spacing 1/target_hz.

    t    : (n,) monotonically increasing time stamps in seconds
    cont : dict name -> (n,) float arrays (interpolated)
    disc : dict name -> (n,) arrays (nearest original sample)
    returns frame10 (int array), dict of resampled arrays
    """
    t = np.asarray(t, dtype=np.float64)
    if len(t) < 2:
        return np.zeros(0, dtype=np.int64), {k: np.zeros(0) for k in list(cont) + list(disc)}
    k0 = int(np.ceil(t[0] * target_hz - 1e-9))
    k1 = int(np.floor(t[-1] * target_hz + 1e-9))
    if k1 < k0:
        return np.zeros(0, dtype=np.int64), {k: np.zeros(0) for k in list(cont) + list(disc)}
    frames = np.arange(k0, k1 + 1, dtype=np.int64)
    tk = frames / target_hz
    out = {}
    for name, arr in cont.items():
        out[name] = np.interp(tk, t, np.asarray(arr, dtype=np.float64))
    # nearest original sample for discrete signals
    idx = np.searchsorted(t, tk)
    idx = np.clip(idx, 1, len(t) - 1)
    left = idx - 1
    choose_left = (tk - t[left]) <= (t[idx] - tk)
    near = np.where(choose_left, left, idx)
    for name, arr in disc.items():
        out[name] = np.asarray(arr)[near]
    return frames, out


# --------------------------------------------------------------------------------------
# Neighbour search
# --------------------------------------------------------------------------------------
def _nearest_ahead_behind(s_e, len_e, s_n, len_n, id_n, want_alongside):
    """
    For one ego and a sorted candidate array (s_n ascending), return
    (preceding_id, preceding_gap, following_id, following_gap, alongside_id)
    where gaps are bumper-to-bumper (>= 0). Ids are 0 when absent.
    """
    if len(s_n) == 0:
        return 0, 0.0, 0, 0.0, 0
    half = 0.5 * (len_e + len_n)
    d = s_n - s_e
    ahead = d - half           # > 0 : fully ahead
    behind = -d - half         # > 0 : fully behind
    along_mask = (ahead <= 0) & (behind <= 0)
    pre_id, pre_gap, fol_id, fol_gap, al_id = 0, 0.0, 0, 0.0, 0
    m = ahead > 0
    if m.any():
        j = np.argmin(np.where(m, ahead, np.inf))
        pre_id, pre_gap = int(id_n[j]), float(ahead[j])
    m = behind > 0
    if m.any():
        j = np.argmin(np.where(m, behind, np.inf))
        fol_id, fol_gap = int(id_n[j]), float(behind[j])
    if want_alongside and along_mask.any():
        j = np.argmin(np.where(along_mask, np.abs(d), np.inf))
        al_id = int(id_n[j])
    return pre_id, pre_gap, fol_id, fol_gap, al_id


def compute_neighbours(df):
    """
    df must contain: frame, id, dir, lane, s, length, xVelocity.
    Adds <role>Id, <role>_DHW, <role>_V, <role>_TTC for all roles plus
    precedingXVelocity, dhw, thw, ttc. Returns a new DataFrame (same row order).
    """
    df = df.reset_index(drop=True)
    n = len(df)
    ids = {r: np.zeros(n, dtype=np.int64) for r in ROLES}
    gaps = {r: np.zeros(n, dtype=np.float64) for r in ROLES}
    vels = {r: np.zeros(n, dtype=np.float64) for r in ROLES}

    frame = df["frame"].to_numpy()
    dire = df["dir"].to_numpy()
    lane = df["lane"].to_numpy()
    s = df["s"].to_numpy(dtype=np.float64)
    ln = df["length"].to_numpy(dtype=np.float64)
    vid = df["id"].to_numpy(dtype=np.int64)
    v = df["xVelocity"].to_numpy(dtype=np.float64)

    # group rows by (dir, frame); within a group, index by lane
    order = np.lexsort((s, lane, frame, dire))
    key = np.stack([dire[order], frame[order]], axis=1)
    change = np.ones(len(order), dtype=bool)
    change[1:] = np.any(key[1:] != key[:-1], axis=1)
    starts = np.flatnonzero(change)
    ends = np.append(starts[1:], len(order))

    for a, b in zip(starts, ends):
        rows = order[a:b]
        lanes_g = lane[rows]
        s_g = s[rows]
        ln_g = ln[rows]
        id_g = vid[rows]
        v_g = v[rows]
        lane_rows = {}
        for L in np.unique(lanes_g):
            m = lanes_g == L
            lane_rows[L] = (s_g[m], ln_g[m], id_g[m], v_g[m])
        for i_local, r in enumerate(rows):
            L = lanes_g[i_local]
            s_e, len_e = s_g[i_local], ln_g[i_local]
            # same lane
            s_n, ln_n, id_n, v_n = lane_rows[L]
            keep = id_n != id_g[i_local]
            p_id, p_gap, f_id, f_gap, _ = _nearest_ahead_behind(s_e, len_e, s_n[keep], ln_n[keep], id_n[keep], False)
            ids["preceding"][r], gaps["preceding"][r] = p_id, p_gap
            ids["following"][r], gaps["following"][r] = f_id, f_gap
            for side, dl in (("left", -1), ("right", 1)):
                Ln = L + dl
                if Ln not in lane_rows:
                    continue
                s_n, ln_n, id_n, v_n = lane_rows[Ln]
                p_id, p_gap, f_id, f_gap, a_id = _nearest_ahead_behind(s_e, len_e, s_n, ln_n, id_n, True)
                ids[f"{side}Preceding"][r], gaps[f"{side}Preceding"][r] = p_id, p_gap
                ids[f"{side}Following"][r], gaps[f"{side}Following"][r] = f_id, f_gap
                ids[f"{side}Alongside"][r] = a_id

    # neighbour speeds via (frame, id) lookup
    lookup_v = pd.Series(v, index=pd.MultiIndex.from_arrays([frame, vid]))
    for r in ROLES:
        key = pd.MultiIndex.from_arrays([frame, ids[r]])
        vn = lookup_v.reindex(key).to_numpy(dtype=np.float64)
        vn = np.where(ids[r] != 0, np.nan_to_num(vn, nan=0.0), 0.0)
        vels[r] = vn

    out = df.copy()
    for r in ROLES:
        has = ids[r] != 0
        if r.endswith("Preceding") or r == "preceding":
            closing = v - vels[r]
        elif r.endswith("Following") or r == "following":
            closing = vels[r] - v
        else:
            closing = np.abs(v - vels[r])
        gap = np.maximum(gaps[r], 0.0)
        ttc = np.full(n, TTC_CAP, dtype=np.float64)
        m = has & (closing > MIN_CLOSING)
        ttc[m] = np.minimum(np.maximum(gap[m], MIN_GAP) / closing[m], TTC_CAP)
        ttc[~has] = 0.0
        out[f"{r}Id"] = ids[r]
        out[f"{r}_V"] = vels[r]
        out[f"{r}_DHW"] = np.where(has, gap, 0.0)
        out[f"{r}_TTC"] = ttc
    out["precedingXVelocity"] = out["preceding_V"]
    out["dhw"] = out["preceding_DHW"]
    out["ttc"] = out["preceding_TTC"]
    out["thw"] = np.where(out["precedingId"] != 0, out["preceding_DHW"] / np.maximum(v, 0.1), 0.0)
    return out


def finalize_columns(df):
    for c in OUT_COLUMNS:
        if c not in df.columns:
            df[c] = 0
    return df[OUT_COLUMNS]
