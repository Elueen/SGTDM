"""
Closed-loop evaluation of lane-change policies in SUMO (Sec. 5 of the paper).

  python sim/closed_loop.py --policy sgtdm --model_dir results/offline_natural/highd/sgtdm/seed0 \
         --sumocfg sim/scenarios/highd_medium.sumocfg --seed 0 --out_dir results/sim_faithful/highd_medium/sgtdm/seed0

Policies
  lc2013      controlled vehicles keep SUMO's default lane-change model (no TraCI decisions)
  mobil       MOBIL incentive criterion on top of IDM accelerations
  <learned>   any run directory produced by sgtdm_train.py (model.pt + config.json +
              norm_stats.json): sgtdm, nash, static_qre, mlp, sgtdm_nogate, ... The same 14-D
              feature vector as in training is built from the simulation state.

Decision interface (learned policies and MOBIL)
  * controlled vehicles = all vehicles of --controlled_type (default car_fast); background
    vehicles are untouched (LC2013)
  * controlled vehicles get laneChangeMode 512: no autonomous lane changes, TraCI requests are
    executed by SUMO with its own gap / safety checks and speed adaptation ("SUMO handles the
    underlying longitudinal and lateral motion and safety checks", paper Sec. 5.1.2)
  * every --decision_dt seconds the policy evaluates the left and the right candidate lane
    (one two-player game each), converts each change probability into a per-step hazard over
    the --horizon window (scaled by --hazard_scale), samples the two sides and requests a lane
    change to the firing side with the larger probability if the candidate gap passes a minimal
    safety gate (TTC >= --gate_ttc to both target-lane neighbours and bumper gaps >= --gate_dhw)
  * a request stays pending for --lc_duration seconds; a new request is not issued while one
    is pending or within --min_interval seconds after a completed change

Implementation note: all vehicle states are read once per step through TraCI subscriptions and
the neighbour relations (leader / follower / adjacent-lane leader & follower) are computed
locally from lane index and lane position, which keeps the per-step cost at a few milliseconds.

Outputs (out_dir)
  trajectories.csv   one row per controlled vehicle per step (lane, speed, acc, gaps, TTCs, probs)
  events.csv         lane-change requests / completions / aborts, collisions
  per_vehicle.csv    per-vehicle metrics
  metrics.json       aggregate metrics (Table 10) for this run
"""
import os
import sys
import json
import math
import time
import argparse
import random
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

TTC_CAP = 200.0


def ttc_of(gap, closing):
    if gap is None or not np.isfinite(gap):
        return 0.0
    if closing > 0.1:
        return float(min(max(gap, 0.5) / closing, TTC_CAP))
    return TTC_CAP


# --------------------------------------------------------------------------------------
# frame state from subscriptions
# --------------------------------------------------------------------------------------
class FrameState:
    """Vehicle states of one step and neighbour queries computed from (lane index, front position)."""

    def __init__(self, res, VAR, max_dist=200.0):
        ids, lane, pos, v, a, ln = [], [], [], [], [], []
        for vid, d in res.items():
            lane_id = d.get(VAR["lane_id"], "")
            if not lane_id or lane_id.startswith(":"):
                continue
            ids.append(vid)
            lane.append(int(d[VAR["lane_index"]]))
            pos.append(float(d[VAR["lane_pos"]]))        # front bumper position along the lane
            v.append(float(d[VAR["speed"]]))
            a.append(float(d[VAR["accel"]]))
            ln.append(float(d[VAR["length"]]))
        self.ids = np.array(ids)
        self.lane = np.array(lane, dtype=int)
        self.pos = np.array(pos, dtype=float)
        self.v = np.array(v, dtype=float)
        self.a = np.array(a, dtype=float)
        self.len = np.array(ln, dtype=float)
        self.index = {vid: i for i, vid in enumerate(ids)}
        self.max_dist = max_dist
        self._by_lane = {}
        for L in np.unique(self.lane):
            m = np.flatnonzero(self.lane == L)
            order = np.argsort(self.pos[m])
            self._by_lane[int(L)] = m[order]

    def _neigh(self, i, L):
        """nearest leader and follower of vehicle i on lane L (bumper gaps, >=0)."""
        rows = self._by_lane.get(int(L))
        if rows is None:
            return None, None
        rear_i = self.pos[i] - self.len[i]        # rear bumper of ego
        front_i = self.pos[i]
        rear_n = self.pos[rows] - self.len[rows]
        front_n = self.pos[rows]
        same = rows == i
        lead_mask = (rear_n >= front_i) & ~same
        fol_mask = (front_n <= rear_i) & ~same
        leader = follower = None
        if lead_mask.any():
            j = rows[lead_mask][np.argmin(rear_n[lead_mask])]
            gap = self.pos[j] - self.len[j] - front_i
            if gap <= self.max_dist:
                leader = dict(id=self.ids[j], gap=float(gap), v=float(self.v[j]), a=float(self.a[j]))
        if fol_mask.any():
            j = rows[fol_mask][np.argmax(front_n[fol_mask])]
            gap = rear_i - self.pos[j]
            if gap <= self.max_dist:
                follower = dict(id=self.ids[j], gap=float(gap), v=float(self.v[j]), a=float(self.a[j]))
        return leader, follower

    def same_lane(self, vid):
        i = self.index[vid]
        return self._neigh(i, self.lane[i])

    def side(self, vid, side, n_lanes):
        i = self.index[vid]
        L = self.lane[i] + (1 if side == "left" else -1)
        if L < 0 or L >= n_lanes:
            return None
        leader, follower = self._neigh(i, L)
        # a vehicle overlapping longitudinally on the target lane blocks the gap entirely
        rows = self._by_lane.get(int(L))
        blocked = False
        if rows is not None:
            rear_n = self.pos[rows] - self.len[rows]
            front_n = self.pos[rows]
            blocked = bool(np.any((front_n > self.pos[i] - self.len[i]) & (rear_n < self.pos[i])))
        return dict(lead_id=leader["id"] if leader else None, lead_gap=leader["gap"] if leader else None,
                    lead_v=leader["v"] if leader else None, fol_id=follower["id"] if follower else None,
                    fol_gap=follower["gap"] if follower else None, fol_v=follower["v"] if follower else None,
                    blocked=blocked)


def features(v_e, leader, si, lane_w):
    """14-D raw feature vector in the training order (see sgtdm_model.FEATURE_NAMES)."""
    v_c = ttc_c = dhw_c = has_c = 0.0
    if leader is not None:
        v_c, dhw_c, has_c = leader["v"], leader["gap"], 1.0
        ttc_c = ttc_of(dhw_c, v_e - v_c)
    v_f = ttc_f = dhw_f = has_f = 0.0
    if si["lead_id"] is not None:
        v_f, dhw_f, has_f = si["lead_v"], si["lead_gap"], 1.0
        ttc_f = ttc_of(dhw_f, v_e - v_f)
    v_r = ttc_r = dhw_r = has_r = 0.0
    if si["fol_id"] is not None:
        v_r, dhw_r, has_r = si["fol_v"], si["fol_gap"], 1.0
        ttc_r = ttc_of(dhw_r, v_r - v_e)
    return np.array([v_e, v_c, ttc_c, dhw_c, v_f, ttc_f, dhw_f, v_r, ttc_r, dhw_r,
                     has_c, has_f, has_r, lane_w], dtype=np.float32)


# --------------------------------------------------------------------------------------
# policies
# --------------------------------------------------------------------------------------
class LearnedPolicy:
    def __init__(self, model_dir, device="cpu"):
        import torch
        torch.set_num_threads(int(os.environ.get('SGTDM_THREADS', '2')))
        from sgtdm_model import build_model
        cfg = json.load(open(os.path.join(model_dir, "config.json")))
        ns = json.load(open(os.path.join(model_dir, "norm_stats.json")))
        self.mu = np.array(ns["mu"], dtype=np.float32)
        self.std = np.array(ns["std"], dtype=np.float32)
        self.variant = cfg["variant"]
        # undo the positive-class re-weighting of the training loss (see sgtdm_train.prior_correct)
        self.pw_e = cfg.get("pos_weight_e") or 1.0
        self.pw_o = cfg.get("pos_weight_o") or 1.0
        self.opp_target = cfg.get("opp_target", "eq")
        # post-hoc Platt calibration fitted on the run's validation set (calibrate_models.py), if present
        self.calib = None
        cpath = os.path.join(model_dir, "calibration.json")
        if os.path.exists(cpath) and not os.environ.get("SGTDM_NO_CALIB"):
            self.calib = json.load(open(cpath))
        self.model = build_model(cfg["variant"], argparse.Namespace(**cfg)).to(device)
        state = torch.load(os.path.join(model_dir, "model.pt"), map_location=device)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        self.model.load_state_dict(state, strict=False)   # older checkpoints lack the optional delta_s params
        self.model.eval()
        self.torch = torch
        self.device = device

    def change_probs(self, X_left, X_right):
        Xs = [x for x in (X_left, X_right) if x is not None]
        if not Xs:
            return None, None, None, None
        Xr = np.stack(Xs)
        Xn = (Xr - self.mu) / self.std
        with self.torch.no_grad():
            out = self.model(self.torch.from_numpy(Xn).to(self.device), self.torch.from_numpy(Xr).to(self.device))
        def platt(x, key):
            if self.calib and key in self.calib:
                a, b = self.calib[key]["a"], self.calib[key]["b"]
                x = np.clip(x, 1e-6, 1 - 1e-6)
                return 1.0 / (1.0 + np.exp(-(a * np.log(x / (1 - x)) + b)))
            return x
        p = out["p"].cpu().numpy()
        p = platt(p / (p + self.pw_e * (1.0 - p)), "ego").tolist()
        qk = "q_cond" if (self.opp_target == "cond" and "q_cond" in out) else "q"
        q = out[qk].cpu().numpy()
        q = platt(q / (q + self.pw_o * (1.0 - q)), "opp").tolist()
        res, k = [], 0
        for x in (X_left, X_right):
            if x is None:
                res.append((None, None))
            else:
                res.append((p[k], q[k]))
                k += 1
        return res[0][0], res[1][0], res[0][1], res[1][1]


def idm_accel(v, s, v_lead, v0=33.33, T=1.5, s0=2.0, a_max=1.5, b=3.0):
    s = max(s, 0.1)
    dv = v - v_lead
    s_star = s0 + max(0.0, v * T + v * dv / (2.0 * math.sqrt(a_max * b)))
    return a_max * (1.0 - (v / max(v0, 0.1)) ** 4 - (s_star / s) ** 2)


class MobilPolicy:
    """MOBIL (Kesting et al. 2007) with IDM accelerations; politeness p, threshold a_thr, b_safe."""

    def __init__(self, politeness=0.3, a_thr=0.1, b_safe=3.0, v0=33.33, veh_len=4.5):
        self.p, self.a_thr, self.b_safe, self.v0, self.L = politeness, a_thr, b_safe, v0, veh_len

    def incentive(self, v_e, leader, follower, si):
        v0 = self.v0
        g_lead_old = leader["gap"] if leader else 1e6
        v_lead_old = leader["v"] if leader else v_e
        g_lead_new = si["lead_gap"] if si["lead_id"] else 1e6
        v_lead_new = si["lead_v"] if si["lead_id"] else v_e
        a_old = idm_accel(v_e, g_lead_old, v_lead_old, v0=v0)
        a_new = idm_accel(v_e, g_lead_new, v_lead_new, v0=v0)
        d_newf = 0.0
        if si["fol_id"]:
            a_nf_old = idm_accel(si["fol_v"], si["fol_gap"] + self.L + g_lead_new, v_lead_new, v0=v0)
            a_nf_new = idm_accel(si["fol_v"], si["fol_gap"], v_e, v0=v0)
            if a_nf_new < -self.b_safe:
                return None
            d_newf = a_nf_new - a_nf_old
        d_oldf = 0.0
        if follower:
            a_of_old = idm_accel(follower["v"], follower["gap"], v_e, v0=v0)
            a_of_new = idm_accel(follower["v"], follower["gap"] + self.L + g_lead_old, v_lead_old, v0=v0)
            d_oldf = a_of_new - a_of_old
        inc = (a_new - a_old) + self.p * (d_newf + d_oldf)
        return inc if inc > self.a_thr else None


def gate_ok(si, v_e, args):
    """Minimal safety gate on the candidate gap (the paper's 'safety threshold')."""
    if si.get("blocked"):
        return False
    if si["lead_id"] is not None:
        if si["lead_gap"] < args.gate_dhw or ttc_of(si["lead_gap"], v_e - si["lead_v"]) < args.gate_ttc:
            return False
    if si["fol_id"] is not None:
        if si["fol_gap"] < args.gate_dhw or ttc_of(si["fol_gap"], si["fol_v"] - v_e) < args.gate_ttc:
            return False
    return True


# --------------------------------------------------------------------------------------
# simulation loop
# --------------------------------------------------------------------------------------
def run(args):
    if args.backend == "libsumo":
        import libsumo as traci          # in-process SUMO: no socket latency
    else:
        import traci
    from traci import constants as tc
    VAR = dict(speed=tc.VAR_SPEED, accel=tc.VAR_ACCELERATION, lane_index=tc.VAR_LANE_INDEX,
               lane_pos=tc.VAR_LANEPOSITION, lane_id=tc.VAR_LANE_ID, length=tc.VAR_LENGTH, vtype=tc.VAR_TYPE)
    random.seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    policy = None
    if args.policy == "mobil":
        policy = MobilPolicy(args.mobil_politeness, args.mobil_a_thr, args.mobil_b_safe)
    elif args.policy != "lc2013":
        policy = LearnedPolicy(args.model_dir)

    cmd = [args.sumo, "-c", args.sumocfg, "--seed", str(args.seed), "--start", "--quit-on-end",
           "--step-length", str(args.step)]
    if args.backend == "libsumo":
        traci.start(cmd)
    else:
        traci.start(cmd, label=f"run{os.getpid()}_{args.seed}")
    # one context subscription on the (single) edge delivers every vehicle's state with each step,
    # and a simulation subscription delivers departed / colliding ids: one round trip per step
    edge_id = [e for e in traci.edge.getIDList() if not e.startswith(":")][0]
    n_lanes = traci.edge.getLaneNumber(edge_id)
    lane_w = float(traci.lane.getWidth(f"{edge_id}_0"))
    traci.edge.subscribeContext(edge_id, tc.CMD_GET_VEHICLE_VARIABLE, 1e6, list(VAR.values()))
    traci.simulation.subscribe([tc.VAR_DEPARTED_VEHICLES_IDS, tc.VAR_COLLIDING_VEHICLES_IDS])

    state = {}
    rows, events = [], []
    collisions = 0
    frame = 0
    decide_every = max(1, int(round(args.decision_dt / args.step)))
    t_start = time.time()
    try:
        while traci.simulation.getMinExpectedNumber() > 0 and frame < args.max_steps:
            traci.simulationStep()
            frame += 1
            now = frame * args.step
            sim_res = traci.simulation.getSubscriptionResults()
            res = traci.edge.getContextSubscriptionResults(edge_id) or {}
            for vid in sim_res.get(tc.VAR_DEPARTED_VEHICLES_IDS, ()):
                if res.get(vid, {}).get(VAR["vtype"]) == args.controlled_type:
                    state[vid] = dict(pending=None, since=None, last_complete=-1e9,
                                      requests=0, completed=0, aborted=0)
                    if policy is not None:
                        traci.vehicle.setLaneChangeMode(vid, args.lc_mode)
            coll = sim_res.get(tc.VAR_COLLIDING_VEHICLES_IDS, ())
            if coll:
                collisions += max(1, len(coll) // 2)
                events.append(dict(t=now, id=";".join(coll), event="collision"))

            fs = FrameState(res, VAR)
            do_decide_frame = frame % decide_every == 0
            for vid, st in state.items():
                if vid not in fs.index:
                    continue
                i = fs.index[vid]
                lane_idx = int(fs.lane[i])
                v_e, a_e, x = float(fs.v[i]), float(fs.a[i]), float(fs.pos[i])
                leader, follower = fs.same_lane(vid)

                if st["pending"] is not None:
                    if lane_idx == st["pending"]:
                        st["pending"] = None
                        st["last_complete"] = now
                        st["completed"] += 1
                        events.append(dict(t=now, id=vid, event="lc_completed", lane=lane_idx))
                    elif now - st["since"] > args.lc_duration + 1.0:
                        st["pending"] = None
                        st["aborted"] += 1
                        events.append(dict(t=now, id=vid, event="lc_aborted", lane=lane_idx))

                p_left = p_right = q_left = q_right = None
                decided = ""
                if (policy is not None and do_decide_frame and st["pending"] is None
                        and now - st["last_complete"] >= args.min_interval and x > args.warmup_dist):
                    si_l = fs.side(vid, "left", n_lanes)
                    si_r = fs.side(vid, "right", n_lanes)
                    target = None
                    if isinstance(policy, LearnedPolicy):
                        X_l = features(v_e, leader, si_l, lane_w) if si_l is not None else None
                        X_r = features(v_e, leader, si_r, lane_w) if si_r is not None else None
                        p_left, p_right, q_left, q_right = policy.change_probs(X_l, X_r)
                        cands = []
                        if p_left is not None:
                            cands.append((p_left, lane_idx + 1, si_l))
                        if p_right is not None:
                            cands.append((p_right, lane_idx - 1, si_r))
                        if cands:
                            # each side's p is the probability of a lane change to THAT side within
                            # the training horizon (6 s); convert each to a per-decision-step hazard
                            # (so the expected number of lane changes matches the model's own
                            # prediction) and sample the two sides independently; if both fire,
                            # take the side with the larger p. --hazard_scale k multiplies p.
                            fired = []
                            for p_side, tgt, si in cands:
                                pk = min(max(p_side * args.hazard_scale, 0.0), 1.0 - 1e-6)
                                h = 1.0 - (1.0 - pk) ** (args.decision_dt / args.horizon)
                                if random.random() < h:
                                    fired.append((p_side, tgt, si))
                            if fired:
                                fired.sort(key=lambda c: -c[0])
                                p_best, tgt, si_best = fired[0]
                                if gate_ok(si_best, v_e, args):
                                    target = tgt
                    else:
                        best = None
                        for si, tgt in ((si_l, lane_idx + 1), (si_r, lane_idx - 1)):
                            if si is None:
                                continue
                            inc = policy.incentive(v_e, leader, follower, si)
                            if inc is not None and gate_ok(si, v_e, args) and (best is None or inc > best[0]):
                                best = (inc, tgt)
                        if best is not None:
                            target = best[1]
                    if target is not None:
                        try:
                            traci.vehicle.changeLane(vid, int(target), args.lc_duration)
                            st["pending"], st["since"] = int(target), now
                            st["requests"] += 1
                            decided = "L" if target > lane_idx else "R"
                            events.append(dict(t=now, id=vid, event="lc_request", lane=lane_idx,
                                               target=int(target), p_left=p_left, p_right=p_right))
                        except traci.TraCIException:
                            pass

                rows.append(dict(
                    frame=frame, t=now, id=vid, lane=lane_idx, x=x, v=v_e, a=a_e,
                    lead_gap=leader["gap"] if leader else np.nan, lead_v=leader["v"] if leader else np.nan,
                    ttc_front=ttc_of(leader["gap"], v_e - leader["v"]) if leader else np.nan,
                    fol_gap=follower["gap"] if follower else np.nan,
                    ttc_rear=ttc_of(follower["gap"], follower["v"] - v_e) if follower else np.nan,
                    fol_acc=follower["a"] if follower else np.nan,
                    p_left=p_left, p_right=p_right, q_left=q_left, q_right=q_right, decided=decided,
                    pending=st["pending"] if st["pending"] is not None else -1,
                ))
    finally:
        traci.close()

    df = pd.DataFrame(rows)
    ev = pd.DataFrame(events)
    df.to_csv(os.path.join(args.out_dir, "trajectories.csv"), index=False)
    ev.to_csv(os.path.join(args.out_dir, "events.csv"), index=False)
    per_v, agg = compute_metrics(df, ev, state, args)
    per_v.to_csv(os.path.join(args.out_dir, "per_vehicle.csv"), index=False)
    agg.update(dict(policy=args.policy, model_dir=args.model_dir, sumocfg=args.sumocfg, seed=args.seed,
                    collisions=collisions, n_controlled=len(state), steps=frame, wall_s=time.time() - t_start))
    with open(os.path.join(args.out_dir, "metrics.json"), "w") as f:
        json.dump(agg, f, indent=1, default=float)
    print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in agg.items()}))
    return agg


# --------------------------------------------------------------------------------------
# metrics (Table 10)
# --------------------------------------------------------------------------------------
def compute_metrics(df, ev, state, args):
    recs = []
    dt = args.step
    if len(df) == 0:
        return pd.DataFrame(), {}
    for vid, d in df.groupby("id"):
        d = d.sort_values("frame")
        if len(d) < 5:
            continue
        v = d["v"].to_numpy()
        a = d["a"].to_numpy()
        lane = d["lane"].to_numpy()
        lc = int((np.diff(lane) != 0).sum())
        dist = float(np.sum(v) * dt)
        ttc_f = d["ttc_front"].to_numpy(dtype=float)
        ttc_valid = ttc_f[np.isfinite(ttc_f) & (ttc_f > 0) & (ttc_f < TTC_CAP)]
        jerk = np.diff(a) / dt
        st = state.get(vid, {})
        unnecessary = 0
        if len(ev) and "event" in ev.columns:
            comp = ev[(ev["id"] == vid) & (ev["event"] == "lc_completed")]
            for _, e in comp.iterrows():
                t = e["t"]
                before = d[(d.t >= t - 5.0) & (d.t < t)]
                after = d[(d.t > t) & (d.t <= t + 5.0)]
                if len(before) > 5 and len(after) > 5:
                    gain_v = after["v"].mean() - before["v"].mean()
                    tb = before["ttc_front"].replace(TTC_CAP, np.nan).mean()
                    ta = after["ttc_front"].replace(TTC_CAP, np.nan).mean()
                    gain_ttc = (ta - tb) if np.isfinite(ta) and np.isfinite(tb) else 0.0
                    if gain_v < 0.5 and gain_ttc < 0.5:
                        unnecessary += 1
        fol_acc = d["fol_acc"].to_numpy(dtype=float)
        recs.append(dict(
            id=vid, travel_time=float(len(d) * dt), distance=dist, avg_speed=float(v.mean()),
            lc_count=lc, lc_per_km=lc / max(dist / 1000.0, 1e-3),
            min_ttc=float(ttc_valid.min()) if ttc_valid.size else np.nan,
            near_miss_rate=float(np.mean((ttc_f > 0) & (ttc_f < args.near_miss_ttc))),
            ttc_lt_1_5=float(np.mean((ttc_f > 0) & (ttc_f < 1.5))),
            ttc_lt_2=float(np.mean((ttc_f > 0) & (ttc_f < 2.0))),
            ttc_lt_3=float(np.mean((ttc_f > 0) & (ttc_f < 3.0))),
            rear_ttc_lt_2=float(np.mean(np.isfinite(d["ttc_rear"].to_numpy(dtype=float)) & (d["ttc_rear"].to_numpy(dtype=float) > 0) & (d["ttc_rear"].to_numpy(dtype=float) < 2.0))),
            acc_rms=float(np.sqrt(np.mean(a ** 2))),
            jerk_rms=float(np.sqrt(np.mean(jerk ** 2))) if jerk.size else np.nan,
            fol_brake_max=float(-np.nanmin(fol_acc)) if np.isfinite(fol_acc).any() else np.nan,
            requests=st.get("requests", 0), completed=st.get("completed", 0), aborted=st.get("aborted", 0),
            unnecessary_lc=unnecessary,
        ))
    per_v = pd.DataFrame(recs)
    agg = {}
    if len(per_v):
        for c in ["travel_time", "avg_speed", "lc_per_km", "min_ttc", "near_miss_rate", "ttc_lt_1_5", "ttc_lt_2",
                  "ttc_lt_3", "rear_ttc_lt_2", "acc_rms", "jerk_rms", "fol_brake_max"]:
            agg[f"{c}_mean"] = float(per_v[c].mean(skipna=True))
            agg[f"{c}_std"] = float(per_v[c].std(skipna=True, ddof=0))
        req = int(per_v["requests"].sum())
        comp = int(per_v["completed"].sum())
        agg["lc_success_rate"] = float(comp / req) if req > 0 else float("nan")
        agg["unnecessary_lc_ratio"] = float(per_v["unnecessary_lc"].sum() / comp) if comp > 0 else float("nan")
        agg["lc_total"] = int(per_v["lc_count"].sum())
        agg["n_vehicles"] = int(len(per_v))
    return per_v, agg


def get_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--model_dir", default=None, help="run directory with model.pt / config.json / norm_stats.json")
    ap.add_argument("--sumocfg", required=True)
    ap.add_argument("--sumo", default=os.environ.get("SUMO_BINARY", "sumo"))
    ap.add_argument("--backend", default="libsumo", choices=["libsumo", "traci"])
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--step", type=float, default=0.1)
    ap.add_argument("--max_steps", type=int, default=8000)
    ap.add_argument("--controlled_type", default="car_fast")
    ap.add_argument("--lc_mode", type=int, default=512)
    ap.add_argument("--decision_dt", type=float, default=0.5)
    ap.add_argument("--horizon", type=float, default=6.0, help="prediction horizon of the model (s)")
    ap.add_argument("--hazard_scale", type=float, default=1.0, help="multiplier on the window probability before the hazard conversion")
    ap.add_argument("--lc_duration", type=float, default=3.0)
    ap.add_argument("--min_interval", type=float, default=3.0)
    ap.add_argument("--warmup_dist", type=float, default=20.0)
    ap.add_argument("--gate_ttc", type=float, default=1.0)
    ap.add_argument("--gate_dhw", type=float, default=2.0)
    ap.add_argument("--near_miss_ttc", type=float, default=1.0)
    ap.add_argument("--mobil_politeness", type=float, default=0.3)
    ap.add_argument("--mobil_a_thr", type=float, default=0.1)
    ap.add_argument("--mobil_b_safe", type=float, default=3.0)
    return ap


if __name__ == "__main__":
    run(get_parser().parse_args())
