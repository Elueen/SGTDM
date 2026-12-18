"""
SGTDM model: structured utility terms (Sec. 3.4), context gate (Sec. 3.3) and the
differentiable QRE layer (Sec. 3.5), with switches for every baseline and ablation of the paper.

  * safety maps with role-specific TTC / DHW scales and shared slopes (Eq. 6), alpha in [0, 1]
  * efficiency, comfort and risk terms of both players (Secs. 3.4.2-3.4.4)
  * opponent efficiency dE_opp(Y) = -max(v_r - v_e, 0) * has_r
  * variants: sgtdm, static_qre, nash, mlp; utility_mask / use_gating / use_entropy ablations
"""
import math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

FEATURE_NAMES = ["v_e", "v_c", "ttc_c", "dhw_c", "v_f", "ttc_f", "dhw_f",
                 "v_r", "ttc_r", "dhw_r", "has_c", "has_f", "has_r", "lane_w"]
N_FEATURES = len(FEATURE_NAMES)
UTILITY_MASKS = ("full", "no_risk", "no_comfort", "no_efficiency", "safety_only")


def sp_inv(val):
    return torch.log(torch.expm1(torch.tensor(float(val))))


# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------
def episodes_to_arrays(df):
    """Build the 14-d raw feature matrix and labels from an episode DataFrame."""
    def geta(name, default=0.0):
        if name in df.columns:
            return df[name].to_numpy(dtype=np.float32)
        return np.full(len(df), default, dtype=np.float32)
    is_left = (df["side"].to_numpy() == "left")

    def pick(colL, colR):
        return np.where(is_left, geta(colL), geta(colR)).astype(np.float32)

    X_raw = np.stack([
        geta("xVelocity"), geta("precedingXVelocity"), geta("ttc"), geta("dhw"),
        pick("leftPreceding_V", "rightPreceding_V"), pick("leftPreceding_TTC", "rightPreceding_TTC"),
        pick("leftPreceding_DHW", "rightPreceding_DHW"),
        pick("leftFollowing_V", "rightFollowing_V"), pick("leftFollowing_TTC", "rightFollowing_TTC"),
        pick("leftFollowing_DHW", "rightFollowing_DHW"),
        geta("has_c_preceding"), pick("has_left_preceding", "has_right_preceding"),
        pick("has_left_following", "has_right_following"), geta("lane_width", 3.7),
    ], axis=1).astype(np.float32)
    y_e = geta("y_e")
    y_o = geta("y_o", -1.0)
    w = geta("sample_weight", 1.0)
    return X_raw, y_e, y_o, w


class LCEpisodeDataset(torch.utils.data.Dataset):
    def __init__(self, df, stats=None):
        X_raw, y_e, y_o, w = episodes_to_arrays(df)
        if stats is None:
            mu = X_raw.mean(0)
            std = X_raw.std(0) + 1e-6
        else:
            mu, std = stats
        self.mu, self.std = mu.astype(np.float32), std.astype(np.float32)
        self.X = torch.from_numpy((X_raw - self.mu) / self.std)
        self.X_raw = torch.from_numpy(X_raw)
        self.y_e = torch.from_numpy(y_e)
        self.y_o = torch.from_numpy(y_o)
        self.weight = torch.from_numpy(w)
        self.df = df.reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        return self.X[i], self.X_raw[i], self.y_e[i], self.y_o[i], self.weight[i]


# --------------------------------------------------------------------------------------
# Structured payoff
# --------------------------------------------------------------------------------------
class SafetyMaps(nn.Module):
    """phi(ttc) = sigmoid(k_ttc (ttc - tau)), psi(dhw) = sigmoid(k_dhw (dhw - d)).
    Thresholds for the target-lane front vehicle (f), target-lane rear vehicle (r), the
    opponent's own gap (o) and the current-lane leader (c) are separate unless shared."""
    def __init__(self, shared_thresholds=False, tau0=2.0, d0=5.0, k_ttc0=2.0, k_dhw0=0.8):
        super().__init__()
        self.shared = shared_thresholds
        keys = ["f"] if shared_thresholds else ["f", "r", "o", "c"]
        self.log_tau = nn.ParameterDict({k: nn.Parameter(torch.tensor(math.log(tau0))) for k in keys})
        self.log_ds = nn.ParameterDict({k: nn.Parameter(torch.tensor(math.log(d0))) for k in keys})
        self.k_ttc = nn.Parameter(torch.tensor(float(k_ttc0)))
        self.k_dhw = nn.Parameter(torch.tensor(float(k_dhw0)))

    def _key(self, which):
        return "f" if self.shared else which

    def phi(self, ttc, which="f"):
        tau = torch.exp(self.log_tau[self._key(which)])
        return torch.sigmoid(F.softplus(self.k_ttc) * (ttc - tau))

    def psi(self, dhw, which="f"):
        ds = torch.exp(self.log_ds[self._key(which)])
        return torch.sigmoid(F.softplus(self.k_dhw) * (dhw - ds))

    def thresholds(self):
        return {k: (float(torch.exp(self.log_tau[k])), float(torch.exp(self.log_ds[k]))) for k in self.log_tau}


class PayoffBuilderDelta(nn.Module):
    def __init__(self, gate_scale=0.7, v_lim=33.33, horizon=6.0, utility_mask="full",
                 shared_thresholds=False, gate_form="linear", delta_s_mode="const", risk_factor=0.8):
        super().__init__()
        assert utility_mask in UTILITY_MASKS
        self.risk_factor = float(risk_factor)   # contested-merge factor (Sec. 3.4.4), hand-set, Table 6
        self.sm = SafetyMaps(shared_thresholds=shared_thresholds)
        self.w_e_logits = nn.Parameter(torch.stack([sp_inv(0.8), sp_inv(1.5), sp_inv(0.2), sp_inv(0.3)]))
        self.w_o_logits = nn.Parameter(torch.stack([sp_inv(0.8), sp_inv(0.6), sp_inv(0.2), sp_inv(1.0)]))
        self.alpha_logit = nn.Parameter(torch.tensor(0.0))      # alpha = sigmoid(.) = 0.5 at init
        self.delta_s = nn.Parameter(torch.tensor(0.2))
        # state-dependent contest penalty (Sec. 4.6): delta_s(x) = d0 + d1 (1 - phi_o) + d2 (1 - psi_o),
        # i.e. contesting the merge costs more when the opponent is already closing fast / close
        self.delta_s_mode = delta_s_mode
        self.delta_s_ttc = nn.Parameter(torch.tensor(0.2))
        self.delta_s_dhw = nn.Parameter(torch.tensor(0.2))
        self.c_rec = nn.Parameter(torch.tensor(1.0))
        self.c_opp = nn.Parameter(torch.tensor(1.0))
        self.kappa_lat = nn.Parameter(torch.tensor(1.0))
        self.wC_lat = nn.Parameter(sp_inv(0.05))
        self.wC_lon = nn.Parameter(sp_inv(0.10))
        self.T_min = 1.0          # shortest admissible lane-change duration (s)
        self.v_lim = None if (v_lim is None or v_lim <= 0) else float(v_lim)
        self.T_max = float(horizon)
        self.gate_scale = float(gate_scale)
        self.gate_form = gate_form          # 'linear': 1 + s*tanh(g) (needs s<=1 to stay positive)
                                            # 'exp'   : exp(s*tanh(g)) in (e^-s, e^s), always positive
        self.utility_mask = utility_mask
        m = torch.ones(4)
        if utility_mask == "no_risk":
            m[3] = 0.0
        elif utility_mask == "no_comfort":
            m[2] = 0.0
        elif utility_mask == "no_efficiency":
            m[1] = 0.0
        elif utility_mask == "safety_only":
            m[1:] = 0.0
        self.register_buffer("mask", m)

    def weights(self, batch, gates=None):
        w_e = F.softplus(self.w_e_logits)
        w_o = F.softplus(self.w_o_logits)
        if gates is not None:
            if self.gate_form == "exp":
                g = torch.exp(self.gate_scale * torch.tanh(gates))
            else:
                g = 1.0 + self.gate_scale * torch.tanh(gates)
            w_e = w_e.unsqueeze(0) * g[:, :4]
            w_o = w_o.unsqueeze(0) * g[:, 4:8]
        else:
            w_e = w_e.unsqueeze(0).expand(batch, -1)
            w_o = w_o.unsqueeze(0).expand(batch, -1)
        return w_e * self.mask, w_o * self.mask

    def forward(self, X_raw, gates=None, return_terms=False):
        v_e, v_c, ttc_c, dhw_c, v_f, ttc_f, dhw_f, v_r, ttc_r, dhw_r, has_c, has_f, has_r, lane_w = X_raw.unbind(dim=1)

        def apply_has(x, h):
            return h * x + (1.0 - h)

        phi_f = apply_has(self.sm.phi(ttc_f, "f"), has_f)
        psi_f = apply_has(self.sm.psi(dhw_f, "f"), has_f)
        phi_r = apply_has(self.sm.phi(ttc_r, "r"), has_r)
        psi_r = apply_has(self.sm.psi(dhw_r, "r"), has_r)
        phi_c = apply_has(self.sm.phi(ttc_c, "c"), has_c)
        psi_c = apply_has(self.sm.psi(dhw_c, "c"), has_c)
        phi_o = apply_has(self.sm.phi(ttc_r, "o"), has_r)
        psi_o = apply_has(self.sm.psi(dhw_r, "o"), has_r)

        w_e, w_o = self.weights(X_raw.size(0), gates)
        wSe, wEe, wCe, wRe = w_e.unbind(dim=1)
        wSo, wEo, wCo, wRo = w_o.unbind(dim=1)

        vlim = torch.full_like(v_e, 1e9 if self.v_lim is None else self.v_lim)
        v_future_cur = torch.where(has_c > 0.5, torch.minimum(vlim, v_c), vlim)
        v_future_tar = torch.where(has_f > 0.5, torch.minimum(vlim, v_f), vlim)

        # --- ego: safety, efficiency, comfort, risk (all relative to Keep Lane) ---
        alpha = torch.sigmoid(self.alpha_logit)
        S_e_C = alpha * (phi_f + psi_f) + (1.0 - alpha) * (phi_r + psi_r)
        S_e_K = phi_c + psi_c
        dS_e = S_e_C - S_e_K

        dE_e = v_future_tar - v_future_cur

        # lane-change duration (paper Eq. 17): T_lc = min(T_gap, T_max), where T_gap is the time the
        # target-lane rear vehicle needs to close the current gap (how long the gap stays usable);
        # T_gap = T_max when there is no rear vehicle or it is not closing
        closing_r = (v_r - v_e).clamp(min=0.1)
        T_gap = torch.where(has_r > 0.5, dhw_r.clamp(min=0.0) / closing_r, torch.full_like(v_e, self.T_max))
        T_lc = torch.clamp(torch.minimum(T_gap, torch.full_like(v_e, self.T_max)), self.T_min, self.T_max)
        a_y = self.kappa_lat * lane_w / (T_lc ** 2 + 1e-6)
        a_x_C = (v_future_tar - v_e) / (T_lc + 1e-6)
        a_x_K = (v_future_cur - v_e) / (T_lc + 1e-6)
        C_e_C = F.softplus(self.wC_lat) * (a_y ** 2) + F.softplus(self.wC_lon) * (a_x_C ** 2)
        C_e_K = F.softplus(self.wC_lon) * (a_x_K ** 2)
        dC_e = -(C_e_C - C_e_K)

        succ_Y = 0.5 * (phi_r + psi_r)
        succ_N = self.risk_factor * succ_Y
        risk_C_Y = (1.0 - succ_Y) * F.softplus(self.c_rec)
        risk_C_N = (1.0 - succ_N) * F.softplus(self.c_rec)

        Ue_K_N = torch.zeros_like(dS_e)
        Ue_K_Y = torch.zeros_like(dS_e)
        Ue_C_Y = wSe * dS_e + wEe * dE_e + wCe * dC_e - wRe * risk_C_Y
        Ue_C_N = wSe * dS_e + wEe * dE_e + wCe * dC_e - wRe * risk_C_N

        # --- opponent (target-lane rear vehicle), relative to ego Keep Lane ---
        S_o_Y = phi_o + psi_o
        if self.delta_s_mode == "state":
            delta_s = (F.softplus(self.delta_s) + F.softplus(self.delta_s_ttc) * (1.0 - phi_o)
                       + F.softplus(self.delta_s_dhw) * (1.0 - psi_o)) * has_r + F.softplus(self.delta_s) * (1.0 - has_r)
        else:
            delta_s = F.softplus(self.delta_s)
        S_o_N = S_o_Y - delta_s
        dE_opp_Y = -(v_r - v_e).clamp(min=0.0) * has_r            # Eq. 15
        a_x_oY = (v_r - v_e).clamp(min=0.0) / (T_lc + 1e-6)
        C_o_Y = F.softplus(self.wC_lon) * (a_x_oY ** 2)
        C_o_N = torch.zeros_like(C_o_Y)
        rear_term = ((1.0 - phi_o) + (1.0 - psi_o)) * has_r
        risk_o_CN = F.softplus(self.c_opp) * rear_term
        risk_o_CY = self.risk_factor * risk_o_CN

        B_K_N = torch.zeros_like(S_o_Y)
        B_K_Y = torch.zeros_like(S_o_Y)
        B_C_N = wSo * S_o_N - wRo * risk_o_CN - wCo * C_o_N
        B_C_Y = wSo * S_o_Y + wEo * dE_opp_Y - wRo * risk_o_CY - wCo * C_o_Y

        # index order: rows = ego (K, C); cols = opponent (N, Y)
        A = torch.stack([torch.stack([Ue_K_N, Ue_K_Y], -1), torch.stack([Ue_C_N, Ue_C_Y], -1)], 1)
        B = torch.stack([torch.stack([B_K_N, B_K_Y], -1), torch.stack([B_C_N, B_C_Y], -1)], 1)
        if return_terms:
            terms = dict(dS_e=dS_e, dE_e=dE_e, dC_e=dC_e, risk_C_Y=risk_C_Y, risk_C_N=risk_C_N,
                         S_o_Y=S_o_Y, S_o_N=S_o_N, dE_opp_Y=dE_opp_Y, C_o_Y=C_o_Y,
                         risk_o_CY=risk_o_CY, risk_o_CN=risk_o_CN, w_e=w_e, w_o=w_o, T_lc=T_lc)
            return A, B, terms
        return A, B


class MLPEncoder(nn.Module):
    def __init__(self, in_dim, out_dim, hidden=64, layers=2, dropout=0.0):
        super().__init__()
        blocks, d = [], in_dim
        for _ in range(layers):
            blocks += [nn.Linear(d, hidden), nn.SiLU()]
            if dropout > 0:
                blocks += [nn.Dropout(dropout)]
            d = hidden
        blocks += [nn.Linear(d, out_dim)]
        self.net = nn.Sequential(*blocks)

    def forward(self, x):
        return self.net(x)


class QRELayer(nn.Module):
    """Alternating logit responses for the 2x2 game. lambda = softplus(log_temp).
    `fixed_lambda` disables learning / scheduling (Nash baseline uses a large value)."""
    def __init__(self, iters=40, adv_clip=5.0, lam_init=1.0, fixed_lambda=None):
        super().__init__()
        self.iters = iters
        self.adv_clip = adv_clip
        self.fixed_lambda = fixed_lambda
        self.log_temp = nn.Parameter(torch.log(torch.expm1(torch.tensor(float(lam_init)))))

    def lam(self):
        if self.fixed_lambda is not None:
            return torch.tensor(float(self.fixed_lambda), device=self.log_temp.device)
        return F.softplus(self.log_temp) + 1e-6

    def set_lambda(self, value):
        with torch.no_grad():
            self.log_temp.data = torch.log(torch.expm1(torch.tensor(float(value), device=self.log_temp.device)))

    def forward(self, A, B):
        lam = self.lam()
        n = A.shape[0]
        p = A.new_full((n,), 0.5)
        q = A.new_full((n,), 0.5)
        for _ in range(self.iters):
            Ue_C = q * A[:, 1, 1] + (1 - q) * A[:, 1, 0]
            Ue_K = q * A[:, 0, 1] + (1 - q) * A[:, 0, 0]
            p = torch.sigmoid(lam * torch.clamp(Ue_C - Ue_K, -self.adv_clip, self.adv_clip))
            Uo_Y = p * B[:, 1, 1] + (1 - p) * B[:, 0, 1]
            Uo_N = p * B[:, 1, 0] + (1 - p) * B[:, 0, 0]
            q = torch.sigmoid(lam * torch.clamp(Uo_Y - Uo_N, -self.adv_clip, self.adv_clip))
        joint = torch.stack([(1 - p) * (1 - q), (1 - p) * q, p * (1 - q), p * q], dim=-1)
        # opponent's quantal response GIVEN that the ego changes lane. The yield label in the data
        # is defined with respect to a merge attempt, so this (not the equilibrium q, which tends
        # to 0.5 when p is small) is the quantity supervised by y_o and reported as P(yield).
        q_cond = torch.sigmoid(lam * torch.clamp(B[:, 1, 1] - B[:, 1, 0], -self.adv_clip, self.adv_clip))
        return p, q, joint, q_cond


class LaneChangeGame(nn.Module):
    """
    variant:
      'sgtdm'      gating on, lambda annealed (schedule handled by the trainer)
      'static_qre' gating off, single lambda learned by maximum likelihood (no schedule)
      'nash'       gating on, lambda fixed at a large value (near best response)
    utility_mask and use_gating / use_entropy are the ablation switches.
    """
    def __init__(self, variant="sgtdm", enc_hidden=64, enc_layers=2, enc_dropout=0.0,
                 gate_scale=0.7, qre_iters=40, adv_clip=5.0, v_lim=33.33, horizon=6.0,
                 utility_mask="full", use_gating=True, nash_lambda=50.0, shared_thresholds=False,
                 gate_form="linear", delta_s_mode="const", risk_factor=0.8):
        super().__init__()
        self.variant = variant
        if variant == "static_qre":
            use_gating = False
        self.use_gating = use_gating
        self.encoder = MLPEncoder(N_FEATURES, 8, enc_hidden, enc_layers, enc_dropout) if use_gating else None
        self.payoff = PayoffBuilderDelta(gate_scale=gate_scale, v_lim=v_lim, horizon=horizon,
                                         utility_mask=utility_mask, shared_thresholds=shared_thresholds,
                                         gate_form=gate_form, delta_s_mode=delta_s_mode,
                                         risk_factor=risk_factor)
        self.qre = QRELayer(iters=qre_iters, adv_clip=adv_clip,
                            fixed_lambda=nash_lambda if variant == "nash" else None)

    def forward(self, X_norm, X_raw, return_terms=False):
        gates = self.encoder(X_norm) if self.use_gating else None
        if return_terms:
            A, B, terms = self.payoff(X_raw, gates=gates, return_terms=True)
        else:
            A, B = self.payoff(X_raw, gates=gates)
            terms = None
        p, q, joint, q_cond = self.qre(A, B)
        out = {"p": p, "q": q, "q_cond": q_cond, "joint": joint, "A": A, "B": B}
        if terms is not None:
            out["terms"] = terms
        return out


class LaneChangeMLP(nn.Module):
    """Supervised baseline: same inputs, two sigmoid heads (ego LC, opponent yield)."""
    def __init__(self, enc_hidden=64, enc_layers=2, enc_dropout=0.0):
        super().__init__()
        self.encoder = MLPEncoder(N_FEATURES, enc_hidden, enc_hidden, enc_layers, enc_dropout)
        self.act = nn.SiLU()
        self.head_e = nn.Linear(enc_hidden, 1)
        self.head_o = nn.Linear(enc_hidden, 1)

    def forward(self, X_norm, X_raw=None, return_terms=False):
        h = self.act(self.encoder(X_norm))
        p = torch.sigmoid(self.head_e(h)).squeeze(-1)
        q = torch.sigmoid(self.head_o(h)).squeeze(-1)
        return {"p": p, "q": q, "q_cond": q}


def build_model(variant, args):
    if variant == "mlp":
        return LaneChangeMLP(args.hidden, args.layers, args.dropout)
    return LaneChangeGame(variant=variant, enc_hidden=args.hidden, enc_layers=args.layers,
                          enc_dropout=args.dropout, gate_scale=args.gate_scale, qre_iters=args.qre_iters,
                          adv_clip=args.adv_clip, v_lim=args.v_lim, horizon=args.horizon,
                          utility_mask=args.utility_mask, use_gating=not args.no_gating,
                          nash_lambda=args.nash_lambda, shared_thresholds=args.shared_thresholds,
                          gate_form=getattr(args, "gate_form", "linear"),
                          delta_s_mode=getattr(args, "delta_s_mode", "const"),
                          risk_factor=getattr(args, "risk_factor", 0.8))
