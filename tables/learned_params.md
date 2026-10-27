# Learned parameters of the full SGTDM model (mean ± std over 3 seeds, results/offline_natural)

Safety maps are soft: phi(TTC)=sigmoid(k_ttc (TTC - tau)), psi(DHW)=sigmoid(k_dhw (DHW - d)); with small k the 'threshold' is a scale, not a cut-off.

| Parameter | highD | NGSIM |
|---|---|---|
| base weight ego safety (w_e) | 0.18 ± 0.00 | 0.46 ± 0.19 |
| base weight opp safety (w_o) | 0.31 ± 0.01 | 0.52 ± 0.12 |
| base weight ego efficiency (w_e) | 0.01 ± 0.00 | 1.08 ± 0.13 |
| base weight opp efficiency (w_o) | 0.10 ± 0.01 | 0.28 ± 0.17 |
| base weight ego comfort (w_e) | 0.23 ± 0.02 | 0.30 ± 0.03 |
| base weight opp comfort (w_o) | 0.55 ± 0.20 | 0.70 ± 0.21 |
| base weight ego risk (w_e) | 0.43 ± 0.02 | 0.38 ± 0.02 |
| base weight opp risk (w_o) | 0.36 ± 0.02 | 0.48 ± 0.17 |
| tau_c (s), current-lane leader | 9.34 ± 0.26 | 3.35 ± 0.59 |
| d_c (m), current-lane leader | 1.35 ± 0.44 | 3.17 ± 1.01 |
| tau_f (s), target-lane leader | 6.75 ± 0.28 | 3.99 ± 0.31 |
| d_f (m), target-lane leader | 0.04 ± 0.01 | 4.43 ± 0.66 |
| tau_r (s), target-lane follower | 0.16 ± 0.01 | 1.58 ± 0.39 |
| d_r (m), target-lane follower | 0.37 ± 0.19 | 1.79 ± 0.89 |
| tau_o (s), opponent's own view | 0.85 ± 0.26 | 1.34 ± 0.34 |
| d_o (m), opponent's own view | 2.11 ± 0.45 | 2.11 ± 0.52 |
| k_ttc | 0.25 ± 0.00 | 1.45 ± 0.14 |
| k_dhw | 2.29 ± 0.82 | 0.47 ± 0.05 |
| alpha | 0.83 ± 0.06 | 0.55 ± 0.02 |
| delta_s | 0.31 ± 0.01 | 0.52 ± 0.12 |
| c_recovery | 1.60 ± 0.05 | 1.52 ± 0.06 |
| c_opp | 0.49 ± 0.03 | 0.66 ± 0.23 |
| kappa_lat | 2.08 ± 0.33 | 1.43 ± 0.10 |
| alpha_y | 0.21 ± 0.06 | 0.08 ± 0.01 |
| alpha_x | 0.09 ± 0.01 | 0.15 ± 0.01 |
| lambda | 1.74 ± 0.08 | 0.90 ± 0.03 |

T_min = 1 s and T_max = 6 s are fixed. lambda follows the annealing schedule 0.8 -> 2.0 over 20 epochs; the reported value is the schedule value at the validation-selected epoch (highD epochs 14-17, NGSIM epochs 1-2).
