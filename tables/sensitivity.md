# One-at-a-time sensitivity of SGTDM (validation PR-AUC, mean ± std over seeds; results/offline_natural/*/sens_*)

| Setting | highD ego | highD opp | NGSIM ego | NGSIM opp |
|---|---|---|---|---|
| default, 3 seeds (gate exp 2.5, λ_end 2.0, clip 5, horizon 6 s, entropy 1e-3, hidden 64) | 0.347 ± 0.015 | 0.709 ± 0.006 | 0.126 ± 0.030 | 0.586 ± 0.027 |
| default, seed 0 only (reference for the single-seed rows below) | 0.360 | 0.704 | 0.163 | 0.608 |
| advantage clip 10 | 0.356 | 0.711 | 0.156 | 0.588 |
| advantage clip 2.5 | 0.292 | 0.650 | 0.168 | 0.505 |
| entropy weight 1e-2 | 0.361 | 0.701 | 0.159 | 0.609 |
| linear gate, scale 1.0 | 0.323 | 0.688 | 0.141 | 0.590 |
| gate scale 1.5 | 0.322 | 0.588 | 0.165 | 0.564 |
| gate scale 3.5 | 0.321 | 0.685 | 0.175 | 0.584 |
| encoder width 128 | 0.308 | 0.616 | 0.153 | 0.595 |
| encoder width 32 | 0.349 | 0.713 | 0.150 | 0.589 |
| horizon 4 s | 0.321 | 0.700 | 0.162 | 0.558 |
| horizon 8 s | 0.351 | 0.715 | 0.158 | 0.604 |
| λ_end 1.0 | 0.320 | 0.662 | 0.170 | 0.606 |
| λ_end 4.0 | 0.334 | 0.721 | 0.162 | 0.606 |
| state-dependent δ_s (R3-2) | 0.336 ± 0.008 | 0.703 ± 0.011 | 0.129 ± 0.030 | 0.572 ± 0.043 |
