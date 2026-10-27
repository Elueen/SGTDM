# Cross-dataset transfer (validation vehicles of the target dataset; mean ± std over seeds)


## trained on highd: in-domain (highd) vs transfer (ngsim)

| Method | ego PR-AUC in-domain | ego PR-AUC transfer | retained | opp PR-AUC in-domain | opp PR-AUC transfer | retained |
|---|---|---|---|---|---|---|
| MLP | 0.388 ± 0.022 | 0.073 ± 0.018 | 19 % | 0.718 ± 0.011 | 0.560 ± 0.035 | 78 % |
| Nash | 0.333 ± 0.006 | 0.033 ± 0.011 | 10 % | 0.693 ± 0.062 | 0.531 ± 0.080 | 77 % |
| Static-QRE | 0.193 ± 0.003 | 0.079 ± 0.023 | 41 % | 0.488 ± 0.011 | 0.289 ± 0.006 | 59 % |
| SGTDM | 0.347 ± 0.015 | 0.042 ± 0.009 | 12 % | 0.709 ± 0.006 | 0.548 ± 0.030 | 77 % |
| SGTDM w/o gate | 0.183 ± 0.027 | 0.072 ± 0.027 | 39 % | 0.479 ± 0.021 | 0.289 ± 0.008 | 60 % |

## trained on ngsim: in-domain (ngsim) vs transfer (highd)

| Method | ego PR-AUC in-domain | ego PR-AUC transfer | retained | opp PR-AUC in-domain | opp PR-AUC transfer | retained |
|---|---|---|---|---|---|---|
| MLP | 0.233 ± 0.030 | 0.020 ± 0.001 | 9 % | 0.654 ± 0.004 | 0.259 ± 0.006 | 40 % |
| Nash | 0.109 ± 0.014 | 0.076 ± 0.007 | 70 % | 0.587 ± 0.010 | 0.469 ± 0.018 | 80 % |
| Static-QRE | 0.109 ± 0.024 | 0.100 ± 0.012 | 91 % | 0.289 ± 0.008 | 0.475 ± 0.016 | 164 % |
| SGTDM | 0.127 ± 0.029 | 0.048 ± 0.011 | 38 % | 0.586 ± 0.027 | 0.433 ± 0.031 | 74 % |
| SGTDM w/o gate | 0.096 ± 0.022 | 0.066 ± 0.005 | 68 % | 0.279 ± 0.001 | 0.455 ± 0.007 | 163 % |
