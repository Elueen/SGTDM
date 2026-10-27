# Offline results frozen from `results/offline_natural`


## highD

**Main comparison (highD): ego lane-change decision, natural protocol**

| Method | seeds | PR-AUC | Brier | ECE | NLL |
|---|---|---|---|---|---|
| MLP | 3 | 0.388 ± 0.022 | 0.014 ± 0.000 | 0.007 ± 0.002 | 0.058 ± 0.000 |
| Nash | 3 | 0.333 ± 0.006 | 0.015 ± 0.000 | 0.011 ± 0.001 | 0.066 ± 0.000 |
| Static-QRE | 3 | 0.193 ± 0.002 | 0.016 ± 0.000 | 0.010 ± 0.000 | 0.075 ± 0.001 |
| SGTDM (full) | 3 | 0.347 ± 0.015 | 0.015 ± 0.000 | 0.011 ± 0.000 | 0.066 ± 0.001 |

**Main comparison (highD): opponent yield response**

| Method | seeds | PR-AUC | Brier | ECE |
|---|---|---|---|---|
| MLP | 3 | 0.718 ± 0.011 | 0.103 ± 0.003 | 0.033 ± 0.006 |
| Nash | 3 | 0.693 ± 0.062 | 0.107 ± 0.008 | 0.025 ± 0.004 |
| Static-QRE | 3 | 0.484 ± 0.013 | 0.121 ± 0.001 | 0.012 ± 0.003 |
| SGTDM (full) | 3 | 0.709 ± 0.006 | 0.101 ± 0.001 | 0.025 ± 0.001 |

**Payoff ablation (highD): ego decision**

| Method | seeds | PR-AUC | Brier | ECE | NLL |
|---|---|---|---|---|---|
| w/o efficiency | 3 | 0.296 ± 0.007 | 0.015 ± 0.000 | 0.011 ± 0.000 | 0.068 ± 0.001 |
| w/o comfort | 3 | 0.356 ± 0.012 | 0.015 ± 0.000 | 0.011 ± 0.000 | 0.066 ± 0.001 |
| w/o risk | 3 | 0.345 ± 0.007 | 0.015 ± 0.000 | 0.011 ± 0.000 | 0.065 ± 0.001 |
| only safety | 3 | 0.274 ± 0.007 | 0.015 ± 0.000 | 0.007 ± 0.000 | 0.068 ± 0.000 |
| SGTDM (full) | 3 | 0.347 ± 0.015 | 0.015 ± 0.000 | 0.011 ± 0.000 | 0.066 ± 0.001 |

**Payoff ablation (highD): opponent response**

| Method | seeds | PR-AUC | Brier | ECE |
|---|---|---|---|---|
| w/o efficiency | 3 | 0.633 ± 0.030 | 0.114 ± 0.001 | 0.032 ± 0.008 |
| w/o comfort | 3 | 0.713 ± 0.011 | 0.099 ± 0.001 | 0.020 ± 0.001 |
| w/o risk | 3 | 0.719 ± 0.005 | 0.100 ± 0.001 | 0.023 ± 0.002 |
| only safety | 3 | 0.715 ± 0.007 | 0.133 ± 0.001 | 0.146 ± 0.003 |
| SGTDM (full) | 3 | 0.709 ± 0.006 | 0.101 ± 0.001 | 0.025 ± 0.001 |

**Component ablation (highD): ego decision**

| Method | seeds | PR-AUC | Brier | ECE | NLL |
|---|---|---|---|---|---|
| w/o entropy | 3 | 0.325 ± 0.027 | 0.015 ± 0.000 | 0.011 ± 0.000 | 0.066 ± 0.001 |
| w/o gate | 3 | 0.183 ± 0.027 | 0.017 ± 0.000 | 0.010 ± 0.000 | 0.076 ± 0.001 |
| w/o lambda schedule | 3 | 0.314 ± 0.021 | 0.015 ± 0.000 | 0.011 ± 0.000 | 0.066 ± 0.000 |
| SGTDM (full) | 3 | 0.347 ± 0.015 | 0.015 ± 0.000 | 0.011 ± 0.000 | 0.066 ± 0.001 |

**Component ablation (highD): opponent response**

| Method | seeds | PR-AUC | Brier | ECE |
|---|---|---|---|---|
| w/o entropy | 3 | 0.693 ± 0.017 | 0.104 ± 0.004 | 0.024 ± 0.002 |
| w/o gate | 3 | 0.477 ± 0.022 | 0.121 ± 0.001 | 0.010 ± 0.002 |
| w/o lambda schedule | 3 | 0.705 ± 0.007 | 0.101 ± 0.001 | 0.026 ± 0.002 |
| SGTDM (full) | 3 | 0.709 ± 0.006 | 0.101 ± 0.001 | 0.025 ± 0.001 |


## NGSIM

**Main comparison (NGSIM): ego lane-change decision, natural protocol**

| Method | seeds | PR-AUC | Brier | ECE | NLL |
|---|---|---|---|---|---|
| MLP | 3 | 0.233 ± 0.030 | 0.010 ± 0.000 | 0.007 ± 0.001 | 0.048 ± 0.001 |
| Nash | 3 | 0.109 ± 0.014 | 0.011 ± 0.000 | 0.008 ± 0.000 | 0.059 ± 0.001 |
| Static-QRE | 3 | 0.107 ± 0.024 | 0.010 ± 0.000 | 0.007 ± 0.000 | 0.054 ± 0.001 |
| SGTDM (full) | 3 | 0.126 ± 0.030 | 0.010 ± 0.000 | 0.006 ± 0.001 | 0.052 ± 0.001 |

**Main comparison (NGSIM): opponent yield response**

| Method | seeds | PR-AUC | Brier | ECE |
|---|---|---|---|---|
| MLP | 3 | 0.654 ± 0.004 | 0.095 ± 0.001 | 0.013 ± 0.003 |
| Nash | 3 | 0.587 ± 0.010 | 0.103 ± 0.003 | 0.033 ± 0.004 |
| Static-QRE | 3 | 0.288 ± 0.008 | 0.128 ± 0.001 | 0.014 ± 0.003 |
| SGTDM (full) | 3 | 0.586 ± 0.027 | 0.105 ± 0.002 | 0.031 ± 0.008 |

**Payoff ablation (NGSIM): ego decision**

| Method | seeds | PR-AUC | Brier | ECE | NLL |
|---|---|---|---|---|---|
| w/o efficiency | 3 | 0.133 ± 0.032 | 0.010 ± 0.000 | 0.007 ± 0.000 | 0.051 ± 0.000 |
| w/o comfort | 3 | 0.067 ± 0.006 | 0.010 ± 0.000 | 0.007 ± 0.001 | 0.056 ± 0.002 |
| w/o risk | 3 | 0.112 ± 0.026 | 0.010 ± 0.000 | 0.005 ± 0.000 | 0.051 ± 0.001 |
| only safety | 3 | 0.026 ± 0.003 | 0.010 ± 0.000 | 0.007 ± 0.000 | 0.057 ± 0.002 |
| SGTDM (full) | 3 | 0.126 ± 0.030 | 0.010 ± 0.000 | 0.006 ± 0.001 | 0.052 ± 0.001 |

**Payoff ablation (NGSIM): opponent response**

| Method | seeds | PR-AUC | Brier | ECE |
|---|---|---|---|---|
| w/o efficiency | 3 | 0.589 ± 0.004 | 0.105 ± 0.001 | 0.041 ± 0.003 |
| w/o comfort | 3 | 0.581 ± 0.014 | 0.104 ± 0.003 | 0.023 ± 0.003 |
| w/o risk | 3 | 0.606 ± 0.005 | 0.104 ± 0.001 | 0.033 ± 0.007 |
| only safety | 3 | 0.593 ± 0.023 | 0.117 ± 0.002 | 0.097 ± 0.001 |
| SGTDM (full) | 3 | 0.586 ± 0.027 | 0.105 ± 0.002 | 0.031 ± 0.008 |

**Component ablation (NGSIM): ego decision**

| Method | seeds | PR-AUC | Brier | ECE | NLL |
|---|---|---|---|---|---|
| w/o entropy | 3 | 0.126 ± 0.035 | 0.010 ± 0.000 | 0.006 ± 0.000 | 0.052 ± 0.000 |
| w/o gate | 3 | 0.104 ± 0.020 | 0.010 ± 0.000 | 0.006 ± 0.000 | 0.054 ± 0.001 |
| w/o lambda schedule | 3 | 0.138 ± 0.025 | 0.010 ± 0.000 | 0.006 ± 0.001 | 0.051 ± 0.001 |
| SGTDM (full) | 3 | 0.126 ± 0.030 | 0.010 ± 0.000 | 0.006 ± 0.001 | 0.052 ± 0.001 |

**Component ablation (NGSIM): opponent response**

| Method | seeds | PR-AUC | Brier | ECE |
|---|---|---|---|---|
| w/o entropy | 3 | 0.580 ± 0.020 | 0.106 ± 0.002 | 0.025 ± 0.003 |
| w/o gate | 3 | 0.280 ± 0.001 | 0.128 ± 0.001 | 0.012 ± 0.003 |
| w/o lambda schedule | 3 | 0.613 ± 0.004 | 0.102 ± 0.000 | 0.035 ± 0.008 |
| SGTDM (full) | 3 | 0.586 ± 0.027 | 0.105 ± 0.002 | 0.031 ± 0.008 |
