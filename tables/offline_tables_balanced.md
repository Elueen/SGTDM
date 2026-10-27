# Offline results frozen from `results/offline_balanced`


## highD

**Main comparison (highD): ego lane-change decision, balanced protocol (relevant negatives, 1:1)**

| Method | seeds | PR-AUC | Brier | ECE | NLL |
|---|---|---|---|---|---|
| MLP | 3 | 0.952 ± 0.004 | 0.087 ± 0.001 | 0.024 ± 0.006 | 0.289 ± 0.005 |
| Nash | 3 | 0.898 ± 0.016 | 0.143 ± 0.005 | 0.079 ± 0.014 | 0.437 ± 0.022 |
| Static-QRE | 3 | 0.868 ± 0.004 | 0.159 ± 0.005 | 0.067 ± 0.011 | 0.479 ± 0.011 |
| SGTDM (full) | 3 | 0.932 ± 0.001 | 0.120 ± 0.005 | 0.088 ± 0.006 | 0.370 ± 0.011 |

**Main comparison (highD): opponent yield response**

| Method | seeds | PR-AUC | Brier | ECE |
|---|---|---|---|---|
| MLP | 3 | 0.720 ± 0.006 | 0.146 ± 0.003 | 0.038 ± 0.013 |
| Nash | 3 | 0.601 ± 0.045 | 0.153 ± 0.003 | 0.044 ± 0.001 |
| Static-QRE | 3 | 0.623 ± 0.018 | 0.151 ± 0.002 | 0.044 ± 0.012 |
| SGTDM (full) | 3 | 0.723 ± 0.024 | 0.146 ± 0.005 | 0.040 ± 0.014 |

**Payoff ablation (highD): ego decision**

| Method | seeds | PR-AUC | Brier | ECE | NLL |
|---|---|---|---|---|---|
| w/o efficiency | 3 | 0.936 ± 0.004 | 0.120 ± 0.004 | 0.102 ± 0.007 | 0.373 ± 0.010 |
| w/o comfort | 3 | 0.940 ± 0.009 | 0.121 ± 0.004 | 0.099 ± 0.011 | 0.370 ± 0.009 |
| w/o risk | 3 | 0.911 ± 0.007 | 0.127 ± 0.003 | 0.068 ± 0.007 | 0.389 ± 0.006 |
| only safety | 3 | 0.890 ± 0.003 | 0.135 ± 0.002 | 0.070 ± 0.012 | 0.409 ± 0.005 |
| SGTDM (full) | 3 | 0.932 ± 0.001 | 0.120 ± 0.005 | 0.088 ± 0.006 | 0.370 ± 0.011 |

**Payoff ablation (highD): opponent response**

| Method | seeds | PR-AUC | Brier | ECE |
|---|---|---|---|---|
| w/o efficiency | 3 | 0.723 ± 0.006 | 0.146 ± 0.004 | 0.047 ± 0.003 |
| w/o comfort | 3 | 0.718 ± 0.009 | 0.146 ± 0.005 | 0.043 ± 0.002 |
| w/o risk | 3 | 0.724 ± 0.019 | 0.146 ± 0.005 | 0.041 ± 0.010 |
| only safety | 3 | 0.727 ± 0.008 | 0.197 ± 0.004 | 0.173 ± 0.003 |
| SGTDM (full) | 3 | 0.723 ± 0.024 | 0.146 ± 0.005 | 0.040 ± 0.014 |

**Component ablation (highD): ego decision**

| Method | seeds | PR-AUC | Brier | ECE | NLL |
|---|---|---|---|---|---|
| w/o entropy | 3 | 0.934 ± 0.003 | 0.120 ± 0.004 | 0.089 ± 0.011 | 0.367 ± 0.010 |
| w/o gate | 3 | 0.849 ± 0.004 | 0.163 ± 0.003 | 0.083 ± 0.005 | 0.482 ± 0.010 |
| w/o lambda schedule | 3 | 0.928 ± 0.001 | 0.122 ± 0.004 | 0.089 ± 0.011 | 0.373 ± 0.010 |
| SGTDM (full) | 3 | 0.932 ± 0.001 | 0.120 ± 0.005 | 0.088 ± 0.006 | 0.370 ± 0.011 |

**Component ablation (highD): opponent response**

| Method | seeds | PR-AUC | Brier | ECE |
|---|---|---|---|---|
| w/o entropy | 3 | 0.721 ± 0.013 | 0.146 ± 0.005 | 0.036 ± 0.014 |
| w/o gate | 3 | 0.632 ± 0.023 | 0.150 ± 0.002 | 0.022 ± 0.010 |
| w/o lambda schedule | 3 | 0.720 ± 0.003 | 0.144 ± 0.004 | 0.032 ± 0.007 |
| SGTDM (full) | 3 | 0.723 ± 0.024 | 0.146 ± 0.005 | 0.040 ± 0.014 |


## NGSIM

**Main comparison (NGSIM): ego lane-change decision, balanced protocol (relevant negatives, 1:1)**

| Method | seeds | PR-AUC | Brier | ECE | NLL |
|---|---|---|---|---|---|
| MLP | 3 | 0.892 ± 0.007 | 0.133 ± 0.002 | 0.026 ± 0.002 | 0.414 ± 0.006 |
| Nash | 3 | 0.844 ± 0.030 | 0.166 ± 0.017 | 0.042 ± 0.008 | 0.514 ± 0.042 |
| Static-QRE | 3 | 0.833 ± 0.003 | 0.171 ± 0.003 | 0.037 ± 0.003 | 0.507 ± 0.009 |
| SGTDM (full) | 3 | 0.879 ± 0.006 | 0.144 ± 0.003 | 0.034 ± 0.006 | 0.445 ± 0.009 |

**Main comparison (NGSIM): opponent yield response**

| Method | seeds | PR-AUC | Brier | ECE |
|---|---|---|---|---|
| MLP | 3 | 0.482 ± 0.023 | 0.115 ± 0.003 | 0.034 ± 0.009 |
| Nash | 3 | 0.325 ± 0.080 | 0.125 ± 0.004 | 0.021 ± 0.013 |
| Static-QRE | 3 | 0.289 ± 0.017 | 0.128 ± 0.003 | 0.020 ± 0.007 |
| SGTDM (full) | 3 | 0.500 ± 0.022 | 0.113 ± 0.001 | 0.028 ± 0.003 |

**Payoff ablation (NGSIM): ego decision**

| Method | seeds | PR-AUC | Brier | ECE | NLL |
|---|---|---|---|---|---|
| w/o efficiency | 3 | 0.890 ± 0.006 | 0.135 ± 0.003 | 0.025 ± 0.003 | 0.421 ± 0.009 |
| w/o comfort | 3 | 0.814 ± 0.009 | 0.176 ± 0.002 | 0.100 ± 0.005 | 0.521 ± 0.004 |
| w/o risk | 3 | 0.864 ± 0.010 | 0.154 ± 0.005 | 0.031 ± 0.003 | 0.463 ± 0.015 |
| only safety | 3 | 0.725 ± 0.009 | 0.197 ± 0.001 | 0.074 ± 0.001 | 0.572 ± 0.001 |
| SGTDM (full) | 3 | 0.879 ± 0.006 | 0.144 ± 0.003 | 0.034 ± 0.006 | 0.445 ± 0.009 |

**Payoff ablation (NGSIM): opponent response**

| Method | seeds | PR-AUC | Brier | ECE |
|---|---|---|---|---|
| w/o efficiency | 3 | 0.474 ± 0.013 | 0.116 ± 0.000 | 0.026 ± 0.004 |
| w/o comfort | 3 | 0.496 ± 0.021 | 0.113 ± 0.001 | 0.032 ± 0.005 |
| w/o risk | 3 | 0.489 ± 0.025 | 0.114 ± 0.002 | 0.027 ± 0.005 |
| only safety | 3 | 0.477 ± 0.014 | 0.127 ± 0.001 | 0.094 ± 0.001 |
| SGTDM (full) | 3 | 0.500 ± 0.022 | 0.113 ± 0.001 | 0.028 ± 0.003 |

**Component ablation (NGSIM): ego decision**

| Method | seeds | PR-AUC | Brier | ECE | NLL |
|---|---|---|---|---|---|
| w/o entropy | 3 | 0.883 ± 0.006 | 0.144 ± 0.003 | 0.038 ± 0.009 | 0.442 ± 0.011 |
| w/o gate | 3 | 0.826 ± 0.003 | 0.174 ± 0.004 | 0.034 ± 0.005 | 0.515 ± 0.014 |
| w/o lambda schedule | 3 | 0.878 ± 0.005 | 0.146 ± 0.004 | 0.039 ± 0.001 | 0.444 ± 0.010 |
| SGTDM (full) | 3 | 0.879 ± 0.006 | 0.144 ± 0.003 | 0.034 ± 0.006 | 0.445 ± 0.009 |

**Component ablation (NGSIM): opponent response**

| Method | seeds | PR-AUC | Brier | ECE |
|---|---|---|---|---|
| w/o entropy | 3 | 0.499 ± 0.018 | 0.113 ± 0.001 | 0.026 ± 0.003 |
| w/o gate | 3 | 0.282 ± 0.015 | 0.128 ± 0.003 | 0.017 ± 0.006 |
| w/o lambda schedule | 3 | 0.489 ± 0.023 | 0.114 ± 0.001 | 0.033 ± 0.003 |
| SGTDM (full) | 3 | 0.500 ± 0.022 | 0.113 ± 0.001 | 0.028 ± 0.003 |
