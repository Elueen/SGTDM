#!/bin/bash --login
#SBATCH -p gpuA
#SBATCH -G 1
#SBATCH -n 4
#SBATCH -t 0-12
#SBATCH -J sgtdm_sens
#SBATCH -o logs/sens_%A_%a.txt
#SBATCH --array=0-11
#
# Sensitivity analysis (Sec. 4.6, Table 12): one hand-set setting changed at a time, full SGTDM,
# natural protocol, seed 0.   sbatch slurm/sensitivity.sh highd | ngsim
DATASET=${1:-highd}
EPOCHS=${EPOCHS:-20}
PY=${PY:-python}
cd "${SGTDM_ROOT:-$(dirname "$0")/..}"
BASE="--gate_form exp --gate_scale 2.5"     # SGTDM configuration of the paper (one setting varied at a time)
SETTINGS=(
  "gate_scale_1.5|--gate_form exp --gate_scale 1.5"
  "gate_scale_3.5|--gate_form exp --gate_scale 3.5"
  "gate_linear_1.0|--gate_form linear --gate_scale 1.0"
  "lambda_end_1.0|$BASE --lambda_end 1.0"
  "lambda_end_4.0|$BASE --lambda_end 4.0"
  "adv_clip_2.5|$BASE --adv_clip 2.5"
  "adv_clip_10|$BASE --adv_clip 10.0"
  "horizon_4|$BASE --horizon 4.0"
  "horizon_8|$BASE --horizon 8.0"
  "entropy_tau_0.01|$BASE --entropy_tau 0.01"
  "hidden_32|$BASE --hidden 32"
  "hidden_128|$BASE --hidden 128"
)
ENTRY=${SETTINGS[${SLURM_ARRAY_TASK_ID:-0}]}
NAME=sens_${ENTRY%%|*}; EXTRA=${ENTRY#*|}
OUT="results/offline_natural/$DATASET/$NAME/seed0"
[ -f "$OUT/metrics.json" ] && { echo "skip $OUT"; exit 0; }
echo "dataset=$DATASET $NAME [$EXTRA]"
$PY sgtdm_train.py --episodes "episodes/$DATASET/episodes_full_*.csv" --dataset "$DATASET" --run_name "$NAME" \
   --variant sgtdm $EXTRA --seed 0 --epochs $EPOCHS --out_root results/offline_natural --log_every 5 --threads 4
