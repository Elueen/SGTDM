#!/bin/bash --login
#SBATCH -p gpuL
#SBATCH -G 1
#SBATCH -n 4
#SBATCH -t 0-8
#SBATCH -J sgtdm_bal
#SBATCH -o logs/balanced_%A_%a.txt
#SBATCH --array=0-10
# Balanced protocol (relevant negatives sub-sampled 1:1, Appendix A) with the configuration of the paper.
#   sbatch slurm/train_balanced.sh highd | ngsim
DATASET=${1:-highd}
PY=${PY:-python}
GATE="--gate_form exp --gate_scale 2.5"
cd "${SGTDM_ROOT:-$(dirname "$0")/..}"
VARIANTS=(
  "sgtdm|--variant sgtdm $GATE"
  "mlp|--variant mlp --hidden 128"
  "nash|--variant nash $GATE"
  "static_qre|--variant static_qre"
  "sgtdm_nogate|--variant sgtdm --no_gating"
  "sgtdm_no_risk|--variant sgtdm $GATE --utility_mask no_risk"
  "sgtdm_no_comfort|--variant sgtdm $GATE --utility_mask no_comfort"
  "sgtdm_no_efficiency|--variant sgtdm $GATE --utility_mask no_efficiency"
  "sgtdm_safety_only|--variant sgtdm $GATE --utility_mask safety_only"
  "sgtdm_noent|--variant sgtdm $GATE --no_entropy"
  "sgtdm_nolsch|--variant sgtdm $GATE --no_lambda_schedule"
)
E=${VARIANTS[${SLURM_ARRAY_TASK_ID:-0}]}; NAME=${E%%|*}; EXTRA=${E#*|}
if [ "$DATASET" = "highd" ]; then EP="episodes/highd/episodes_[0-9]*.csv"; else EP="episodes/ngsim/episodes_trajectories-*.csv"; fi
for s in 0 1 2; do
  OUT="results/offline_balanced/$DATASET/$NAME/seed$s"; [ -f "$OUT/metrics.json" ] && continue
  $PY sgtdm_train.py --episodes "$EP" --dataset $DATASET \
     --run_name $NAME $EXTRA --seed $s --epochs 60 --out_root results/offline_balanced --log_every 20 --threads 4
done
echo "finished $DATASET/$NAME"
