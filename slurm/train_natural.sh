#!/bin/bash --login
#SBATCH -p gpuA
#SBATCH -G 1
#SBATCH -n 4
#SBATCH -t 1-0
#SBATCH -J sgtdm_nat
#SBATCH -o logs/natural_%A_%a.txt
#SBATCH --array=0-10
#
# Natural protocol (main results, Sec. 4.1.2): train and validate on ALL windows,
# class-balanced BCE with prior-corrected outputs, opponent supervised on its conditional response.
#   sbatch slurm/train_natural.sh highd | ngsim      (OUT_ROOT, EPOCHS, SEEDS overridable)
# Run from the repository root (or set SGTDM_ROOT); PY selects the Python interpreter.
DATASET=${1:-highd}
SEEDS=${SEEDS:-0 1 2}
EPOCHS=${EPOCHS:-20}
GATE=${GATE:-"--gate_form exp --gate_scale 2.5"}      # SGTDM gate configuration of the paper
MLP_EXTRA=${MLP_EXTRA:-"--hidden 128"}               # MLP configuration of the paper
OUT_ROOT=${OUT_ROOT:-results/offline_natural}
PY=${PY:-python}
cd "${SGTDM_ROOT:-$(dirname "$0")/..}"
mkdir -p logs
VARIANTS=(
  "sgtdm|--variant sgtdm $GATE"
  "mlp|--variant mlp $MLP_EXTRA"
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
ENTRY=${VARIANTS[${SLURM_ARRAY_TASK_ID:-0}]}
NAME=${ENTRY%%|*}; EXTRA=${ENTRY#*|}
EP="episodes/$DATASET/episodes_full_*.csv"
echo "dataset=$DATASET variant=$NAME extra=[$EXTRA] host=$(hostname) out=$OUT_ROOT"
for s in $SEEDS; do
  OUT="$OUT_ROOT/$DATASET/$NAME/seed$s"
  if [ -f "$OUT/metrics.json" ]; then echo "skip $OUT"; continue; fi
  $PY sgtdm_train.py --episodes "$EP" --dataset "$DATASET" --run_name "$NAME" $EXTRA \
     --seed $s --epochs $EPOCHS --out_root $OUT_ROOT --log_every 5 --threads 4
done
echo "finished $DATASET/$NAME"
