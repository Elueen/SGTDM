#!/bin/bash --login
#SBATCH -p gpuL
#SBATCH -G 1
#SBATCH -n 4
#SBATCH -t 0-12
#SBATCH -J sgtdm_ds
#SBATCH -o logs/deltas_%A_%a.txt
#SBATCH --array=0-1
# State-dependent contest penalty delta_s(x) (Sec. 4.6, Table 12), 3 seeds.   sbatch slurm/deltas.sh
PY=${PY:-python}
cd "${SGTDM_ROOT:-$(dirname "$0")/..}"
DS=( highd ngsim ); D=${DS[${SLURM_ARRAY_TASK_ID:-0}]}
for s in 0 1 2; do
  OUT="results/offline_natural/$D/sgtdm_deltas_state/seed$s"; [ -f "$OUT/metrics.json" ] && continue
  $PY sgtdm_train.py --episodes "episodes/$D/episodes_full_*.csv" --dataset $D --run_name sgtdm_deltas_state \
     --variant sgtdm --gate_form exp --gate_scale 2.5 --delta_s_mode state --seed $s --epochs 20 \
     --out_root results/offline_natural --log_every 5 --threads 4
done
