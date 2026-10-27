#!/bin/bash --login
#SBATCH -p serial
#SBATCH -n 1
#SBATCH -t 0-6
#SBATCH -J sgtdm_scale
#SBATCH -o logs/simscale_%A_%a.txt
#SBATCH --array=0-17
# Hazard-multiplier sweep (Sec. 4.5, Fig. 5c,d): learned policies with k = 2, 4, 8 (seed 0) on every scenario x regime.
#   OUT_ROOT=results/sim_scale sbatch slurm/sim_scale.sh
cd "${SGTDM_ROOT:-$(dirname "$0")/..}"
PY=${PY:-python}
export SGTDM_THREADS=1
SCEN=(highd us101 i80)
POL=(sgtdm mlp nash static_qre sgtdm_nogate sgtdm_no_risk)
IDX=${SLURM_ARRAY_TASK_ID:-0}
s=${SCEN[$(( IDX / 6 ))]}; p=${POL[$(( IDX % 6 ))]}
for r in medium dense; do for k in 2 4 8; do
  $PY sim/run_batch.py --scenario $s --regime $r --policy $p --seeds 0 --models_root results/offline_natural \
     --out_root ${OUT_ROOT:-results/sim_scale} --hazard_scale $k --tag "k$k" 2>&1 | grep -vE 'Warning|torch.load' | tail -1 | cut -c1-120
done; done
echo "finished $s $p"
