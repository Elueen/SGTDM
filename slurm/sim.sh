#!/bin/bash --login
#SBATCH -p serial
#SBATCH -n 1
#SBATCH -t 0-8
#SBATCH -J sgtdm_sim
#SBATCH -o logs/sim_%A_%a.txt
#SBATCH --array=0-47
#
# Closed-loop grid (Sec. 5.2, Tables 15 and 17): 3 scenarios x 2 regimes x 8 policies = 48 array tasks, 3 seeds each.
#   MODELS_ROOT=results/offline_natural OUT_ROOT=results/sim_faithful sbatch slurm/sim.sh
cd "${SGTDM_ROOT:-$(dirname "$0")/..}"
PY=${PY:-python}
export SGTDM_THREADS=1
MODELS_ROOT=${MODELS_ROOT:-results/offline_natural}
OUT_ROOT=${OUT_ROOT:-results/sim_faithful}
SEEDS=${SEEDS:-0,1,2}
EXTRA=${EXTRA:-}
HSCALE=${HSCALE:-1.0}

SCEN=(highd us101 i80)
REG=(medium dense)
POL=(lc2013 mobil sgtdm mlp nash static_qre sgtdm_nogate sgtdm_no_risk)
IDX=${SLURM_ARRAY_TASK_ID:-0}
s=${SCEN[$(( IDX / 16 ))]}
r=${REG[$(( (IDX / 8) % 2 ))]}
p=${POL[$(( IDX % 8 ))]}
echo "task=$IDX scenario=$s regime=$r policy=$p models=$MODELS_ROOT host=$(hostname)"
$PY sim/run_batch.py --scenario $s --regime $r --policy $p --seeds $SEEDS --models_root $MODELS_ROOT --out_root $OUT_ROOT --hazard_scale $HSCALE $EXTRA
echo "finished task $IDX"
