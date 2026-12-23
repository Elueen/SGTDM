# SGTDM

Code, trained models and results for *SGTDM: A Structured Game-Theoretic Decision Model for Interactive Lane-Change Decision-Making in Mixed Traffic Environments* (accepted in Transportation Research Part C, TRC-26-01999).

SGTDM models a discretionary lane change as a two-player game between the ego vehicle and the target-lane rear vehicle. Each payoff is a weighted sum of four utility terms (safety, efficiency, comfort, risk), the weights are gated by a context encoder, and a differentiable quantal-response-equilibrium (QRE) layer lets the model be trained end to end on highD and NGSIM. It is evaluated offline on both datasets and in closed loop in SUMO.

## Setup

```
conda env create -f environment.yml
conda activate sgtdm
```

Python 3.10, PyTorch 2.5.1, SUMO 1.25.0. Every script runs on CPU; training used one NVIDIA GPU (CUDA 12.1).

## Layout

| Path | Content |
|---|---|
| `prep_*_10hz.py`, `lc_prep_common.py`, `build_episodes.py`, `human_lc_rate.py` | preprocessing to 10 Hz, decision windows and labels |
| `sgtdm_model.py`, `sgtdm_train.py`, `sgtdm_metrics.py`, `sam.py`, `calibrate_models.py` | model, training, metrics, SAM optimiser, Platt scaling |
| `freeze_tables.py`, `eval_transfer.py`, `analysis_*.py`, `fig_*_paper.py` | offline tables and figures |
| `sim/` | SUMO scenarios, car-following calibration, closed-loop runner, case studies |
| `slurm/` | exact arguments of every training and simulation run in the paper |
| `results/`, `tables/`, `figures/` | trained models and metrics, manuscript tables, manuscript figures |

`results/` holds four sets of runs, three seeds each:

| Directory | Content |
|---|---|
| `offline_natural/<dataset>/<variant>/seed<k>/` | `model.pt`, `config.json`, `norm_stats.json`, `metrics.json`, `calibration.json`, `train_log.csv`; `val_preds.csv.gz` for MLP, Nash, Static-QRE and SGTDM |
| `offline_balanced/` | the same models under the balanced protocol |
| `sim_faithful/<scenario>/<policy>/seed<k>/` | closed-loop runs at hazard multiplier 1: `metrics.json`, `events.csv`, `per_vehicle.csv`; `trajectories.csv.gz` for the eight case-study runs only |
| `sim_scale/` | `metrics.json` of closed-loop runs at hazard multipliers 2, 4 and 8 |

Variants: `sgtdm` (full model), `mlp`, `nash`, `static_qre`, `sgtdm_nogate`, `sgtdm_no_risk`, `sgtdm_no_comfort`, `sgtdm_no_efficiency`, `sgtdm_safety_only`, `sgtdm_noent`, `sgtdm_nolsch`, `sgtdm_deltas_state`, `sens_*` (sensitivity, seed 0 only).

The raw and preprocessed datasets and the trajectories of the other closed-loop runs (14 MB per run) are not included.

## Reproducing the paper

### 1. Tables and figures from the shipped results (minutes)

```
python freeze_tables.py --root results/offline_natural  --out tables/offline_tables.md            # Tables 8–10
python freeze_tables.py --root results/offline_balanced --out tables/offline_tables_balanced.md   # Table 16
python analysis_confusion_gap.py                                                                     # Tables 19, 20
python sim/summarize_sim.py --root results/sim_faithful --out tables/sim_faithful.md                 # Tables 15, 17
python fig_regimes_paper.py    --table tables/regimes_highd.csv --out figures/fig_regimes.pdf        # Fig. 3
python fig_behaviour_paper.py  --out figures/fig_behaviour.pdf                                        # Fig. 4
python fig_robustness_paper.py --out figures/fig_robustness.pdf                                       # Fig. 5
python sim/case_study.py --root results/sim_faithful --scenario highd_medium --vehicle flow_fast.37  --out figures/case_highd_medium.png   # Fig. 6
python sim/case_study.py --root results/sim_faithful --scenario i80_dense    --vehicle flow_fast.424 --out figures/case_i80_dense.png     # Fig. 7
```

The remaining tables are shipped in `tables/`:

| Table | File |
|---|---|
| 11 (learned parameters) | `learned_params.md` |
| 12 (sensitivity) | `sensitivity.md` |
| 13 (car-following calibration) | `cf_calibration_highd.csv`, `cf_calibration_i80.csv` |
| 15 (human lane-change frequency) | `human_lc_rate.md` |
| 18 (transfer) | `transfer.md`; recomputing it with `eval_transfer.py` needs the decision windows of step 3 |

### 2. Closed-loop evaluation from the shipped models (hours, needs SUMO)

```
python sim/make_scenarios.py --out sim/scenarios --only highd --regimes medium dense --tau 1.0 --action_step 1.0 --min_gap 2.5
python sim/make_scenarios.py --out sim/scenarios --only us101 i80 --regimes medium dense --tau 1.0 --action_step 1.0 --min_gap 1.5
python sim/run_batch.py --scenario highd --regime medium --policy sgtdm --seeds 0,1,2 \
       --models_root results/offline_natural --out_root results/sim_rerun               # one cell of the grid
python sim/summarize_sim.py --root results/sim_rerun --out tables/sim_rerun.md
```

`slurm/sim.sh` runs the full grid (3 scenarios × 2 regimes × 8 policies × 3 seeds) and `slurm/sim_scale.sh` the hazard-multiplier sweep. `sim/scenarios/` already contains the scenario files used in the paper. With SUMO 1.25.0 and the same seed, `metrics.json` should be reproduced exactly.

### 3. Retraining from the raw data (days, needs the datasets and a GPU)

The datasets cannot be redistributed. Obtain highD (https://www.highd-dataset.com, research licence) and the NGSIM US-101 and I-80 trajectory files (https://data.transportation.gov), and place them under `data/` (60 highD recordings), `dataN/us-101/` and `dataN/i-80/`.

```
python prep_highd_10hz.py --root data --recs 1-60 --workers 8
python prep_ngsim_10hz.py --files dataN/us-101/*.csv dataN/i-80/*.csv --workers 6
python build_episodes.py --files "data/*_tracks_10hz.csv"  --out_dir episodes/highd --stride_s 6 --maintain_rule safe
python build_episodes.py --files "dataN/*/*_10hz.csv"     --out_dir episodes/ngsim --stride_s 2 --maintain_rule safe
python human_lc_rate.py

python sgtdm_train.py --episodes "episodes/highd/episodes_full_*.csv" --dataset highd --run_name sgtdm \
       --variant sgtdm --gate_form exp --gate_scale 2.5 --seed 0 --epochs 20 --out_root results/offline_natural
python calibrate_models.py --roots results/offline_natural
```

The `sgtdm_train.py` call trains one model; the scripts in `slurm/` list the arguments of every variant. `eval_transfer.py`, `analysis_behaviour.py`, `analysis_gates.py` and `analysis_regimes.py` then produce `tables/transfer.*`, `behaviour_*.csv`, `gates.csv` and `regimes_*.csv`.

The selected checkpoint is the epoch with the lowest validation ego negative log-likelihood. Retrained models match the reported means within the reported standard deviations, not bit for bit.

## Licence

Code: MIT (see `LICENSE`). highD and NGSIM keep their own licences and are not part of this repository; the models and result files in `results/` are derived from them and are for research use only.

## Contact

Xinyue Liu, University of Manchester. Corresponding author: Fanlin Meng.
