# SGTDM: Structured Game-Theoretic Decision Model for interactive lane-change decision-making in mixed traffic

Code, trained models and result files for the paper *SGTDM: A Structured Game-Theoretic Decision Model for Interactive Lane-Change Decision-Making in Mixed Traffic Environments* (accepted for publication in Transportation Research Part C, manuscript TRC-26-01999).

SGTDM represents a discretionary lane change as a two-player game between the ego vehicle and the target-lane rear vehicle. The payoff of each player is a weighted sum of four physically defined utility terms (safety, efficiency, comfort, risk), the weights are gated by a small context encoder, and the game is solved by a differentiable quantal-response-equilibrium (QRE) layer so that all parameters are learned end to end from naturalistic trajectory data (highD and NGSIM). The learned model is evaluated offline on both datasets and deployed in closed loop in SUMO.

## Repository layout

| Path | Content |
|---|---|
| `lc_prep_common.py`, `prep_highd_10hz.py`, `prep_ngsim_10hz.py` | bring the raw datasets to a common 10 Hz representation (Sec. 4.1.2) |
| `build_episodes.py` | extract decision windows and labels (Sec. 4.1.2, Tables 3 and 4) |
| `human_lc_rate.py` | human lane-change frequency reference (Table 15) |
| `sgtdm_model.py`, `sgtdm_train.py`, `sgtdm_metrics.py`, `sam.py` | model, training loop, metrics, SAM optimiser (Secs. 3 and 4.1.4) |
| `calibrate_models.py` | Platt scaling of the validation probabilities before closed-loop deployment (Sec. 4.1.4) |
| `freeze_tables.py`, `eval_transfer.py`, `analysis_*.py`, `fig_*_paper.py` | tables and figures of Sec. 4 |
| `sim/` | SUMO scenarios, car-following calibration, closed-loop runner and the tables and figures of Sec. 5 |
| `slurm/` | the SLURM array scripts that produced the training and simulation grids (cluster-specific, given as a record of the exact configurations) |
| `results/` | trained models, metrics and predictions (see below) |
| `tables/` | every table of the manuscript as Markdown or CSV |
| `figures/` | the figures of the manuscript |
| `environment.yml` | the software environment |

## What is in `results/`

| Directory | Content | Manuscript |
|---|---|---|
| `results/offline_natural/<dataset>/<variant>/seed<k>/` | `model.pt`, `config.json`, `norm_stats.json`, `metrics.json`, `calibration.json`, `train_log.csv` for every model of the natural protocol (3 seeds), and `val_preds.csv.gz` (validation predictions) for MLP, Nash, Static-QRE and SGTDM | Tables 8–12, 18–20, Figs. 3–5 |
| `results/offline_balanced/` | the same models trained under the balanced protocol | Table 16 (Appendix A) |
| `results/sim_faithful/<scenario>/<policy>/seed<k>/` | closed-loop runs at hazard multiplier k = 1: `metrics.json`, `events.csv` (every request, completion and abort), `per_vehicle.csv`, and `trajectories.csv.gz` for the eight runs shown in the case studies | Tables 15 and 17, Figs. 6 and 7 |
| `results/sim_scale/` | closed-loop runs at hazard multipliers 2, 4 and 8 (`metrics.json`) | Fig. 5c,d |

Vehicle trajectories of the other closed-loop runs (14 MB per run) and the raw and preprocessed datasets are not included. Variant names: `sgtdm` (full model), `mlp`, `nash`, `static_qre`, `sgtdm_nogate`, `sgtdm_no_risk`, `sgtdm_no_comfort`, `sgtdm_no_efficiency`, `sgtdm_safety_only`, `sgtdm_noent`, `sgtdm_nolsch`, `sgtdm_deltas_state`, `sens_*` (sensitivity analysis, seed 0 only).

## Environment

```
conda env create -f environment.yml
conda activate sgtdm
```

Python 3.10, PyTorch 2.5.1, SUMO 1.25.0. Training was done on one NVIDIA GPU (CUDA 12.1); every script below runs on CPU.

## Reproducing the paper

There are three levels. The first needs nothing but this repository and takes minutes. The second needs SUMO and takes a few hours. The third needs the raw datasets, which we are not allowed to redistribute, and a GPU.

### Level 1. Rebuild every table and figure from the shipped results (minutes, no data needed)

```
python freeze_tables.py --root results/offline_natural  --out tables/offline_tables.md            # Tables 8–10 (+ _learned_params.csv for Table 11)
python freeze_tables.py --root results/offline_balanced --out tables/offline_tables_balanced.md   # Table 16
python analysis_confusion_gap.py                                                                     # Tables 19 and 20
python sim/summarize_sim.py --root results/sim_faithful --out tables/sim_faithful.md                 # Tables 15 and 17
python fig_behaviour_paper.py  --out figures/fig_behaviour.pdf                                        # Fig. 4 (from tables/behaviour_*.csv)
python fig_regimes_paper.py    --table tables/regimes_highd.csv --out figures/fig_regimes.pdf        # Fig. 3 (from tables/regimes_highd.csv)
python fig_robustness_paper.py --out figures/fig_robustness.pdf                                       # Fig. 5 (from tables/transfer.csv, results/sim_faithful and results/sim_scale)
python sim/case_study.py --root results/sim_faithful --scenario highd_medium --vehicle flow_fast.37  --out figures/case_highd_medium.png   # Fig. 6
python sim/case_study.py --root results/sim_faithful --scenario i80_dense    --vehicle flow_fast.424 --out figures/case_i80_dense.png     # Fig. 7
```

Table 12 (sensitivity) and Table 11 (learned parameters) are read from `metrics.json` and `offline_tables_learned_params.csv` of the `sens_*`, `sgtdm_deltas_state` and `sgtdm` runs; the Markdown versions are in `tables/sensitivity.md` and `tables/learned_params.md`. Table 13 (car-following calibration) is `tables/cf_calibration_*.csv`. Table 18 (transfer) is `tables/transfer.md`, computed by `eval_transfer.py`, which needs the decision windows (level 3).

### Level 2. Re-run the closed-loop evaluation from the shipped models (hours, needs SUMO)

```
python sim/make_scenarios.py --out sim/scenarios --only highd --regimes medium dense --tau 1.0 --action_step 1.0 --min_gap 2.5
python sim/make_scenarios.py --out sim/scenarios --only us101 i80 --regimes medium dense --tau 1.0 --action_step 1.0 --min_gap 1.5
python sim/run_batch.py --scenario highd --regime medium --policy sgtdm --seeds 0,1,2 \
       --models_root results/offline_natural --out_root results/sim_rerun               # one cell of the grid
python sim/summarize_sim.py --root results/sim_rerun --out tables/sim_rerun.md
```

`slurm/sim.sh` runs the full grid (3 scenarios × 2 regimes × 8 policies × 3 seeds) and `slurm/sim_scale.sh` the hazard-multiplier sweep. The scenario files shipped in `sim/scenarios/` are the ones used in the paper. SUMO is deterministic for a given seed and version, so `metrics.json` should be reproduced exactly with SUMO 1.25.0.

### Level 3. Retrain from the raw data (days, needs the datasets and a GPU)

1. Obtain highD (https://www.highd-dataset.com, research licence) and NGSIM (US-101 and I-80 trajectory files, https://data.transportation.gov) and place them under `data/` (highD, 60 recordings) and `dataN/us-101/`, `dataN/i-80/` (NGSIM CSV files).
2. Preprocess and extract the decision windows:
   ```
   python prep_highd_10hz.py --root data --recs 1-60 --workers 8
   python prep_ngsim_10hz.py --files dataN/us-101/*.csv dataN/i-80/*.csv --workers 6
   python build_episodes.py --files "data/*_tracks_10hz.csv"  --out_dir episodes/highd --stride_s 6 --maintain_rule safe
   python build_episodes.py --files "dataN/*/*_10hz.csv"     --out_dir episodes/ngsim --stride_s 2 --maintain_rule safe
   python human_lc_rate.py
   ```
3. Train. One model is
   ```
   python sgtdm_train.py --episodes "episodes/highd/episodes_full_*.csv" --dataset highd --run_name sgtdm \
          --variant sgtdm --gate_form exp --gate_scale 2.5 --seed 0 --epochs 20 --out_root results/offline_natural
   ```
   and `slurm/train_natural.sh`, `slurm/train_balanced.sh`, `slurm/sensitivity.sh` and `slurm/deltas.sh` contain the exact arguments of every variant in the paper. Then `python calibrate_models.py --roots results/offline_natural` fits the Platt scaling, and `eval_transfer.py`, `analysis_behaviour.py`, `analysis_gates.py` and `analysis_regimes.py` produce `tables/transfer.*`, `behaviour_*.csv`, `gates.csv` and `regimes_*.csv`.

Training uses three seeds and GPU kernels, so retrained models reproduce the reported means within the reported standard deviations rather than bit for bit. The selected checkpoint is the epoch with the lowest validation ego negative log-likelihood.

## Where each number in the manuscript comes from

| Manuscript item | File |
|---|---|
| Tables 8–10 | `tables/offline_tables.md`, `.csv` |
| Table 11 | `tables/learned_params.md` (from `tables/offline_tables_learned_params.csv`) |
| Table 12 | `tables/sensitivity.md` |
| Table 13 | `tables/cf_calibration_highd.csv`, `cf_calibration_i80.csv` |
| Tables 15 and 17 | `tables/sim_faithful.md` |
| Table 16 | `tables/offline_tables_balanced.md` |
| Table 18 | `tables/transfer.md`, `.csv` |
| Tables 19 and 20 | `tables/confusion_rate_matched.csv`, `tables/gap_acceptance.csv` |
| Human LC frequency (Table 15) | `tables/human_lc_rate.md` |
| Fig. 3 | `tables/regimes_highd.csv` |
| Fig. 4 | `tables/behaviour_highd.csv`, `behaviour_ngsim.csv` |
| Fig. 5 | `tables/transfer.csv`, `results/sim_faithful`, `results/sim_scale` |
| Figs. 6 and 7 | `results/sim_faithful/highd_medium`, `results/sim_faithful/i80_dense` |

## Licence

The code is released under the MIT licence (see `LICENSE`). The highD and NGSIM datasets are subject to their own licences and are not part of this repository; the trained models and result files in `results/` are derived from them and are provided for research use only.

## Contact

Xinyue Liu, University of Manchester. Corresponding author of the manuscript: Fanlin Meng.
