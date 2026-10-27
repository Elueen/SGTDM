"""
Run several closed-loop configurations in one process (imports are paid once).

  python sim/run_batch.py --scenario highd --regime medium --policy sgtdm --seeds 0,1,2 \
         --models_root results/offline_natural --out_root results/sim_faithful

The learned policies are taken from <models_root>/<dataset>/<variant>/seed<k>/ where
dataset = highd for the highD-like scenario and ngsim for the US-101 / I-80 scenarios, and the
model seed k follows the simulation seed (k = seed mod 3) so that model-training variance is
part of the reported spread.
Policy names: lc2013, mobil, or a run-directory name under <models_root>/<dataset>/
(sgtdm, mlp, nash, static_qre, sgtdm_nogate, ...).
"""
import os
import sys
import json
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from closed_loop import run, get_parser

DATASET_OF = {"highd": "highd", "us101": "ngsim", "i80": "ngsim"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", required=True, choices=list(DATASET_OF))
    ap.add_argument("--regime", required=True, choices=["medium", "dense"])
    ap.add_argument("--policy", required=True)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--models_root", default="results/offline_natural")
    ap.add_argument("--model_seed", type=int, default=None, help="fixed model seed (default: sim seed mod 3)")
    ap.add_argument("--scenarios_dir", default="sim/scenarios")
    ap.add_argument("--out_root", default="results/sim_faithful")
    ap.add_argument("--max_steps", type=int, default=8000)
    ap.add_argument("--hazard_scale", type=float, default=1.0)
    ap.add_argument("--tag", default="", help="suffix for the output directory (e.g. k2 for a hazard multiplier of 2)")
    ap.add_argument("--overwrite", action="store_true")
    a, extra = ap.parse_known_args()

    sumocfg = os.path.join(a.scenarios_dir, f"{a.scenario}_{a.regime}.sumocfg")
    dataset = DATASET_OF[a.scenario]
    for seed in [int(s) for s in a.seeds.split(",") if s.strip()]:
        name = a.policy + (f"_{a.tag}" if a.tag else "")
        out_dir = os.path.join(a.out_root, f"{a.scenario}_{a.regime}", name, f"seed{seed}")
        if os.path.exists(os.path.join(out_dir, "metrics.json")) and not a.overwrite:
            print("skip", out_dir, flush=True)
            continue
        argv = ["--policy", a.policy, "--sumocfg", sumocfg, "--seed", str(seed), "--out_dir", out_dir,
                "--max_steps", str(a.max_steps), "--hazard_scale", str(a.hazard_scale)] + extra
        if a.policy not in ("lc2013", "mobil"):
            k = a.model_seed if a.model_seed is not None else seed % 3
            model_dir = os.path.join(a.models_root, dataset, a.policy, f"seed{k}")
            if not os.path.exists(os.path.join(model_dir, "model.pt")):
                print("missing model", model_dir, flush=True)
                continue
            argv += ["--model_dir", model_dir]
        args = get_parser().parse_args(argv)
        print(f"=== {a.scenario}_{a.regime} {name} seed{seed}", flush=True)
        run(args)


if __name__ == "__main__":
    main()
