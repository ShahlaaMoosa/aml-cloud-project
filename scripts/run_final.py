"""Final training + TEST evaluation (the only place the test set is used).   OWNER: P2 / P5
Usage:
  python scripts/run_final.py --name baseline            (uses configs/default_config.json)
  python scripts/run_final.py --name ga --config results/ga_main.json
  python scripts/run_final.py --name random --config results/random_main.json
Runs every seed in experiment_settings.json and saves results/final_<name>.json
"""
import argparse, json
import numpy as np
from _common import SETTINGS, save, RESULTS
from src.train import train_and_eval

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True); ap.add_argument("--config")
ap.add_argument("--fake", action="store_true"); ap.add_argument("--epochs", type=int)
a = ap.parse_args()
cfg = (json.load(open(a.config))["best_config"] if a.config else
       json.load(open(RESULTS.parent / "configs" / "default_config.json")))
epochs = a.epochs or SETTINGS["epochs_final_training"]
runs = [train_and_eval(cfg, seed=s, epochs=epochs, eval_split="test", use_fake=a.fake) for s in SETTINGS["seeds"]]
agg = {m: {"mean": float(np.mean([r[m] for r in runs])), "std": float(np.std([r[m] for r in runs]))}
       for m in ("accuracy", "macro_f1", "train_time", "inference_ms_per_image")}
save(f"final_{a.name}.json", {"config": cfg, "seeds": SETTINGS["seeds"], "aggregate": agg,
                              "params": runs[0]["params"], "runs": runs})
print(json.dumps(agg, indent=2))
