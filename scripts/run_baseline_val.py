"""Baseline on TRAIN + VALIDATION only (never the test set).   OWNER: P2
Usage (from the repository root):
  python scripts/run_baseline_val.py --epochs 6 --seeds 0     # same budget as one GA evaluation
  python scripts/run_baseline_val.py --epochs 20              # final epochs, seeds 0 1 2
  python scripts/run_baseline_val.py --fake --epochs 1 --seeds 0   # quick test, no images needed
"""
import argparse, json
import numpy as np
from _common import SETTINGS, save, RESULTS
from src.train import train_and_eval

# 1. Options we can choose when running the script.
ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=int, default=SETTINGS["epochs_final_training"])
ap.add_argument("--seeds", type=int, nargs="+", default=SETTINGS["seeds"])
# nargs="+" lets me give several seeds.


ap.add_argument("--fake", action="store_true")
a = ap.parse_args()

# 2. baseline= default settings, that is used to compare with GA and the random search.
cfg = json.load(open(RESULTS.parent/ "configs" / "default_config.json"))


# 3. We repeat the training here with different seeds to see how stable the results are.
runs = []
for s in a.seeds:
    r = train_and_eval(cfg, seed=s, epochs=a.epochs, eval_split="val", use_fake=a.fake)

    print(f"seed {s}: val acc {r['accuracy']:.4f} | val macro-F1 {r['macro_f1']:.4f} | {r['train_time']:.0f}s")

    runs.append(r)

# 4. mean is the typical results and std is how much it changes over all seeds.
agg = {}
for k in ("accuracy", "macro_f1", "train_time"):
    values = [r[k] for r in runs]
    agg[k] = {"mean": float(np.mean(values)), "std": float(np.std(values))}
    # float() so JSON can save the numbers, the std will be 0 when only one seed is used.

# 5. Saving all results as JSON in results, so the report numbers can be checked. 
name = f"baseline_val_{'fake_' if a.fake else ''}{a.epochs}ep.json"
save(name, {"config": cfg, "eval_split": "val", "epochs": a.epochs, "seeds": a.seeds,
            "aggregate": agg, "params": runs[0]["params"],
            "trainable_params": runs[0]["trainable_params"], "runs": runs})
print(json.dumps(agg, indent=2))
