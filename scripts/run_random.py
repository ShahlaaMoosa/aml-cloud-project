"""Run random search with the same budget as the GA.   OWNER: P4
Quick test: python scripts/run_random.py --fake --evals 3 --epochs 1
"""
import argparse
from _common import SETTINGS, save
from src.random_search import run_random_search
from src.train import train_and_eval

ap = argparse.ArgumentParser()
ap.add_argument("--fake", action="store_true"); ap.add_argument("--evals", type=int)
ap.add_argument("--epochs", type=int); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--tag", default="main")
a = ap.parse_args()
epochs = a.epochs or SETTINGS["epochs_per_ga_evaluation"]
fitness = lambda cfg: train_and_eval(cfg, seed=0, epochs=epochs, eval_split="val", use_fake=a.fake)["val_macro_f1"]
best, fit, curve, log, secs = run_random_search(fitness, a.evals or SETTINGS["random_search_evals"], a.seed)
save(f"random_{a.tag}.json", {"best_config": best, "best_fitness": fit, "best_so_far": curve,
                              "eval_log": log, "n_evals": len(log), "total_seconds": secs})
