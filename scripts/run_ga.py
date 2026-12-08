"""Run the GA with the REAL fitness (validation macro-F1).   OWNER: P3
Quick test: python scripts/run_ga.py --fake --pop 3 --gens 2 --epochs 1
"""
import argparse
from _common import SETTINGS, save
from src.ga import run_ga
from src.train import train_and_eval

ap = argparse.ArgumentParser()
ap.add_argument("--fake", action="store_true"); ap.add_argument("--pop", type=int)
ap.add_argument("--gens", type=int); ap.add_argument("--epochs", type=int)
ap.add_argument("--seed", type=int); ap.add_argument("--tag", default="main")
a = ap.parse_args()
g = SETTINGS["ga"]; epochs = a.epochs or SETTINGS["epochs_per_ga_evaluation"]
fitness = lambda cfg: train_and_eval(cfg, seed=0, epochs=epochs, eval_split="val", use_fake=a.fake)["val_macro_f1"]
best, fit, hist, log = run_ga(fitness, pop_size=a.pop or g["pop_size"], generations=a.gens or g["generations"],
                              tournament_k=g["tournament_k"], crossover_rate=g["crossover_rate"],
                              mutation_rate=g["mutation_rate"], elitism=g["elitism"],
                              seed=g["seed"] if a.seed is None else a.seed)
save(f"ga_{a.tag}.json", {"best_config": best, "best_fitness": fit, "history": hist, "eval_log": log,
                          "n_evals": len(log), "total_seconds": hist[-1]["elapsed"]})
