"""Run random search with the same budget as the GA.   OWNER: P4
Quick test: python scripts/run_random.py --fake --evals 3 --epochs 1 --tag smoke
Real run:   python scripts/run_random.py --evals 66
The real run is long and Colab can disconnect, so every finished training is saved to the
cache file straight away. If the session dies, run the SAME command again to continue.
"""
import argparse
from _common import SETTINGS, save
from src.ga import CachedFitness
from src.random_search import run_random_search
from src.train import train_and_eval

ap = argparse.ArgumentParser()
ap.add_argument("--fake", action="store_true"); ap.add_argument("--evals", type=int)
ap.add_argument("--epochs", type=int); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--tag", default="main")
ap.add_argument("--cache", default=None, help="JSON file that stores every finished evaluation (resume after a crash)")
a = ap.parse_args()
epochs = a.epochs or SETTINGS["epochs_per_ga_evaluation"]
n_evals = a.evals or SETTINGS["random_search_evals"]

raw = lambda cfg: train_and_eval(cfg, seed=0, epochs=epochs, eval_split="val", use_fake=a.fake)["val_macro_f1"]
fitness = CachedFitness(raw, a.cache or f"results/random_cache_{a.tag}.json",
                        context={"epochs": epochs, "train_seed": 0, "fake": a.fake})
if fitness.results:
    print(f"resuming: {len(fitness.results)} evaluations already saved in the cache file")

best, fit, curve, log, wall = run_random_search(fitness, n_evals, a.seed)
save(f"random_{a.tag}.json", {
    "best_config": best, "best_fitness": fit, "best_so_far": curve, "eval_log": log,
    "n_evals": len(log),                                   # trainings in this search
    "total_seconds": fitness.compute_seconds,              # real training time, also across restarts
    "wall_seconds": wall,                                  # clock time of this session only
    "settings": {"budget": n_evals, "search_seed": a.seed, "epochs_per_evaluation": epochs,
                 "train_seed": 0, "fake": a.fake}})
print(f"best validation macro-F1 {fit:.4f} after {len(log)} evaluations, "
      f"{fitness.compute_seconds/60:.1f} min of training")
