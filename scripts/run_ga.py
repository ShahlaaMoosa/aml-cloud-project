"""Runs the GA for real: every configuration is trained with ResNet-18 and scored by its
validation macro-F1. 

Quick test (fake images, 1 epoch, finishes in a few minutes):
    python scripts/run_ga.py --fake --pop 3 --gens 2 --epochs 1 --tag smoke
Real run (about 1.5 hours on a Colab GPU):
    python scripts/run_ga.py --tag main --cache <path>/ga_cache_main.json

The real run is long and Colab can disconnect, so every finished training is saved to the
cache file straight away. If the session dies, just run the SAME command again: it picks up
where it stopped instead of starting from zero. Use the same settings both times (epochs, seed,
population, generations), otherwise the GA would not follow the same path.
"""
import argparse
from _common import SETTINGS, save
from src.ga import run_ga, CachedFitness
from src.train import train_and_eval

ap = argparse.ArgumentParser()
ap.add_argument("--fake", action="store_true"); ap.add_argument("--pop", type=int)
ap.add_argument("--gens", type=int); ap.add_argument("--epochs", type=int)
ap.add_argument("--seed", type=int); ap.add_argument("--tag", default="main")
ap.add_argument("--cache", default=None, help="JSON file that stores every finished evaluation (resume after a crash)")
a = ap.parse_args()
g = SETTINGS["ga"]
epochs = a.epochs or SETTINGS["epochs_per_ga_evaluation"]
pop, gens = a.pop or g["pop_size"], a.gens or g["generations"]
seed = g["seed"] if a.seed is None else a.seed

raw = lambda cfg: train_and_eval(cfg, seed=0, epochs=epochs, eval_split="val", use_fake=a.fake)["val_macro_f1"]
fitness = CachedFitness(raw, a.cache or f"results/ga_cache_{a.tag}.json",
                        context={"epochs": epochs, "train_seed": 0, "fake": a.fake})
if fitness.results:
    print(f"resuming: {len(fitness.results)} evaluations already saved in the cache file")

best, fit, hist, log = run_ga(fitness, pop_size=pop, generations=gens, tournament_k=g["tournament_k"],
                              crossover_rate=g["crossover_rate"], mutation_rate=g["mutation_rate"],
                              elitism=g["elitism"], seed=seed)
save(f"ga_{a.tag}.json", {
    "best_config": best, "best_fitness": fit, "history": hist, "eval_log": log,
    "n_evals": len(fitness.results),                       # real trainings (cache hits are not counted)
    "total_seconds": fitness.compute_seconds,              # real training time, also across restarts
    "settings": {"pop_size": pop, "generations": gens, "epochs_per_evaluation": epochs, "ga_seed": seed,
                 "train_seed": 0, "tournament_k": g["tournament_k"], "crossover_rate": g["crossover_rate"],
                 "mutation_rate": g["mutation_rate"], "elitism": g["elitism"], "fake": a.fake}})
print(f"best validation macro-F1 {fit:.4f} after {len(fitness.results)} trainings, "
      f"{fitness.compute_seconds/60:.1f} min of training")
