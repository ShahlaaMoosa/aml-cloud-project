"""Random search control with the same evaluation budget as the GA.   OWNER: P4"""
import random
import time
from .search_space import sample_config


def run_random_search(fitness_fn, n_evals=80, seed=0, verbose=True):
    rng = random.Random(seed)
    eval_log, best_so_far, t0 = [], [], time.time()
    for i in range(n_evals):
        cfg = sample_config(rng)
        s = time.time()
        f = float(fitness_fn(cfg))
        eval_log.append({"eval": i, "config": cfg, "fitness": f, "seconds": time.time() - s})
        best_so_far.append(max(e["fitness"] for e in eval_log))
        if verbose:
            print(f"eval {i+1}/{n_evals}: fitness={f:.4f} best={best_so_far[-1]:.4f}")
    best = max(eval_log, key=lambda e: e["fitness"])
    return best["config"], best["fitness"], best_so_far, eval_log, time.time() - t0
