"""Genetic Algorithm over training configurations.   OWNER: P3
The GA only needs a fitness function: fitness_fn(config: dict) -> float (higher is better).
Develop with a fake fitness; for real runs pass a function that calls train_and_eval.
"""
import random
import time
from .search_space import SEARCH_SPACE, sample_config, sample_gene


def _key(config):
    return tuple(sorted((k, round(v, 8) if isinstance(v, float) else v) for k, v in config.items()))


def _tournament(pop, fits, k, rng):
    idx = rng.sample(range(len(pop)), min(k, len(pop)))
    return pop[max(idx, key=lambda i: fits[i])]


def _crossover(a, b, rate, rng):
    """Uniform crossover: each gene comes from parent a or b."""
    if rng.random() > rate:
        return dict(a)
    return {g: (a[g] if rng.random() < 0.5 else b[g]) for g in SEARCH_SPACE}


def _mutate(c, rate, rng):
    """Each gene is resampled with probability `rate`."""
    return {g: (sample_gene(SEARCH_SPACE[g], rng) if rng.random() < rate else v) for g, v in c.items()}


def run_ga(fitness_fn, pop_size=10, generations=8, tournament_k=3, crossover_rate=0.8,
           mutation_rate=0.2, elitism=1, seed=0, verbose=True):
    """Returns (best_config, best_fitness, history, eval_log).
    history: per generation {gen, best, mean, evals_so_far, elapsed}
    eval_log: every fitness evaluation {gen, config, fitness, seconds}
    Unchanged elites are not re-evaluated (cache), so n_evals counts real evaluations.
    """
    rng = random.Random(seed)
    cache, eval_log, history = {}, [], []
    t0 = time.time()

    def evaluate(cfg, gen):
        k = _key(cfg)
        if k not in cache:
            s = time.time()
            cache[k] = float(fitness_fn(cfg))
            eval_log.append({"gen": gen, "config": cfg, "fitness": cache[k], "seconds": time.time() - s})
        return cache[k]

    pop = [sample_config(rng) for _ in range(pop_size)]
    for gen in range(generations):
        fits = [evaluate(c, gen) for c in pop]
        history.append({"gen": gen, "best": max(fits), "mean": sum(fits) / len(fits),
                        "evals_so_far": len(eval_log), "elapsed": time.time() - t0})
        if verbose:
            print(f"gen {gen}: best={max(fits):.4f} mean={sum(fits)/len(fits):.4f} evals={len(eval_log)}")
        if gen == generations - 1:
            break
        order = sorted(range(len(pop)), key=lambda i: fits[i], reverse=True)
        nxt = [dict(pop[i]) for i in order[:elitism]]
        while len(nxt) < pop_size:
            p1, p2 = _tournament(pop, fits, tournament_k, rng), _tournament(pop, fits, tournament_k, rng)
            nxt.append(_mutate(_crossover(p1, p2, crossover_rate, rng), mutation_rate, rng))
        pop = nxt

    best = max(eval_log, key=lambda e: e["fitness"])
    return best["config"], best["fitness"], history, eval_log
