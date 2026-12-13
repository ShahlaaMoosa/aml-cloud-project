"""Genetic Algorithm that searches for good ways to train our cloud classifier.

A "configuration" is one full set of training settings, which are: learning rate, weight decay, dropout,
optimizer, how many ResNet-18 blocks we fine-tune, augmentation strength and batch size.
The network itself never changes. The GA only looks for the best way to train it.

Each configuration gets a score, called its fitness: we train ResNet-18 with it for a few epochs
and measure the macro-F1 on the validation images (higher is better). The GA starts with random
configurations, keeps the better ones, mixes them and changes them a little, and repeats this for
several generations.

The GA never sees an image. It only passes settings to a fitness function and gets one number back,
fitness_fn(config) -> float. That is why we could test it first with a fake fitness function
and only later plug in the real training (train_and_eval).
"""
import json
import os
import random
import time
from .search_space import SEARCH_SPACE, sample_config, sample_gene


def _key(config):
    return tuple(sorted((k, round(v, 8) if isinstance(v, float) else v) for k, v in config.items()))


def _tournament(pop, fits, k, rng):
    idx = rng.sample(range(len(pop)), min(k, len(pop)))
    return pop[max(idx, key=lambda i: fits[i])]


def _crossover(a, b, rate, rng):
    """Uniform crossover: with probability `rate` (0.8 in our run), each child gene comes from parent a or b
    (a coin flip per gene); otherwise the child is just a copy of parent a."""
    if rng.random() > rate:
        return dict(a)
    return {g: (a[g] if rng.random() < 0.5 else b[g]) for g in SEARCH_SPACE}


def _mutate(c, rate, rng):
    """Each gene is resampled with probability `rate`."""
    return {g: (sample_gene(SEARCH_SPACE[g], rng) if rng.random() < rate else v) for g, v in c.items()}


def run_ga(fitness_fn, pop_size=10, generations=8, tournament_k=3, crossover_rate=0.8,
           mutation_rate=0.2, elitism=1, seed=0, verbose=True):
    """Runs the whole GA and hands back what we need for our report.

    Returns four things: (best_config, best_fitness, history, eval_log)
      - best_config / best_fitness: the best configuration found anywhere in the run and its score.
      - history: one summary per generation (best score, average score, how many trainings
        we had done so far, and the clock time). We use it to draw the convergence curve.
      - eval_log: a record of every single training (generation, settings, score, seconds),
        so we can look back at exactly what was tried.

    A configuration that was already scored is never trained a second time. This is why the best
    configuration of a generation, which is copied unchanged into the next one, costs nothing again.
    So the number of real trainings can be lower than population x generations.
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


class CachedFitness:
    """Wraps a slow fitness function and saves EVERY result to a JSON file right away.
    Why: since we used Colab, a session can disconnect in the middle of a 1-2 hour GA run. With this wrapper nothing is lost:
    run the same command again and every configuration that was already trained is answered from the file
    instantly, so the GA continues where it stopped. The GA is seeded, so it follows exactly the same path.
    `context` (epochs, seed, ...) is stored in the file; a cache made with other settings is refused.
    """

    def __init__(self, fn, path=None, context=None):
        self.fn, self.path, self.context = fn, path, context or {}
        self.results = {}          # key -> {"fitness": float, "seconds": float}
        self.hits = 0
        if path and os.path.exists(path):
            saved = json.load(open(path))
            if saved.get("context") != self.context:
                raise ValueError(f"{path} was made with other settings {saved.get('context')} "
                                 f"(now {self.context}). Use another --cache file or delete it.")
            self.results = saved["results"]

    def _save(self):
        if not self.path:
            return
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"context": self.context, "results": self.results}, f)
        os.replace(tmp, self.path)          # atomic: a crash can never leave a half-written file

    def __call__(self, config):
        k = json.dumps(_key(config))
        if k in self.results:
            self.hits += 1
            return self.results[k]["fitness"]
        s = time.time()
        fit = float(self.fn(config))
        self.results[k] = {"fitness": fit, "seconds": time.time() - s}
        self._save()
        return fit

    @property
    def compute_seconds(self):
        """Real training time of all evaluations (also the ones done before a restart)."""
        return sum(v["seconds"] for v in self.results.values())
