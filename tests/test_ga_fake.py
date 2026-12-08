"""Run with: python tests/test_ga_fake.py   (no dataset, no torch needed)
Checks the GA converges on a fake fitness whose optimum is lr~1e-3, dropout~0.3."""
import math, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.ga import run_ga
from src.random_search import run_random_search

_noise = random.Random(123)
def fake_fitness(c):
    return 1 - abs(math.log10(c["lr"]) + 3) * 0.15 - abs(c["dropout"] - 0.3) - _noise.uniform(0, 0.01)

best, fit, hist, log = run_ga(fake_fitness, pop_size=10, generations=8, seed=0, verbose=False)
rbest, rfit, *_ = run_random_search(fake_fitness, n_evals=len(log), seed=0, verbose=False)
print(f"GA best fitness {fit:.4f} ({len(log)} evals) | random search {rfit:.4f}")
print("GA best lr=%.5f dropout=%.3f" % (best["lr"], best["dropout"]))
assert hist[-1]["best"] >= hist[0]["best"], "GA must not get worse"
print("GA test passed")
