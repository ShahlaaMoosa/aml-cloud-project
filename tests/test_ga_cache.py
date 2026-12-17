"""Test for the crash-safe saving in the GA (CachedFitness).

by using Colab it can disconnect in the middle of a long GA run, and I didn't want to lose an hour of training.
So every finished training is saved to a file, and this test makes sure that really works:
  1. run the GA normally and remember its result,
  2. run it again but "crash" after 10 trainings,
  3. start it a third time with the same cache file: it should only train what is missing
     and end with exactly the same result as the normal run,
  4. try to reuse the cache file with different settings: it should refuse.

It uses a fake fitness function, so it needs no images and no PyTorch and runs in a second.
Run from the project folder:  python3 tests/test_ga_cache.py   (prints "cache test passed")
"""
import math, os, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.ga import run_ga, CachedFitness

def fitness(c):   # deterministic fake fitness
    return 1 - abs(math.log10(c["lr"]) + 3) * 0.15 - abs(c["dropout"] - 0.3)

kw = dict(pop_size=6, generations=5, seed=1, verbose=False)
ref_best, ref_fit, _, ref_log = run_ga(fitness, **kw)            # normal run, no cache

path = os.path.join(tempfile.mkdtemp(), "cache.json")
class Crash(Exception): pass
calls = {"n": 0}
def crashing(c):
    calls["n"] += 1
    if calls["n"] > 10: raise Crash()
    return fitness(c)
try:
    run_ga(CachedFitness(crashing, path, {"epochs": 1}), **kw)
except Crash:
    print("simulated crash after 10 evaluations")

calls["n"] = 0
def counting(c):
    calls["n"] += 1
    return fitness(c)
cf = CachedFitness(counting, path, {"epochs": 1})
best, fit, _, log = run_ga(cf, **kw)
assert fit == ref_fit and best == ref_best, "resumed run must end exactly like the uninterrupted run"
assert len(cf.results) == len(ref_log) and calls["n"] == len(ref_log) - 10
print(f"resumed: {cf.hits} answered from cache, {calls['n']} newly trained, same result as a normal run")
try:
    CachedFitness(counting, path, {"epochs": 99}); raise SystemExit("should refuse other settings")
except ValueError:
    print("other settings refused (good)")
print("cache test passed")
