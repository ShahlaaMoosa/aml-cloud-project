"""Run with: python tests/test_metrics.py  (made-up labels, no dataset needed)"""
import random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.metrics import compute_metrics
random.seed(0)
names = [f"c{i}" for i in range(11)]
y = [random.randrange(11) for _ in range(500)]
m = compute_metrics(y, y, names); assert m["accuracy"] == 1.0 and m["macro_f1"] == 1.0
p = [random.randrange(11) for _ in range(500)]
m = compute_metrics(y, p, names); assert len(m["confusion_matrix"]) == 11
print("metrics test passed", round(m["accuracy"], 3))
