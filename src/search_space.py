"""Search space shared by the GA and random search (so the comparison is fair).
OWNER: P3 (GA). Any change here must be announced to the group (P2 and P4 depend on it).

Gene types: ("log", lo, hi) | ("float", lo, hi) | ("int", lo, hi) | ("choice", [values])
"""
import math
import random

SEARCH_SPACE = {
    "lr":               ("log", 1e-4, 1e-2),
    "weight_decay":     ("log", 1e-6, 1e-2),
    "dropout":          ("float", 0.0, 0.5),
    "optimizer":        ("choice", ["adam", "sgd"]),
    "trainable_blocks": ("int", 1, 4),        # 1 = only layer4 + fc ... 4 = layer1..4 + fc
    "aug_strength":     ("float", 0.0, 1.0),
    "batch_size":       ("choice", [16, 32, 64]),
}

# Baseline = fixed, reasonable default settings (no optimizer).
DEFAULT_CONFIG = {
    "lr": 1e-3, "weight_decay": 1e-4, "dropout": 0.3, "optimizer": "adam",
    "trainable_blocks": 2, "aug_strength": 0.5, "batch_size": 32,
}


def sample_gene(spec, rng: random.Random):
    kind = spec[0]
    if kind == "log":
        return math.exp(rng.uniform(math.log(spec[1]), math.log(spec[2])))
    if kind == "float":
        return rng.uniform(spec[1], spec[2])
    if kind == "int":
        return rng.randint(spec[1], spec[2])
    if kind == "choice":
        return rng.choice(spec[1])
    raise ValueError(f"unknown gene type {kind}")


def sample_config(rng: random.Random) -> dict:
    return {name: sample_gene(spec, rng) for name, spec in SEARCH_SPACE.items()}
