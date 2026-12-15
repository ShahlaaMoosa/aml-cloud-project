
"""Final training + TEST evaluation (the only place the test set is used).
OWNER: P2 / P5
"""

import argparse
import json
import multiprocessing

import numpy as np

from _common import SETTINGS, save, RESULTS
from src.train import train_and_eval


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--config")
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--epochs", type=int)
    a = ap.parse_args()

    if a.config:
        with open(a.config, encoding="utf-8") as f:
            cfg = json.load(f)["best_config"]
    else:
        with open(RESULTS.parent / "configs" / "default_config.json",
                  encoding="utf-8") as f:
            cfg = json.load(f)

    epochs = a.epochs or SETTINGS["epochs_final_training"]

    runs = [
        train_and_eval(
            cfg,
            seed=s,
            epochs=epochs,
            eval_split="test",
            use_fake=a.fake
        )
        for s in SETTINGS["seeds"]
    ]

    
    agg = {
        m: {
            "mean": float(np.mean([
                r[m] if m in r else r["metrics"][m]
                for r in runs
            ])),
            "std": float(np.std([
                r[m] if m in r else r["metrics"][m]
                for r in runs
            ]))
        }
        for m in (
            "accuracy",
            "macro_f1",
            "macro_precision",
            "macro_recall",
            "train_time",
            "inference_ms_per_image"
        )
    }


    save(
        f"final_{a.name}.json",
        {
            "config": cfg,
            "seeds": SETTINGS["seeds"],
            "aggregate": agg,
            "params": runs[0]["params"],
            "runs": runs
        }
    )

    print(json.dumps(agg, indent=2))


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()