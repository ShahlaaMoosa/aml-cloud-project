# Cloud-Type Classification: ResNet-18 + Genetic Algorithm (AML WS 2026)

Classify ground-based sky images (CCSN dataset, 11 cloud types) with a pretrained ResNet-18 **baseline** and a
**hybrid** where a Genetic Algorithm searches the training configuration. Compared against random search
with the same evaluation budget, 3 seeds, identical splits.

**Status: starter skeleton.** `src/train.py` has NOT been run end to end yet (needs torch + data): P2 must test it first.

## Dataset
- Kaggle: https://www.kaggle.com/datasets/mmichelli/cirrus-cumulus-stratus-nimbus-ccsn-database
- Original: https://doi.org/10.7910/DVN/CADDPD  (Zhang et al., 2018, CloudNet, GRL 45(16))
- Download it and put the class folders in `data/images/<class_name>/*.jpg`. Do NOT commit images.

## Setup
```
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run order
```
python tests/test_ga_fake.py                      # GA sanity check, no data needed
python tests/test_metrics.py                      # metrics sanity check, no data needed
python scripts/split_data.py                      # ONCE (P1). Commit data/splits.json, never regenerate
python scripts/run_final.py --name baseline --fake --epochs 1     # smoke test on fake images
python scripts/run_ga.py --fake --pop 3 --gens 2 --epochs 1       # tiny GA smoke test
python scripts/run_ga.py                          # real GA run
python scripts/run_random.py                      # random search, same budget
python scripts/run_final.py --name baseline
python scripts/run_final.py --name ga     --config results/ga_main.json
python scripts/run_final.py --name random --config results/random_main.json
```

## Who owns what
| File | Owner |
|---|---|
| scripts/split_data.py, data/splits.json, report 4.1 | P1 |
| src/dataset.py, src/train.py, scripts/run_final.py (baseline), report 4.2/4.3 | P2 |
| src/search_space.py, src/ga.py, scripts/run_ga.py, architecture diagram, Section 3 | P3 |
| src/random_search.py, scripts/run_random.py, sensitivity analysis, cost logging | P4 |
| src/metrics.py, final tables/plots, report 4.4/4.5 | P5 |
| Conclusion, references, AI statement, README/reproducibility | P6 |

## Rules
1. **Test set is used only in `run_final.py`** (eval_split="test"). GA and random search use validation only.
2. **Interface lock:** `train_and_eval(config, seed, epochs, eval_split, use_fake)` and the config keys in
   `src/search_space.py`. Changing them needs a message to P2, P3, P4, P5.
3. One branch per person, merge to `main` by pull request reviewed by someone else.
4. Same `data/splits.json` for every method. Augmentation on the training split only.
5. Results go in `results/` as JSON (commit them). Report numbers are copied from these files.

## Seeds / versions
Seeds: 0, 1, 2 (configs/experiment_settings.json). Pin versions in requirements.txt after the first working run.
