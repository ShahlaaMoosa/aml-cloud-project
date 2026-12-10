# Cloud-Type Classification: ResNet-18 + Genetic Algorithm (AML WS 2026)

Classify ground-based sky images (CCSN dataset, 11 cloud types) with a pretrained ResNet-18 **baseline** and a
**hybrid** where a Genetic Algorithm searches the training configuration. Compared against random search
with the same evaluation budget, 3 seeds, identical splits.

**Status: starter skeleton.** `src/train.py` has NOT been run end to end yet (needs torch + data): P2 must test it first.

## Dataset

- Dataset: CCSN (11 cloud classes).
- Source: https://www.kaggle.com/datasets/mmichelli/cirrus-cumulus-stratus-nimbus-ccsn-database
- Original dataset: https://doi.org/10.7910/DVN/CADDPD
- Download date: 2026-12-10
- Source folder: CCSN_v2 inside archive.zip.
- Original images: 2543.
- Image sizes: 2332 at 400x400 and 211 at 256x256.
- All images were readable.
- Store images in data/images/<class_name>/.
- Never commit raw dataset images or image-based review sheets until redistribution terms are verified.

### Data cleaning and leakage control

- 279 images excluded with documented reasons.
- 14 redundant exact copies.
- 6 identical images with conflicting labels.
- 259 images associated with 146 conflicting near-duplicate pairs.
- Exact hashing and perceptual hashing were used.
- Mirrored images were also considered.
- pHash threshold: 8 out of 64 bits.
- Initial duplicate review: distances up to 10 (review grouping threshold 6); final automatic grouping threshold 8.
- Extended review: 596 candidate pairs at distances 12-14; 578 retained after AI-assisted thumbnail screening, 18 flagged for priority review.
- Four of the 18 priority pairs grouped as a precaution; 14 retained without additional grouping. The final decisions and partition assignments are recorded in the extended review CSV. These are AI-assisted visual judgments, not verified capture-event identities.
- Four images moved without additional exclusions.
- Visual screening and code development were AI-assisted.

### Final dataset split

| Partition | Images |
|---|---:|
| Training | 1585 |
| Validation | 338 |
| Testing | 341 |
| Total | 2264 |

- Target ratio: 70/15/15.
- Random seed: 42.
- Maximum class-share deviation: 0.89 percentage points.
- All split validation checks passed in Colab. Hash-based screening cannot guarantee detection of every related image (e.g. crops, rotations, or site-level correlations).
- Fresh-clone reproduction of the final split is to be verified before integration.
- All methods must use the same committed split.
- Do not regenerate the committed split.

### Reproducibility

To reproduce the split in a clean workspace without an existing splits.json:

    python scripts/split_data.py --phash_dist 8 --seed 42 --related data/related_pairs.csv

Dataset SHA-256 fingerprint:

eb59d63375786db01805aec3143024ccc634c582be90db76cf5f120253e21812

Environment:
- Python: 3.13.18
- NumPy: 2.4.6
- Pillow: 13.0.0
- scikit-learn: 1.6.1

Evidence:
- data/excluded_images.csv
- data/related_pairs.csv
- data/splits.json
- results/split_report.json
- results/data_inspection/
- results/duplicates/

## Setup
```
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run order
```
python tests/test_ga_fake.py                      # GA sanity check, no data needed
python tests/test_metrics.py                      # metrics sanity check, no data needed
# P1 has committed data/splits.json. Skip split generation for all experiments.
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
