# Cloud-Type Classification: ResNet-18 + Genetic Algorithm (AML WS 2026)

Classify ground-based sky images (CCSN dataset, 11 cloud types) with a pretrained ResNet-18 **baseline** and a
**hybrid** where a Genetic Algorithm searches the training configuration. Compared against random search
with the same evaluation budget, 3 seeds, identical splits.

**Status: Completed.** The baseline ResNet-18 model, Genetic Algorithm (GA) optimization, and Random Search experiments have been completed. All experiments used the same dataset splits and were evaluated using the planned experimental settings. The results and analysis are available in the results/ directory.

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
- Access: download the linked Kaggle dataset and follow the provider's sign-in and download terms, if prompted. The exact dataset-specific license and original Dataverse redistribution terms have not yet been verified; this repository provides links and derived inspection metadata, not the original images. Verify the dataset-specific terms before redistribution.
- Extract the `CCSN_v2` class folders directly into `data/images/` (for example, `data/images/Ac/Ac-N001.jpg`); do not nest `CCSN_v2` inside `data/images/`.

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
- Independent reproduction from the downloaded P1 branch ZIP and original image archive passed (see below). A live Git fresh-clone check and independent teammate review remain integration steps.
- All methods must use the same committed split.
- Do not regenerate the committed split.

### Class distribution

Counts below are from `results/data_inspection/summary.json` and `results/split_report.json`.

| Code | Class | Original | Excluded | Train | Val | Test | Retained |
|---|---|---:|---:|---:|---:|---:|---:|
| Ac | Altocumulus | 221 | 20 | 140 | 30 | 31 | 201 |
| As | Altostratus | 188 | 27 | 113 | 24 | 24 | 161 |
| Cb | Cumulonimbus | 242 | 21 | 155 | 33 | 33 | 221 |
| Cc | Cirrocumulus | 268 | 29 | 168 | 35 | 36 | 239 |
| Ci | Cirrus | 139 | 12 | 89 | 19 | 19 | 127 |
| Cs | Cirrostratus | 287 | 35 | 177 | 37 | 38 | 252 |
| Ct | Contrail | 200 | 1 | 138 | 28 | 33 | 199 |
| Cu | Cumulus | 182 | 26 | 109 | 24 | 23 | 156 |
| Ns | Nimbostratus | 274 | 36 | 167 | 36 | 35 | 238 |
| Sc | Stratocumulus | 340 | 29 | 218 | 47 | 46 | 311 |
| St | Stratus | 202 | 43 | 111 | 25 | 23 | 159 |
| **Total** | | **2543** | **279** | **1585** | **338** | **341** | **2264** |

The smallest class (Ci) has 19 validation and 19 test images. Class-level metrics may therefore have substantial uncertainty. Repeated rooftops or other site features may introduce site-level correlations, and exclusions based on visual label conflicts can change the class distribution.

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

Independent reproduction check (downloaded P1 branch ZIP, not a live Git clone):
- Dataset fingerprint matched; all validation checks passed.
- Reproduced `splits.json` was byte-for-byte identical. SHA-256: `738f476878fd489ac1871810880770c386851e94242887eea16c95c2b2fb8ac7`.
- Reproduced split report matched except for the recorded environment versions.
- Verification environment: Python 3.13.5, NumPy 2.3.5, Pillow 12.3.0, scikit-learn 1.8.0, matplotlib 3.10.8.
- Run reproduction only in a separate copy of the repository: `--out` changes the split output path but the script still writes `results/split_report.json`.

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
python scripts/run_random.py --evals 66 --seed 1  # random search, same budget as the GA (66 trainings)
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
Seeds: 0, 1, 2 (configs/experiment_settings.json). Versions are pinned in requirements.txt (tested on Google Colab, Tesla T4, Python 3.13.18).
