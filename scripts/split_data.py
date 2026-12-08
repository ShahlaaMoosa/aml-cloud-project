"""Create the leakage-aware stratified split ONCE and commit data/splits.json.   OWNER: P1
Usage: python scripts/split_data.py --data_dir data/images --out data/splits.json
Expects data_dir/<class_name>/*.jpg
Exact duplicate files (same MD5) are grouped and kept in the SAME partition.
TODO (P1): also detect NEAR-duplicates (e.g. perceptual hash with the `imagehash` package) and group them too.
"""
import argparse, hashlib, json
from collections import defaultdict
from pathlib import Path
from sklearn.model_selection import train_test_split

ap = argparse.ArgumentParser()
ap.add_argument("--data_dir", default="data/images")
ap.add_argument("--out", default="data/splits.json")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--val", type=float, default=0.15)
ap.add_argument("--test", type=float, default=0.15)
a = ap.parse_args()

root = Path(a.data_dir)
classes = sorted(d.name for d in root.iterdir() if d.is_dir())
groups = defaultdict(list)  # md5 -> [(relpath, label)]
for ci, c in enumerate(classes):
    for f in sorted((root / c).glob("*")):
        if f.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            groups[hashlib.md5(f.read_bytes()).hexdigest()].append((str(f.relative_to(root)), ci))

keys = list(groups)
labels = [groups[k][0][1] for k in keys]
dup_groups = sum(len(v) > 1 for v in groups.values())
print(f"{sum(len(v) for v in groups.values())} images, {len(keys)} unique groups, {dup_groups} duplicate groups")

k_train, k_tmp, _, y_tmp = train_test_split(keys, labels, test_size=a.val + a.test, stratify=labels, random_state=a.seed)
k_val, k_test = train_test_split(k_tmp, test_size=a.test / (a.val + a.test), stratify=y_tmp, random_state=a.seed)
flat = lambda ks: [list(x) for k in ks for x in groups[k]]
out = {"classes": classes, "seed": a.seed, "train": flat(k_train), "val": flat(k_val), "test": flat(k_test)}
Path(a.out).write_text(json.dumps(out))
for s in ("train", "val", "test"):
    cnt = defaultdict(int)
    for _, l in out[s]: cnt[classes[l]] += 1
    print(s, len(out[s]), dict(cnt))
