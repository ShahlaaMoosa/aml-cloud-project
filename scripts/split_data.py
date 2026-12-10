"""Create the leakage-aware, stratified 70/15/15 split ONCE and commit data/splits.json.     OWNER: P1

1) Review duplicates (writes evidence to results/duplicates/, never touches data/splits.json):
       python scripts/split_data.py --review
2) Split, after the review decisions are saved in data/excluded_images.csv (columns: path,reason):
       python scripts/split_data.py --phash_dist 8 --seed 42 [--related data/related_pairs.csv]
   The exact command used for the committed data/splits.json is in the README (Run order).

Duplicate groups - all images of a group go to the SAME partition, so nothing leaks between train/val/test:
  * exact duplicates: same file bytes (MD5) or same decoded pixels (MD5 of the RGB array)
  * near-duplicates : perceptual hash (pHash, same algorithm as the imagehash package) differing in at most
                      --phash_dist of 64 bits, also comparing each image with the MIRROR image of the other
Nothing is deleted. An image is left out only if data/excluded_images.csv lists it with a reason.
Manually confirmed related pairs beyond the pHash threshold (same capture event) can be listed in a CSV
(--related, columns: path_a,path_b,reason). They are applied AFTER the stratified draw: every other image keeps
its partition, and each related set moves to the partition that already holds most of it (fewest moves).
Output format is unchanged for src/dataset.py:
    {"classes": [...], "seed": 42, "train": [[relative_path, label], ...], "val": [...], "test": [...]}
"""
import argparse
import csv
import hashlib
import io
import json
import math
import platform
import sys
import textwrap
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}     # same rule as scripts/inspect_data.py
REVIEW_MAX_DIST = 10                       # near-duplicate candidates shown for review (bits out of 64)
PAIRS_PER_PAGE, MAX_PAGES = 12, 25         # review sheets: at most 300 pairs are drawn (the CSV has all)
DCT = np.cos(np.pi * np.outer(np.arange(32), 2 * np.arange(32) + 1) / 64)   # 32-point DCT-II basis


# ----------------------------------------------------------------------------- scan + hashes
def scan(root):
    """Class folders and image files. Paths use forward slashes and name order on every OS."""
    classes = sorted(d.name for d in root.iterdir() if d.is_dir())
    items = []                                                   # [relative_path, label]
    for label, c in enumerate(classes):
        for f in sorted((root / c).iterdir(), key=lambda p: p.name):
            if f.is_file() and f.suffix.lower() in IMAGE_EXTS:
                items.append([f.relative_to(root).as_posix(), label])
    return classes, items


def phash(img):
    """64-bit perceptual hash (same algorithm as imagehash.phash): 2-D DCT of a 32x32 greyscale
    thumbnail, keep the 8x8 lowest frequencies, bit = (coefficient > median of those 64)."""
    g = np.asarray(img.convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float64)
    low = (DCT @ g @ DCT.T)[:8, :8]
    return (low > np.median(low)).ravel()


def hash_image(path):
    data = path.read_bytes()
    with Image.open(io.BytesIO(data)) as im:
        rgb = im.convert("RGB")                                  # same decode as src/dataset.py
    pixels = np.asarray(rgb)
    return {"md5": hashlib.md5(data).hexdigest(),
            "pixel_md5": hashlib.md5(str(pixels.shape).encode() + pixels.tobytes()).hexdigest(),
            "phash": phash(rgb),
            "phash_mirror": phash(rgb.transpose(Image.Transpose.FLIP_LEFT_RIGHT))}


# ----------------------------------------------------------------------------- pairs + groups
def find_pairs(items, hashes, max_dist):
    """Every pair that is an exact duplicate or within max_dist pHash bits (direct or mirrored)."""
    H = np.array([h["phash"] for h in hashes], dtype=np.float32)
    M = np.array([h["phash_mirror"] for h in hashes], dtype=np.float32)
    direct = H @ (1 - H).T + (1 - H) @ H.T                       # differing bits: image i vs image j
    mirror = H @ (1 - M).T + (1 - H) @ M.T                       # image i vs mirrored image j
    mirror = np.minimum(mirror, mirror.T)
    best = np.minimum(direct, mirror)
    pairs = []
    for i, j in zip(*np.nonzero(np.triu(best <= max_dist, k=1))):
        i, j = int(i), int(j)
        if hashes[i]["md5"] == hashes[j]["md5"]:
            kind = "exact_file"
        elif hashes[i]["pixel_md5"] == hashes[j]["pixel_md5"]:
            kind = "exact_pixels"
        else:
            kind = "near"
        pairs.append({"i": i, "j": j, "kind": kind, "dist": int(best[i, j]),
                      "mirrored": bool(mirror[i, j] < direct[i, j]), "cross_class": items[i][1] != items[j][1]})
    return pairs


def linked(p, max_dist):
    """Does this pair join a group? Exact duplicates always; near-duplicates within max_dist."""
    return p["kind"] != "near" or p["dist"] <= max_dist


def make_groups(n, pairs, max_dist):
    """Union-find over the linked pairs. Returns groups as sorted lists of image indices."""
    parent = list(range(n))

    def root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for p in pairs:
        if linked(p, max_dist):
            parent[root(p["i"])] = root(p["j"])
    groups = defaultdict(list)
    for k in range(n):
        groups[root(k)].append(k)
    return sorted(groups.values())


# ----------------------------------------------------------------------------- review mode
def suggestion(p, phash_dist):
    if p["kind"] != "near":
        return "same image, two labels: exclude all copies" if p["cross_class"] else "exact copy: keep one, exclude the other"
    if p["dist"] > phash_dist:
        return "not grouped at this threshold: same scene or not?"
    return "REVIEW: same scene -> label conflict, exclude both; different scene -> keep" if p["cross_class"] \
        else "grouped in one partition: keep both"


def draw_sheets(pairs, items, classes, root, out_dir):
    for old in out_dir.glob("duplicate_review_*.jpg"):
        old.unlink()
    shown = pairs[:PAIRS_PER_PAGE * MAX_PAGES]
    for page, start in enumerate(range(0, len(shown), PAIRS_PER_PAGE), 1):
        chunk = shown[start:start + PAIRS_PER_PAGE]
        n_rows = math.ceil(len(chunk) / 2)
        fig, axes = plt.subplots(n_rows, 5, squeeze=False, figsize=(10.0, n_rows * 2.6),
                                 gridspec_kw={"width_ratios": [1, 1, 0.25, 1, 1]})   # column 2 = gap between pairs
        for ax in axes.flat:
            ax.axis("off")
        for k, p in enumerate(chunk):                            # two pairs per row: [a b]   [a b]
            for side, idx in enumerate((p["i"], p["j"])):
                ax = axes[k // 2][(k % 2) * 3 + side]
                path, label = items[idx]
                with Image.open(root / path) as im:
                    ax.imshow(im.convert("RGB"))
                if side == 0:
                    head = f"#{p['id']}  {p['kind'].replace('_', ' ')}  d={p['dist']}" + ("  mirror" if p["mirrored"] else "")
                else:
                    head = "LABEL CONFLICT" if p["cross_class"] else "same class"
                name = textwrap.shorten(Path(path).name, 24, placeholder="...")
                ax.set_title(f"{head}\n{classes[label]}: {name}", fontsize=7, color="#191919")
        fig.suptitle(f"Duplicate candidates - page {page} (numbers = pair_id in duplicate_pairs.csv)",
                     x=0.02, ha="left", fontsize=10, color="#191919")
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        fig.savefig(out_dir / f"duplicate_review_{page:02d}.jpg", dpi=100, pil_kwargs={"quality": 88})
        plt.close(fig)
    return len(shown)


def review(items, classes, pairs, root, phash_dist, fingerprint, out_dir):
    """Write the evidence for the manual review. Nothing is excluded here - only suggested."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs = sorted(pairs, key=lambda p: (not p["cross_class"], p["kind"] == "near", p["dist"], p["i"], p["j"]))
    for n, p in enumerate(pairs, 1):
        p["id"] = n
    with open(out_dir / "duplicate_pairs.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["pair_id", "kind", "phash_dist", "mirrored", "cross_class", "grouped", "path_a", "class_a",
                    "path_b", "class_b", "suggestion"])
        for p in pairs:
            (pa, la), (pb, lb) = items[p["i"]], items[p["j"]]
            w.writerow([p["id"], p["kind"], p["dist"], p["mirrored"], p["cross_class"], linked(p, phash_dist),
                        pa, classes[la], pb, classes[lb], suggestion(p, phash_dist)])

    groups = [g for g in make_groups(len(items), pairs, phash_dist) if len(g) > 1]
    with open(out_dir / "duplicate_groups.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["group_id", "size", "classes", "cross_class", "members"])
        for n, g in enumerate(groups, 1):
            labels = sorted({classes[items[k][1]] for k in g})
            w.writerow([n, len(g), "/".join(labels), len(labels) > 1, " | ".join(items[k][0] for k in g)])

    # Suggestions ONLY for objective cases (identical images). You decide; the split reads only your file.
    suggested = []
    for g in (g for g in make_groups(len(items), pairs, -1) if len(g) > 1):    # exact duplicates only
        labels = {items[k][1] for k in g}
        if len(labels) > 1:
            names = "/".join(sorted(classes[l] for l in labels))
            suggested += [(items[k][0], f"identical image labelled {names}: label conflict") for k in g]
        else:
            suggested += [(items[k][0], f"exact duplicate of {items[g[0]][0]} (that copy is kept)") for k in g[1:]]
    with open(out_dir / "suggested_exclusions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path", "reason"])
        w.writerows(suggested)

    drawn = draw_sheets(pairs, items, classes, root, out_dir)

    # How the groups would change with the threshold (watch "largest group": chaining merges unrelated images)
    table = []
    for t in range(REVIEW_MAX_DIST + 1):
        multi = [g for g in make_groups(len(items), pairs, t) if len(g) > 1]
        table.append({"phash_dist": t, "multi_image_groups": len(multi),
                      "images_in_them": sum(map(len, multi)), "largest_group": max(map(len, multi), default=0),
                      "cross_class_groups": sum(len({items[k][1] for k in g}) > 1 for g in multi)})
    kinds = Counter(p["kind"] for p in pairs)
    near_by_dist = Counter(p["dist"] for p in pairs if p["kind"] == "near")
    summary = {"dataset_fingerprint_sha256": fingerprint, "images": len(items),
               "exact_file_pairs": kinds["exact_file"], "exact_pixel_pairs": kinds["exact_pixels"],
               "near_pairs_by_distance": {d: near_by_dist[d] for d in range(REVIEW_MAX_DIST + 1)},
               "cross_class_pairs": sum(p["cross_class"] for p in pairs),
               "mirrored_pairs": sum(p["mirrored"] for p in pairs),
               "threshold_table": table, "suggested_exclusions": len(suggested),
               "settings": {"phash_dist": phash_dist, "review_max_dist": REVIEW_MAX_DIST}}
    (out_dir / "review_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\nexact duplicate pairs: {kinds['exact_file']} identical files, {kinds['exact_pixels']} identical pixels only")
    print("near-duplicate pairs by pHash distance:", {d: near_by_dist[d] for d in range(REVIEW_MAX_DIST + 1)})
    print(f"cross-class pairs (possible label conflicts): {summary['cross_class_pairs']} | mirrored pairs: {summary['mirrored_pairs']}")
    print("\nphash_dist  groups  images_in_groups  largest  cross_class_groups")
    for r in table:
        mark = "   <- current --phash_dist" if r["phash_dist"] == phash_dist else ""
        print(f"{r['phash_dist']:>10}  {r['multi_image_groups']:>6}  {r['images_in_them']:>16}  "
              f"{r['largest_group']:>7}  {r['cross_class_groups']:>18}{mark}")
    print(f"\nsuggested exclusions (identical images only): {len(suggested)}")
    print(f"review sheets: {drawn} of {len(pairs)} pairs drawn -> {out_dir.as_posix()}/duplicate_review_*.jpg")
    print("Nothing was excluded and data/splits.json was NOT written (review mode).")


# ----------------------------------------------------------------------------- split mode
def load_exclusions(path, items):
    if not path.exists():
        sys.exit(f"{path} not found. Create it after the review (columns: path,reason) - "
                 f"start from results/duplicates/suggested_exclusions.csv. Header only = exclude nothing.")
    known, excluded = {p for p, _ in items}, {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            p, reason = (row.get("path") or "").strip(), (row.get("reason") or "").strip()
            if p not in known:
                sys.exit(f"{path}: '{p}' is not an image in the dataset")
            if not reason:
                sys.exit(f"{path}: no reason given for '{p}' - every exclusion needs a justification")
            excluded[p] = reason
    return excluded


def load_related(path, items_used):
    """Manually confirmed related pairs (same capture event) that pHash did not group."""
    if not path:
        return []
    index = {p: k for k, (p, _) in enumerate(items_used)}
    related = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            pa, pb = (row.get("path_a") or "").strip(), (row.get("path_b") or "").strip()
            reason = (row.get("reason") or "").strip()
            if pa not in index or pb not in index:
                sys.exit(f"{path}: '{pa}' / '{pb}' is not a pair of images used in the split")
            if not reason:
                sys.exit(f"{path}: no reason given for '{pa}' / '{pb}'")
            related.append({"i": index[pa], "j": index[pb], "path_a": pa, "path_b": pb, "reason": reason})
    return related


def keep_related_together(split, items_used, groups, related):
    """Applied after the stratified draw, so every image not linked to a confirmed pair keeps its partition.
    Each connected set (duplicate groups + confirmed pairs) goes to the partition already holding most of its
    images (ties: the earlier of train, val, test). This moves the fewest images and never splits a group."""
    if not related:
        return split, []
    order = ("train", "val", "test")
    where = {p: s for s in order for p, _ in split[s]}
    label = dict((p, l) for p, l in items_used)
    parent = list(range(len(items_used)))

    def root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for g in groups:
        for k in g[1:]:
            parent[root(k)] = root(g[0])
    for p in related:
        parent[root(p["i"])] = root(p["j"])
    sets = defaultdict(list)
    for k in range(len(items_used)):
        sets[root(k)].append(k)
    moves = []
    for members in sets.values():
        count = Counter(where[items_used[k][0]] for k in members)
        if len(count) < 2:
            continue
        target = min(count, key=lambda s: (-count[s], order.index(s)))
        moves += [{"path": items_used[k][0], "from": where[items_used[k][0]], "to": target}
                  for k in members if where[items_used[k][0]] != target]
    moved = {m["path"] for m in moves}
    new = {s: [e for e in split[s] if e[0] not in moved] for s in order}
    for m in sorted(moves, key=lambda m: m["path"]):
        new[m["to"]].append([m["path"], label[m["path"]]])
    return new, moves


def make_split(items, groups, a):
    """The original stratified split, applied to duplicate groups instead of single images."""
    def group_label(g):                                         # majority label (ties: lowest label)
        counts = Counter(items[k][1] for k in g)
        return min(counts, key=lambda l: (-counts[l], l))
    keys, labels = list(range(len(groups))), [group_label(g) for g in groups]
    k_train, k_tmp, _, y_tmp = train_test_split(keys, labels, test_size=a.val + a.test,
                                                stratify=labels, random_state=a.seed)
    k_val, k_test = train_test_split(k_tmp, test_size=a.test / (a.val + a.test),
                                     stratify=y_tmp, random_state=a.seed)
    flat = lambda ks: [list(items[m]) for k in ks for m in groups[k]]
    return {"train": flat(k_train), "val": flat(k_val), "test": flat(k_test)}


def validate(split, classes, items_used, excluded, pairs_used, root):
    """Item 9 checks. Returns a list of problems; the split is only written if it is empty."""
    problems, where = [], {}
    for s, entries in split.items():
        for path, label in entries:
            if path in where:
                problems.append(f"{path} appears in {where[path]} and {s}")
            where[path] = s
            if not (root / path).is_file():
                problems.append(f"file not found: {path}")
            if classes[label] != path.split("/")[0]:
                problems.append(f"label {label} does not match folder of {path}")
    expected = {p for p, _ in items_used}
    if set(where) != expected:
        problems.append(f"{len(expected ^ set(where))} images missing from / extra in the split")
    if set(where) & set(excluded):
        problems.append("an excluded image is in the split")
    for p in pairs_used:                                        # leakage: every linked pair in ONE partition
        pa, pb = items_used[p["i"]][0], items_used[p["j"]][0]
        if where.get(pa) != where.get(pb):
            problems.append(f"duplicate pair split across partitions: {pa} / {pb}")
    for s, entries in split.items():
        missing = set(range(len(classes))) - {l for _, l in entries}
        if missing:
            problems.append(f"{s} has no images of {[classes[m] for m in sorted(missing)]}")
    return problems


def main():
    ap = argparse.ArgumentParser(description="Leakage-aware stratified split (P1).")
    ap.add_argument("--data_dir", default="data/images")
    ap.add_argument("--out", default="data/splits.json")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--test", type=float, default=0.15)
    ap.add_argument("--phash_dist", type=int, default=6, help="max pHash distance (bits) that groups near-duplicates")
    ap.add_argument("--exclusions", default="data/excluded_images.csv")
    ap.add_argument("--related", default="", help="CSV of manually confirmed related pairs (path_a,path_b,reason)")
    ap.add_argument("--review", action="store_true", help="only write duplicate evidence to results/duplicates/")
    ap.add_argument("--overwrite", action="store_true", help="replace an existing splits.json (team decision only)")
    a = ap.parse_args()
    root, out_path = Path(a.data_dir), Path(a.out)
    if not a.review and out_path.exists() and not a.overwrite:
        sys.exit(f"{out_path} already exists. The split is made ONCE (README); use --overwrite only if the team agrees.")

    classes, items = scan(root)
    print(f"{len(items)} images in {len(classes)} classes - hashing (about a minute) ...")
    hashes = [hash_image(root / p) for p, _ in items]
    fingerprint = hashlib.sha256("\n".join(f"{p}\t{h['md5']}" for (p, _), h in zip(items, hashes)).encode()).hexdigest()
    print(f"dataset fingerprint: {fingerprint}  (must equal results/data_inspection/summary.json)")

    if a.review:
        pairs = find_pairs(items, hashes, max(REVIEW_MAX_DIST, a.phash_dist))
        review(items, classes, pairs, root, a.phash_dist, fingerprint, Path("results/duplicates"))
        return

    excluded = load_exclusions(Path(a.exclusions), items)
    keep = [k for k, (p, _) in enumerate(items) if p not in excluded]
    items_used, hashes_used = [items[k] for k in keep], [hashes[k] for k in keep]
    pairs_used = [p for p in find_pairs(items_used, hashes_used, a.phash_dist) if linked(p, a.phash_dist)]
    groups = make_groups(len(items_used), pairs_used, a.phash_dist)
    related = load_related(a.related, items_used)
    split = make_split(items_used, groups, a)
    if split != make_split(items_used, groups, a):
        sys.exit("split is not reproducible - nothing written")
    split, moves = keep_related_together(split, items_used, groups, related)
    problems = validate(split, classes, items_used, excluded, pairs_used + related, root)
    if problems:
        print("\n".join("PROBLEM: " + x for x in problems[:20]))
        sys.exit(f"{len(problems)} validation problem(s) - data/splits.json was NOT written")

    out = {"classes": classes, "seed": a.seed, **split}                 # unchanged format for src/dataset.py
    out_path.write_text(json.dumps(out))

    # report: class distribution per partition + everything needed to reproduce and justify the split
    n_used = len(items_used)
    counts = {s: Counter(classes[l] for _, l in split[s]) for s in split}
    overall = Counter(classes[l] for _, l in items_used)
    deviation = max(abs(100 * counts[s][c] / len(split[s]) - 100 * overall[c] / n_used) for s in split for c in classes)
    multi = [g for g in groups if len(g) > 1]
    where = {p: s for s in split for p, _ in split[s]}
    report = {
        "settings": {"seed": a.seed, "val": a.val, "test": a.test, "phash_dist": a.phash_dist,
                     "exclusions_file": a.exclusions},
        "dataset_fingerprint_sha256": fingerprint,
        "counts": {"images_found": len(items), "excluded": len(excluded), "used": n_used, "groups": len(groups),
                   "multi_image_groups": len(multi), "images_in_multi_image_groups": sum(map(len, multi)),
                   "largest_group": max(map(len, multi), default=1)},
        "split_sizes": {s: len(split[s]) for s in split},
        "split_percent": {s: round(100 * len(split[s]) / n_used, 2) for s in split},
        "class_counts": {s: {c: counts[s][c] for c in classes} for s in split},
        "max_class_share_deviation_pct_points": round(deviation, 2),
        "excluded": [{"path": p, "reason": r} for p, r in sorted(excluded.items())],
        "multi_image_groups": [{"partition": where[items_used[g[0]][0]], "members": [items_used[k][0] for k in g]}
                               for g in multi],
        "validation": {"passed": True, "checks": ["files exist", "labels match folders", "no image in two partitions",
                                                  "all used images present, no excluded image", "no duplicate pair "
                                                  "split across partitions", "every class in every partition",
                                                  "same seed gives the same split"]},
        "environment": {"python": platform.python_version(), "numpy": np.__version__},
    }
    if a.related:                                    # only then: keeps the old report identical without --related
        report["settings"]["related_file"] = a.related
        report["validation"]["checks"].append("confirmed related pairs in one partition")
        report["manual_related_pairs"] = [{"path_a": p["path_a"], "path_b": p["path_b"], "reason": p["reason"]}
                                          for p in related]
        report["moved_after_stratified_draw"] = moves
    Path("results").mkdir(exist_ok=True)
    Path("results/split_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    for m in moves:
        print(f"moved to keep a confirmed related pair together: {m['path']}  {m['from']} -> {m['to']}")
    print(f"\nexcluded {len(excluded)} | used {n_used} | groups {len(groups)} "
          f"({len(multi)} with 2+ images, largest {report['counts']['largest_group']})")
    print("class   " + "  ".join(f"{s:>6}" for s in split))
    for c in classes:
        print(f"{c:<6}  " + "  ".join(f"{counts[s][c]:>6}" for s in split))
    print("total   " + "  ".join(f"{len(split[s]):>6}" for s in split),
          "  (" + " / ".join(f"{report['split_percent'][s]}%" for s in split) + ")")
    print(f"largest class-share difference vs. whole dataset: {deviation:.2f} percentage points")
    print("all validation checks passed -> wrote", out_path.as_posix(), "and results/split_report.json")


if __name__ == "__main__":
    main()
