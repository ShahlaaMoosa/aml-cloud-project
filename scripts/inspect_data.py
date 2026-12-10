"""Dataset inspection and image-quality report for the CCSN cloud images.        OWNER: P1

Run from the repository root:
    python scripts/inspect_data.py
    python scripts/inspect_data.py --data_dir data/images --out_dir results/data_inspection

Sections (same numbers as the P1 task list; the output feeds report section 4.1):
  1. Corrupted / unreadable images   - every file is decoded with PIL exactly like src/dataset.py does
  2. Dimensions, formats, colour modes
  3. Class imbalance
  4. Brightness, contrast, sharpness  - measured on the greyscale version of each image
  5. Suspicious images for MANUAL review (simple rules + per-class statistical outliers)
  6. Representative samples of every class (fixed seed)
  7. Figures for the report
  8. Saved statistics: image_stats.csv, suspicious_images.csv, summary.json, figures/

Guarantees
  * Read-only: nothing in --data_dir is changed, moved or deleted. A flag only means "a human should look".
  * Same files as the split: same class-folder rule and file extensions as scripts/split_data.py.
  * Reproducible: sorted file order, fixed seed, no timestamps -> same data + same code = identical outputs.
  * No new dependencies: only numpy, pillow and matplotlib from requirements.txt.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import platform
import random
import sys
import textwrap
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import PIL
from PIL import Image
import matplotlib
matplotlib.use("Agg")                      # draw straight to files (no screen needed)
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba

# ----------------------------------------------------------------------------- settings
# The thresholds below are also written to summary.json, so the report can quote them.
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}     # SAME rule as scripts/split_data.py
CLASS_NAMES = {"Ac": "Altocumulus", "As": "Altostratus", "Cb": "Cumulonimbus", "Cc": "Cirrocumulus",
               "Ci": "Cirrus", "Cs": "Cirrostratus", "Ct": "Contrail", "Cu": "Cumulus",
               "Ns": "Nimbostratus", "Sc": "Stratocumulus", "St": "Stratus"}
METRIC_SIZE = (256, 256)    # metrics are measured at one fixed size so all images are comparable
ROBUST_Z = 3.5              # modified z-score cut-off for outliers (Iglewicz & Hoaglin, 1993)
MIN_GROUP = 5               # need at least this many images in a class to look for outliers
MIN_CONTRAST = 5.0          # grey-level std below this (0-255 scale) -> almost uniform image
MAX_CLIPPED_PCT = 30.0      # more than this % of pixels <= 5 or >= 250 -> heavily under/over-exposed
MIN_COLOUR_DIFF = 1.0       # mean difference between R, G, B below this -> no colour at all
SAMPLES_PER_CLASS = 6       # images per class in the sample grid
SHEET_COLS, SHEET_ROWS = 6, 5               # review sheets: 30 thumbnails per page
SPLIT_SHARE = 0.15          # val share = test share in scripts/split_data.py (only for the class table)

# Figure style: one hue for data, quiet grey chrome
BLUE, INK, INK_2, GRID, AXIS = "#257de0", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "axes.edgecolor": AXIS,
                     "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
                     "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white"})


# ----------------------------------------------------------------------------- 1. scan + read
def scan(root):
    """List class folders and image files using the same rule as split_data.py.
    Anything the split would silently ignore is reported in `other`."""
    classes = sorted(d.name for d in root.iterdir() if d.is_dir())
    images, other = [], []
    for item in sorted(root.iterdir(), key=lambda p: p.name):
        if not item.is_dir():
            other.append({"path": item.name, "issue": "file outside the class folders"})
    for c in classes:
        for f in sorted((root / c).iterdir(), key=lambda p: p.name):   # sort by name: same order on every OS
            rel = f.relative_to(root).as_posix()                        # forward slashes on every OS
            if f.is_dir():
                n = sum(1 for x in f.rglob("*") if x.suffix.lower() in IMAGE_EXTS)
                other.append({"path": rel + "/", "issue": f"sub-folder holding {n} image(s)"})
            elif f.suffix.lower() in IMAGE_EXTS:
                images.append({"path": rel, "class": c})
            else:
                other.append({"path": rel, "issue": "not an image file extension"})
    return classes, images, other


def read_image(path):
    """Decode one file the way the training code will. Returns (RGB image or None, info dict)."""
    data = path.read_bytes()
    info = {"md5": hashlib.md5(data).hexdigest(), "file_kb": round(len(data) / 1024, 2), "readable": False,
            "error": "", "decoder_warning": "", "format": "", "mode": "", "width": 0, "height": 0}
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with Image.open(io.BytesIO(data)) as im:      # (a) check the file structure
                im.verify()
            with Image.open(io.BytesIO(data)) as im:      # (b) verify() closes the image: open it again
                info.update(format=im.format or "", mode=im.mode, width=im.width, height=im.height)
                rgb = im.convert("RGB")                   #     full decode, same call as src/dataset.py
        info["decoder_warning"] = " | ".join(sorted({str(w.message) for w in caught}))
        info["readable"] = True
        return rgb, info
    except PIL.UnidentifiedImageError:                    # empty file, or bytes that are not an image
        info["error"] = "UnidentifiedImageError: not a recognisable image (empty, damaged or another file type)"
        return None, info
    except Exception as e:                                # truncated, damaged data, ...
        info["error"] = f"{type(e).__name__}: {e}"
        return None, info


# ----------------------------------------------------------------------------- 4. quality metrics
def quality_metrics(rgb):
    """Brightness, contrast and sharpness of one image (plus exposure clipping and colour content)."""
    if rgb.size != METRIC_SIZE:                               # same size for every image -> comparable
        rgb = rgb.resize(METRIC_SIZE, Image.Resampling.BILINEAR)
    arr = np.asarray(rgb, dtype=np.float64)                   # height x width x 3, values 0..255
    grey = np.asarray(rgb.convert("L"), dtype=np.float64)     # luminance 0..255 (ITU-R 601-2)
    lap = (grey[:-2, 1:-1] + grey[2:, 1:-1] + grey[1:-1, :-2] + grey[1:-1, 2:]
           - 4 * grey[1:-1, 1:-1])                            # 4-neighbour Laplacian (edge response)
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    return {
        "brightness": grey.mean(),                            # 0 = black ... 255 = white
        "contrast": grey.std(),                               # RMS contrast: spread of grey levels
        "sharpness": lap.var(),                               # variance of Laplacian: more fine detail = higher
        "clipped_pct": ((grey <= 5) | (grey >= 250)).mean() * 100,
        "colour_diff": (np.abs(r - g) + np.abs(g - b) + np.abs(r - b)).mean() / 3,
    }


# ----------------------------------------------------------------------------- 5. flags for review
def robust_z(values):
    """Modified z-score (Iglewicz & Hoaglin, 1993): 0.6745 * (x - median) / MAD.
    Uses median and MAD instead of mean and std, so the outliers we look for don't hide themselves."""
    v = np.asarray(values, dtype=np.float64)
    med = np.median(v)
    mad = np.median(np.abs(v - med))
    return np.zeros_like(v) if mad == 0 else 0.6745 * (v - med) / mad


def flag_images(rows, classes):
    """Give every image a list of (reason_key, text). An empty list means nothing unusual was found."""
    sizes = Counter((r["width"], r["height"]) for r in rows if r["readable"])
    common_size = sizes.most_common(1)[0][0] if sizes else None
    ext_format = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG"}
    for r in rows:
        reasons = []
        if not r["readable"]:
            reasons.append(("unreadable", "unreadable file (see error column)"))
        else:
            expected = ext_format[Path(r["path"]).suffix.lower()]
            if r["decoder_warning"]:
                reasons.append(("decoder_warning", "decoder warning"))
            if r["format"] != expected:
                reasons.append(("format_mismatch", f"named {expected} but is {r['format']}"))
            if r["mode"] != "RGB":
                reasons.append(("colour_mode", f"colour mode {r['mode']}"))
            if (r["width"], r["height"]) != common_size:
                reasons.append(("unusual_size", f"size {r['width']}x{r['height']}"))
            if r["contrast"] < MIN_CONTRAST:
                reasons.append(("almost_uniform", "almost uniform"))
            if r["clipped_pct"] > MAX_CLIPPED_PCT:
                reasons.append(("clipped", f"{r['clipped_pct']:.0f}% pixels clipped"))
            if r["colour_diff"] < MIN_COLOUR_DIFF:
                reasons.append(("no_colour", "no colour (greyscale)"))
        r["reasons"] = reasons

    # Outliers are judged WITHIN each class: a dark image is normal for Nimbostratus, odd for Cirrus.
    words = {"brightness": ("dark", "bright"), "contrast": ("low-contrast", "high-contrast"),
             "sharpness": ("smooth", "detailed")}
    for c in classes:
        group = [r for r in rows if r["class"] == c and r["readable"]]
        if len(group) < MIN_GROUP:
            continue
        for metric, (low, high) in words.items():
            # sharpness spans several orders of magnitude, so it is compared on a log scale
            vals = [math.log10(1 + r[metric]) if metric == "sharpness" else r[metric] for r in group]
            for r, z in zip(group, robust_z(vals)):
                r[f"z_{metric}"] = float(z)
                if abs(z) > ROBUST_Z:
                    side = low if z < 0 else high
                    r["reasons"].append((f"{metric}_{'low' if z < 0 else 'high'}",
                                         f"unusually {side} for {c} (z={z:+.1f})"))


# ----------------------------------------------------------------------------- 3. class balance
def class_distribution(rows, classes):
    counts = {c: sum(1 for r in rows if r["class"] == c and r["readable"]) for c in classes}
    n = sum(counts.values())
    largest = max(classes, key=lambda c: counts[c])
    smallest = min(classes, key=lambda c: counts[c])
    p = np.array([counts[c] / n for c in classes if counts[c] > 0])
    entropy = float(-(p * np.log(p)).sum() / math.log(len(classes))) if len(classes) > 1 else 1.0
    return {
        "counts": counts,
        "percent": {c: round(100 * counts[c] / n, 2) for c in classes},
        "largest": largest, "smallest": smallest,
        "imbalance_ratio_largest_to_smallest": round(counts[largest] / counts[smallest], 3) if counts[smallest] else None,
        "normalised_entropy": round(entropy, 4),            # 1.0 = perfectly balanced
        "approx_images_per_class_in_val_and_in_test": {c: round(counts[c] * SPLIT_SHARE) for c in classes},
    }


# ----------------------------------------------------------------------------- 6 + 7. figures
def quiet_axes(ax, grid_axis):
    """Hairline grid behind the data, no top/right frame."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_class_distribution(dist, path):
    order = sorted(dist["counts"], key=lambda c: (-dist["counts"][c], c))      # largest first
    vals = [dist["counts"][c] for c in order]
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    y = np.arange(len(order))
    equal = sum(vals) / len(vals)                      # what every class would have if balanced
    ax.axvline(equal, color=INK_2, linewidth=1, zorder=0.8)          # behind the bars
    ax.text(equal, -0.95, f" equal share = {equal:.0f}", fontsize=8, color=INK_2, va="center")
    ax.barh(y, vals, height=0.55, color=BLUE, zorder=2)
    for yi, v in zip(y, vals):                         # count at the bar tip, on white so the line can't cross it
        ax.text(v + max(vals) * 0.012, yi, f"{v}", va="center", fontsize=9, color=INK, zorder=3,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
    ax.set_yticks(y, [f"{c}  {CLASS_NAMES.get(c, c)}" for c in order], color=INK)
    ax.set_ylim(len(order) - 0.4, -1.4)                # largest at the top, room above for the line label
    ax.set_xlim(0, max(vals) * 1.12)
    ax.set_xlabel("Images")
    quiet_axes(ax, "x")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ratio = dist["imbalance_ratio_largest_to_smallest"]
    fig.suptitle(f"Images per class (n = {sum(vals):,})", x=0.02, ha="left", fontsize=12, color=INK)
    ax.set_title(f"Largest / smallest class = {ratio} ({dist['largest']} {dist['counts'][dist['largest']]} "
                 f"vs {dist['smallest']} {dist['counts'][dist['smallest']]})", loc="left", fontsize=9, color=INK_2)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_quality_by_class(rows, classes, path):
    panels = [("brightness", "Brightness\n(mean grey level, 0-255)", False),
              ("contrast", "Contrast\n(grey-level std)", False),
              ("sharpness", "Sharpness\nlog10(1 + Laplacian var.)", True)]
    fig, axes = plt.subplots(3, 1, figsize=(8.0, 8.2), sharex=True)
    for ax, (metric, label, log) in zip(axes, panels):
        data = [[r[metric] for r in rows if r["class"] == c and r["readable"]] for c in classes]
        if log:                     # same log scale as the outlier test in flag_images()
            data = [np.log10(1 + np.asarray(d)) for d in data]
        ax.boxplot(data, widths=0.5, patch_artist=True,
                   boxprops=dict(facecolor=to_rgba(BLUE, 0.15), edgecolor=BLUE, linewidth=1),
                   whiskerprops=dict(color=BLUE, linewidth=1), capprops=dict(color=BLUE, linewidth=1),
                   medianprops=dict(color=INK, linewidth=1.6),
                   flierprops=dict(marker="o", markersize=3, markerfacecolor=INK_2,
                                   markeredgecolor="none", alpha=0.6))
        ax.set_ylabel(label)
        quiet_axes(ax, "y")
    axes[-1].set_xticks(range(1, len(classes) + 1), classes, color=INK)
    fig.suptitle("Image quality per class (box = middle 50%, line = median, dots = beyond 1.5 x IQR)",
                 x=0.02, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def blank_tile(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def plot_class_samples(rows, classes, root, dist, seed, path):
    rng = random.Random(seed)                         # fixed seed -> the same samples every run
    fig, axes = plt.subplots(len(classes), SAMPLES_PER_CLASS, squeeze=False,
                             figsize=(SAMPLES_PER_CLASS * 1.45 + 1.4, len(classes) * 1.45))
    for i, c in enumerate(classes):
        group = sorted(r["path"] for r in rows if r["class"] == c and r["readable"])
        picks = rng.sample(group, min(SAMPLES_PER_CLASS, len(group)))
        for j in range(SAMPLES_PER_CLASS):
            ax = axes[i][j]
            blank_tile(ax)
            if j < len(picks):
                with Image.open(root / picks[j]) as im:
                    ax.imshow(im.convert("RGB"))
        axes[i][0].set_ylabel(f"{c}\n{CLASS_NAMES.get(c, c)}\nn = {dist['counts'][c]}", rotation=0,
                              ha="right", va="center", fontsize=8, color=INK, labelpad=6)
    fig.suptitle(f"Random samples per class (seed {seed})", x=0.02, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(path, dpi=110, pil_kwargs={"quality": 90})
    plt.close(fig)


def plot_review_sheets(flagged, root, fig_dir):
    """Section 5: contact sheets of the flagged images, numbered like suspicious_images.csv."""
    per_page, paths = SHEET_COLS * SHEET_ROWS, []
    for page, start in enumerate(range(0, len(flagged), per_page), 1):
        chunk = flagged[start:start + per_page]
        n_rows = math.ceil(len(chunk) / SHEET_COLS)
        fig, axes = plt.subplots(n_rows, SHEET_COLS, squeeze=False, figsize=(SHEET_COLS * 1.9, n_rows * 2.25))
        for ax in axes.flat:
            ax.axis("off")
        for ax, r in zip(axes.flat, chunk):
            if r["readable"]:
                with Image.open(root / r["path"]) as im:
                    ax.imshow(im.convert("RGB"))
            else:
                ax.text(0.5, 0.5, "UNREADABLE", ha="center", va="center", color=INK_2, transform=ax.transAxes)
            first = textwrap.shorten(r["reasons"][0][1], 34, placeholder="...")
            more = f" (+{len(r['reasons']) - 1})" if len(r["reasons"]) > 1 else ""
            name = textwrap.shorten(Path(r["path"]).name, 26, placeholder="...")
            ax.set_title(f"#{r['review_id']}  {r['class']}  {name}\n{first}{more}", fontsize=6.5, color=INK)
        fig.suptitle(f"Images flagged for manual review - page {page} (see suspicious_images.csv)",
                     x=0.02, ha="left", fontsize=10, color=INK)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        out = fig_dir / f"review_sheet_{page:02d}.jpg"
        fig.savefig(out, dpi=110, pil_kwargs={"quality": 88})
        plt.close(fig)
        paths.append(out)
    return paths


# ----------------------------------------------------------------------------- 8. saving
def round_floats(x, nd=4):
    return round(float(x), nd) if isinstance(x, (float, np.floating)) else x


def quartiles(values):
    if not values:
        return None
    q1, med, q3 = np.percentile(values, [25, 50, 75])
    return {"min": round(float(min(values)), 3), "q1": round(float(q1), 3), "median": round(float(med), 3),
            "q3": round(float(q3), 3), "max": round(float(max(values)), 3)}


def print_table(header, table, text_cols=1):
    """Print an aligned table: the first `text_cols` columns left-aligned, numbers right-aligned."""
    widths = [max(len(str(x)) for x in col) for col in zip(header, *table)]
    for line in [header] + table:
        print("  " + "  ".join(str(x).ljust(w) if i < text_cols else str(x).rjust(w)
                               for i, (x, w) in enumerate(zip(line, widths))))


def main():
    ap = argparse.ArgumentParser(description="Dataset inspection and image-quality report (P1).")
    ap.add_argument("--data_dir", default="data/images")
    ap.add_argument("--out_dir", default="results/data_inspection")
    ap.add_argument("--seed", type=int, default=0, help="seed for picking the sample images")
    a = ap.parse_args()
    root, out = Path(a.data_dir), Path(a.out_dir)
    if not root.is_dir():
        sys.exit(f"data_dir not found: {root}  (expected data/images/<class>/*.jpg)")
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    for old in fig_dir.glob("review_sheet_*.jpg"):    # remove sheets from an earlier run
        old.unlink()

    # 1 + 2 + 4: read every image once and measure it
    classes, rows, other = scan(root)
    metric_keys = ("brightness", "contrast", "sharpness", "clipped_pct", "colour_diff")
    for k, r in enumerate(rows, 1):
        rgb, info = read_image(root / r["path"])
        r.update(info)
        r.update(quality_metrics(rgb) if rgb is not None else {m: None for m in metric_keys})
        if k % 500 == 0:
            print(f"  checked {k}/{len(rows)} images")
    readable = [r for r in rows if r["readable"]]
    unreadable = [r for r in rows if not r["readable"]]
    warned = [r for r in readable if r["decoder_warning"]]

    print("\n== 1. Corrupted / unreadable images ==")
    print(f"  class folders: {len(classes)} | image files: {len(rows)} | readable: {len(readable)} "
          f"| unreadable: {len(unreadable)} | decoder warnings: {len(warned)}")
    for r in unreadable:
        print(f"  UNREADABLE  {r['path']}  ->  {r['error']}")
    for r in warned:
        print(f"  WARNING     {r['path']}  ->  {r['decoder_warning']}")
    print(f"  items the split would ignore (not images / not in a class folder): {len(other)}")
    for o in other:
        print(f"  IGNORED     {o['path']}  ->  {o['issue']}")

    print("\n== 2. Dimensions, formats, colour modes ==")
    sizes = Counter(f"{r['width']}x{r['height']}" for r in readable)
    formats = Counter(r["format"] for r in readable)
    modes = Counter(r["mode"] for r in readable)
    kb = [r["file_kb"] for r in readable]
    no_colour = sum(r["colour_diff"] < MIN_COLOUR_DIFF for r in readable)
    print(f"  sizes:   {dict(sizes.most_common())}")
    print(f"  formats: {dict(formats.most_common())}")
    print(f"  modes:   {dict(modes.most_common())}")
    if kb:
        print(f"  file size: min {min(kb):.1f} KB, median {np.median(kb):.1f} KB, max {max(kb):.1f} KB")
    print(f"  images with no colour content (greyscale content, whatever the mode): {no_colour}")

    print("\n== 3. Class distribution ==")
    dist = class_distribution(rows, classes)
    print_table(["class", "name", "images", "share", f"~val/test ({SPLIT_SHARE:.0%} each)"],
                [[c, CLASS_NAMES.get(c, "?"), dist["counts"][c], f"{dist['percent'][c]:.1f}%",
                  dist["approx_images_per_class_in_val_and_in_test"][c]] for c in classes], text_cols=2)
    print(f"  largest/smallest = {dist['imbalance_ratio_largest_to_smallest']} "
          f"({dist['largest']} {dist['counts'][dist['largest']]} / {dist['smallest']} "
          f"{dist['counts'][dist['smallest']]}) | normalised entropy = {dist['normalised_entropy']} "
          f"(1 = perfectly balanced)")

    print("\n== 4. Brightness / contrast / sharpness (median per class) ==")
    def median_of(metric, cls):                       # cls = a class name, or "all"
        return np.median([r[metric] for r in readable if cls == "all" or r["class"] == cls])
    shown = [c for c in classes if dist["counts"][c]] + ["all"]
    print_table(["class", "brightness", "contrast", "sharpness", "colour"],
                [[c] + [f"{median_of(m, c):.1f}" for m in ("brightness", "contrast", "sharpness", "colour_diff")]
                 for c in shown])

    print("\n== 5. Suspicious images for manual review ==")
    flag_images(rows, classes)
    flagged = [r for r in rows if r["reasons"]]
    flagged.sort(key=lambda r: (r["readable"], -len(r["reasons"]), r["path"]))   # worst first
    for i, r in enumerate(flagged, 1):
        r["review_id"] = i
    reason_counts = Counter(key for r in flagged for key, _ in r["reasons"])
    share = 100 * len(flagged) / max(len(rows), 1)
    print(f"  flagged: {len(flagged)} of {len(rows)} images ({share:.1f}%) - a flag means 'look at it', not 'remove it'")
    for key, n in sorted(reason_counts.items(), key=lambda kv: (-kv[1], kv[0])):
        print(f"    {key:<22} {n}")

    # 6 + 7: figures
    plot_class_distribution(dist, fig_dir / "class_distribution.png")
    plot_quality_by_class(readable, classes, fig_dir / "quality_by_class.png")
    plot_class_samples(readable, classes, root, dist, a.seed, fig_dir / "class_samples.jpg")
    sheets = plot_review_sheets(flagged, root, fig_dir)

    # 8: save everything (rounded numbers, fixed column order -> identical files on every run)
    stat_cols = ["path", "class", "readable", "error", "decoder_warning", "format", "mode", "width", "height",
                 "file_kb", "md5", *metric_keys, "z_brightness", "z_contrast", "z_sharpness", "reasons"]
    with open(out / "image_stats.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(stat_cols)
        for r in rows:
            r_out = {**r, "reasons": "; ".join(text for _, text in r["reasons"])}
            w.writerow(["" if r_out.get(k) is None else round_floats(r_out.get(k, "")) for k in stat_cols])
    review_cols = ["review_id", "path", "class", "reasons", "error", *metric_keys]
    with open(out / "suspicious_images.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(review_cols)
        for r in flagged:
            r_out = {**r, "reasons": "; ".join(text for _, text in r["reasons"])}
            w.writerow(["" if r_out.get(k) is None else round_floats(r_out[k]) for k in review_cols])

    fingerprint = hashlib.sha256("\n".join(f"{r['path']}\t{r['md5']}" for r in rows).encode()).hexdigest()
    script_hash = hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    summary = {
        "dataset": {"data_dir": a.data_dir, "fingerprint_sha256": fingerprint,
                    "fingerprint_note": "sha256 over sorted 'path<TAB>md5' lines of all image files",
                    "classes": classes, "class_names": {c: CLASS_NAMES.get(c, c) for c in classes}},
        "1_integrity": {"image_files": len(rows), "readable": len(readable),
                        "unreadable": [{"path": r["path"], "error": r["error"]} for r in unreadable],
                        "decoder_warnings": [{"path": r["path"], "warning": r["decoder_warning"]} for r in warned],
                        "ignored_by_split": other},
        "2_properties": {"sizes": dict(sizes.most_common()), "formats": dict(formats.most_common()),
                         "modes": dict(modes.most_common()), "file_kb": quartiles(kb),
                         "images_without_colour": int(no_colour)},
        "3_class_distribution": dist,
        "4_quality": {"overall": {m: quartiles([r[m] for r in readable]) for m in metric_keys},
                      "by_class": {c: {m: quartiles([r[m] for r in readable if r["class"] == c])
                                       for m in ("brightness", "contrast", "sharpness")} for c in classes}},
        "5_review_flags": {"flagged_images": len(flagged), "by_reason": dict(sorted(reason_counts.items())),
                           "review_sheets": [p.name for p in sheets]},
        "settings": {"image_exts": sorted(IMAGE_EXTS), "metric_size": list(METRIC_SIZE),
                     "robust_z_cutoff": ROBUST_Z, "min_group_for_outliers": MIN_GROUP,
                     "min_contrast": MIN_CONTRAST, "max_clipped_pct": MAX_CLIPPED_PCT,
                     "min_colour_diff": MIN_COLOUR_DIFF, "sample_seed": a.seed,
                     "samples_per_class": SAMPLES_PER_CLASS},
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "pillow": PIL.__version__, "matplotlib": matplotlib.__version__,
                        "script_sha256": script_hash},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n== 6-8. Saved ==")
    for p in sorted(out.rglob("*")):
        if p.is_file():
            print(f"  {p.as_posix()}  ({p.stat().st_size / 1024:.0f} KB)")
    print(f"  dataset fingerprint: {fingerprint}")


if __name__ == "__main__":
    main()