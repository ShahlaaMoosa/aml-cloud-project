
import json
import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


# Project paths
ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
OUTPUT_DIR = RESULTS_DIR / "comparison"

MODELS = {
    "Baseline": "final_baseline.json",
    "GA": "final_ga.json",
    "Random Search": "final_random.json"
}


def load_results():
    """Load final evaluation results for all models."""
    results = {}

    for model_name, filename in MODELS.items():
        file_path = RESULTS_DIR / filename

        if not file_path.exists():
            raise FileNotFoundError(
                f"Missing file: {file_path}\n"
                "Final evaluation results are not ready yet."
            )

        with open(file_path, "r", encoding="utf-8") as file:
            results[model_name] = json.load(file)

    return results



def create_summary(results):
    rows = []

    metrics = [
        "accuracy",
        "macro_f1",
        "macro_precision",
        "macro_recall",
        "train_time",
        "inference_ms_per_image"
    ]

    for model_name, data in results.items():
        runs = data.get("runs", [])
        row = {"Model": model_name}

        for metric in metrics:
            values = []

            for run in runs:
                if metric in ("macro_precision", "macro_recall"):
                    value = run.get("metrics", {}).get(metric)
                else:
                    value = run.get(metric)

                    if value is None:
                        value = run.get("metrics", {}).get(metric)

                if value is not None:
                    values.append(float(value))

            if not values:
                raise ValueError(
                    f"Missing metric '{metric}' for {model_name}"
                )

            row[f"{metric}_mean"] = float(np.mean(values))
            row[f"{metric}_std"] = float(np.std(values))

        rows.append(row)

    return rows



def save_csv(rows):
    """Save comparison table as CSV."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    file_path = OUTPUT_DIR / "model_comparison.csv"

    with open(file_path, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved: {file_path}")


def plot_performance(rows):
    """Plot Accuracy and Macro F1 comparison."""
    models = [row["Model"] for row in rows]
    x = np.arange(len(models))
    width = 0.35

    accuracy = [row["accuracy_mean"] * 100 for row in rows]
    accuracy_std = [row["accuracy_std"] * 100 for row in rows]

    f1 = [row["macro_f1_mean"] * 100 for row in rows]
    f1_std = [row["macro_f1_std"] * 100 for row in rows]

    plt.figure(figsize=(9, 5))

    plt.bar(
        x - width / 2, accuracy, width,
        yerr=accuracy_std, capsize=5, label="Accuracy"
    )

    plt.bar(
        x + width / 2, f1, width,
        yerr=f1_std, capsize=5, label="Macro F1"
    )

    plt.xticks(x, models)
    plt.ylabel("Score (%)")
    plt.title("Final Test Performance Comparison")
    plt.legend()
    plt.tight_layout()

    plt.savefig(OUTPUT_DIR / "performance_comparison.png", dpi=300)
    plt.close()


def plot_costs(rows):
    """Plot training and inference time comparison."""
    models = [row["Model"] for row in rows]
    x = np.arange(len(models))
    width = 0.35

    training = [row["train_time_mean"] for row in rows]
    inference = [row["inference_ms_per_image_mean"] for row in rows]

    fig, ax1 = plt.subplots(figsize=(9, 5))

    ax1.bar(
        x - width / 2, training, width,
        label="Training Time (seconds)"
    )
    ax1.set_ylabel("Training Time (seconds)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(models)

    ax2 = ax1.twinx()
    ax2.bar(
        x + width / 2, inference, width,
        label="Inference Time (ms/image)"
    )
    ax2.set_ylabel("Inference Time (ms/image)")

    ax1.set_title("Training and Inference Cost Comparison")

    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(handles1 + handles2, labels1 + labels2, loc="upper left")

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "cost_comparison.png", dpi=300)
    plt.close(fig)



def plot_search_cost():
    """Compare hyperparameter search time for GA and Random Search."""

    search_files = {
        "GA": RESULTS_DIR / "ga_main.json",
        "Random Search": RESULTS_DIR / "random_main.json"
    }

    models = []
    times = []

    for model_name, file_path in search_files.items():
        if not file_path.exists():
            print(f"Warning: Missing search file: {file_path}")
            continue

        with open(file_path, "r", encoding="utf-8") as file:
            data = json.load(file)

        total_seconds = data.get("total_seconds")

        if total_seconds is None:
            print(f"Warning: Search time missing for {model_name}")
            continue

        models.append(model_name)
        times.append(total_seconds / 60)

    if not models:
        print("No search-time data available.")
        return

    plt.figure(figsize=(8, 5))
    plt.bar(models, times)

    plt.ylabel("Search Time (minutes)")
    plt.title("Hyperparameter Search Time Comparison")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "search_time_comparison.png",
        dpi=300
    )
    plt.close()

    print("Saved search time comparison.")



def plot_confusion_matrices(results):
    """Save a separate confusion matrix for each model and seed."""

    for model_name, data in results.items():
        runs = data.get("runs", [])

        if not runs:
            print(f"Warning: No runs found for {model_name}")
            continue

        for idx, run in enumerate(runs):
            metrics = run.get("metrics", {})
            matrix = metrics.get("confusion_matrix")

            if matrix is None:
                print(f"Warning: No confusion matrix for {model_name}, run {idx}")
                continue

            cm = np.array(matrix)

            class_names = run.get("class_names")

            if not class_names or len(class_names) != cm.shape[0]:
                class_names = [str(i) for i in range(cm.shape[0])]

            seed = data.get("seeds", [idx] * len(runs))[idx]

            fig, ax = plt.subplots(figsize=(9, 8))

            image = ax.imshow(cm, interpolation="nearest")
            fig.colorbar(image, ax=ax)

            ax.set(
                title=f"{model_name} - Confusion Matrix (Seed {seed})",
                xlabel="Predicted Label",
                ylabel="True Label",
                xticks=np.arange(len(class_names)),
                yticks=np.arange(len(class_names)),
                xticklabels=class_names,
                yticklabels=class_names
            )

            plt.setp(ax.get_xticklabels(), rotation=45, ha="right")

            fig.tight_layout()

            safe_name = model_name.lower().replace(" ", "_")

            fig.savefig(
                OUTPUT_DIR / f"{safe_name}_seed_{seed}_confusion_matrix.png",
                dpi=300
            )

            plt.close(fig)

            print(f"Saved confusion matrix: {model_name}, seed {seed}")



def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results = load_results()
    rows = create_summary(results)

    save_csv(rows)
    plot_performance(rows)
    plot_costs(rows)
    plot_search_cost()
    plot_confusion_matrices(results)

    print("\nComparison completed successfully!")
    print(f"Output folder: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()