
"""
Task 3 - Evaluation Metrics and Visualization
Owner: P5

Provides reusable functions for:
1. Classification metrics
2. Confusion matrix visualization
3. Training and validation loss curves
4. GA and Random Search convergence curves
5. Model performance comparison
"""

from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    classification_report,
)


# --------------------------------------------------
# 1. CLASSIFICATION METRICS
# --------------------------------------------------

def compute_metrics(y_true, y_pred, class_names=None):
    """
    Calculate classification metrics.

    Parameters:
        y_true: Actual class labels
        y_pred: Predicted class labels
        class_names: List of class names

    Returns:
        Dictionary containing evaluation metrics.
    """

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if y_true.size == 0 or y_pred.size == 0:
        raise ValueError("y_true and y_pred cannot be empty.")

    if y_true.shape[0] != y_pred.shape[0]:
        raise ValueError("y_true and y_pred must have the same length.")

    labels = None

    if class_names is not None:
        labels = list(range(len(class_names)))

    return {
        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),

        "macro_f1": float(
            f1_score(
                y_true,
                y_pred,
                labels=labels,
                average="macro",
                zero_division=0
            )
        ),

        "macro_precision": float(
            precision_score(
                y_true,
                y_pred,
                labels=labels,
                average="macro",
                zero_division=0
            )
        ),

        "macro_recall": float(
            recall_score(
                y_true,
                y_pred,
                labels=labels,
                average="macro",
                zero_division=0
            )
        ),

        "confusion_matrix": confusion_matrix(
            y_true,
            y_pred,
            labels=labels
        ).tolist(),

        "per_class": classification_report(
            y_true,
            y_pred,
            labels=labels,
            target_names=class_names,
            output_dict=True,
            zero_division=0
        )
    }


# --------------------------------------------------
# 2. CONFUSION MATRIX PLOT
# --------------------------------------------------

def plot_confusion_matrix(
    cm,
    class_names,
    path,
    title="Confusion Matrix",
    normalize=False
):
    """
    Plot and save a confusion matrix.

    normalize=False: Display number of images.
    normalize=True: Display proportions.
    """

    cm = np.asarray(cm, dtype=float)

    if cm.ndim != 2 or cm.shape[0] != cm.shape[1]:
        raise ValueError("Confusion matrix must be square.")

    if len(class_names) != cm.shape[0]:
        raise ValueError("Number of class names must match matrix size.")

    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True)

        cm = np.divide(
            cm,
            row_sums,
            out=np.zeros_like(cm),
            where=row_sums != 0
        )

    fig, ax = plt.subplots(figsize=(10, 8))

    image = ax.imshow(cm, cmap="Blues")

    fig.colorbar(image, ax=ax)

    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))

    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)

    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(title)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):

            value = cm[i, j]

            text = f"{value:.2f}" if normalize else f"{value:.0f}"

            ax.text(
                j,
                i,
                text,
                ha="center",
                va="center",
                color="black",
                fontsize=8
            )

    fig.tight_layout()

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------
# 3. TRAINING AND VALIDATION LOSS CURVES
# --------------------------------------------------

def plot_training_curves(
    histories,
    path,
    title="Training and Validation Loss"
):
    """
    Plot training and validation loss.

    histories format:
    {
        "Baseline": [
            [{"train_loss": 1.2, "val_loss": 1.4}, ...],
            [{"train_loss": 1.1, "val_loss": 1.3}, ...]
        ]
    }

    Each list inside the model represents one seed.
    """

    fig, ax = plt.subplots(figsize=(9, 5))

    for model_name, runs in histories.items():

        for metric in ["train_loss", "val_loss"]:

            curves = [
                np.asarray(
                    [epoch[metric] for epoch in run if metric in epoch],
                    dtype=float
                )
                for run in runs
            ]

            curves = [curve for curve in curves if curve.size > 0]

            if not curves:
                continue

            min_length = min(len(curve) for curve in curves)

            values = np.stack(
                [curve[:min_length] for curve in curves]
            )

            mean_values = np.mean(values, axis=0)

            epochs = np.arange(1, min_length + 1)

            label = f"{model_name} - {metric}"

            ax.plot(
                epochs,
                mean_values,
                marker="o",
                label=label
            )

            if len(curves) > 1:
                std_values = np.std(values, axis=0, ddof=1)

                ax.fill_between(
                    epochs,
                    mean_values - std_values,
                    mean_values + std_values,
                    alpha=0.15
                )

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title(title)

    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------
# 4. GA AND RANDOM SEARCH CONVERGENCE
# --------------------------------------------------

def plot_convergence(
    curves,
    path,
    ylabel="Best Validation Macro-F1",
    title="Optimization Convergence"
):
    """
    Plot optimization progress.

    curves format:
    {
        "GA": [0.60, 0.68, 0.74, 0.80],
        "Random Search": [0.55, 0.63, 0.69, 0.72]
    }

    Values must be actual recorded validation scores.
    """

    fig, ax = plt.subplots(figsize=(8, 5))

    for method, values in curves.items():

        values = np.asarray(values, dtype=float)

        if values.size == 0:
            continue

        steps = np.arange(1, len(values) + 1)

        ax.plot(
            steps,
            values,
            marker="o",
            label=method
        )

    ax.set_xlabel("Generation / Evaluation")
    ax.set_ylabel(ylabel)
    ax.set_title(title)

    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------
# 5. MODEL PERFORMANCE COMPARISON
# --------------------------------------------------

def plot_metric_comparison(
    model_metrics,
    metric,
    path,
    title=None
):
    """
    Compare one metric across different models.

    model_metrics format:
    {
        "Baseline": {"accuracy": 0.80, "macro_f1": 0.78},
        "GA": {"accuracy": 0.85, "macro_f1": 0.83}
    }
    """

    if not model_metrics:
        raise ValueError("model_metrics cannot be empty.")

    model_names = list(model_metrics.keys())

    if any(metric not in values for values in model_metrics.values()):
        raise ValueError(f"Metric '{metric}' is missing from a model.")

    scores = [
        model_metrics[name][metric]
        for name in model_names
    ]

    fig, ax = plt.subplots(figsize=(7, 5))

    bars = ax.bar(model_names, scores)

    ax.set_ylabel(metric.replace("_", " ").title())
    ax.set_title(title or f"Model Comparison - {metric}")
    ax.set_ylim(0, 1)

    for bar, score in zip(bars, scores):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{score:.3f}",
            ha="center",
            va="bottom"
        )

    fig.tight_layout()

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)