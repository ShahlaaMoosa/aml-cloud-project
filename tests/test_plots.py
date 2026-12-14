import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.metrics import (
    plot_confusion_matrix,
    plot_training_curves,
    plot_convergence,
    plot_metric_comparison,
)


# Create a folder for test images
output_dir = Path("test_outputs")
output_dir.mkdir(exist_ok=True)


# 1. Test confusion matrix
cm = [
    [8, 1, 1],
    [0, 9, 1],
    [1, 0, 9]
]

class_names = ["Class A", "Class B", "Class C"]

plot_confusion_matrix(
    cm,
    class_names,
    output_dir / "confusion_matrix.png"
)


# 2. Test training curves
histories = {
    "Baseline": [
        [
            {"train_loss": 1.2, "val_loss": 1.4},
            {"train_loss": 0.9, "val_loss": 1.1},
            {"train_loss": 0.6, "val_loss": 0.8},
        ]
    ]
}

plot_training_curves(
    histories,
    output_dir / "training_curves.png"
)


# 3. Test GA and Random Search convergence
curves = {
    "GA": [0.60, 0.68, 0.74, 0.80],
    "Random Search": [0.55, 0.63, 0.69, 0.72]
}

plot_convergence(
    curves,
    output_dir / "convergence.png"
)


# 4. Test model comparison
model_metrics = {
    "Baseline": {"macro_f1": 0.75},
    "GA": {"macro_f1": 0.82}
}

plot_metric_comparison(
    model_metrics,
    "macro_f1",
    output_dir / "model_comparison.png"
)


print("All plotting tests passed!")
print("Images saved in:", output_dir.resolve())



# 5. Test confusion matrix with 11 CCSN classes

ccsn_classes = [
    "Ac", "As", "Cb", "Cc", "Ci", "Cs",
    "Ct", "Cu", "Ns", "Sc", "St"
]

cm_11 = np.eye(11, dtype=int) * 8

plot_confusion_matrix(
    cm_11,
    ccsn_classes,
    output_dir / "ccsn_11_classes.png",
    title="CCSN 11 Classes Confusion Matrix"
)

print("11-class confusion matrix test passed!")