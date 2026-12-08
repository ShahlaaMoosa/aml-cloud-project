"""THE SHARED TRAINING FUNCTION. OWNER: P2.
Baseline, GA and random search ALL call train_and_eval, so all methods are trained and scored identically.
INTERFACE (do not change without telling P3, P4, P5):
    train_and_eval(config, seed, epochs, eval_split, use_fake) -> dict with
    val_macro_f1 | test_macro_f1 (whichever split was evaluated), accuracy, macro_f1, train_time, params,
    inference_ms_per_image, metrics (full dict), history (per-epoch losses)
Rules: training uses the TRAIN split only. The GA/random search must use eval_split="val".
       eval_split="test" is used ONCE at the very end (scripts/run_final.py).
"""
import time
import numpy as np
import torch
import torch.nn as nn
from torchvision import models
from .dataset import get_loaders
from .metrics import compute_metrics

BLOCKS = ["layer1", "layer2", "layer3", "layer4"]


def set_seed(seed):
    import random
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(config, num_classes):
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Sequential(nn.Dropout(config["dropout"]), nn.Linear(model.fc.in_features, num_classes))
    n = int(config["trainable_blocks"])
    trainable = tuple(BLOCKS[-n:]) + ("fc",)
    for name, p in model.named_parameters():
        p.requires_grad = name.startswith(trainable)
    return model


def _run_eval(model, loader, device, criterion):
    model.eval(); preds, ys, loss_sum, n = [], [], 0.0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss_sum += criterion(out, y).item() * len(y); n += len(y)
            preds += out.argmax(1).cpu().tolist(); ys += y.cpu().tolist()
    return ys, preds, loss_sum / max(n, 1)


def train_and_eval(config, seed=0, epochs=6, eval_split="val", use_fake=False, num_classes=11,
                   image_size=224, **loader_kwargs):
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_l, val_l, test_l, classes = get_loaders(int(config["batch_size"]), config["aug_strength"],
                                                  image_size, use_fake, num_classes, **loader_kwargs)
    eval_l = val_l if eval_split == "val" else test_l
    model = build_model(config, len(classes)).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    if config["optimizer"] == "adam":
        opt = torch.optim.Adam(params, lr=config["lr"], weight_decay=config["weight_decay"])
    else:
        opt = torch.optim.SGD(params, lr=config["lr"], momentum=0.9, weight_decay=config["weight_decay"])
    criterion = nn.CrossEntropyLoss()

    t0, history = time.time(), []
    for ep in range(epochs):
        model.train(); loss_sum, n = 0.0, 0
        for x, y in train_l:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(); loss = criterion(model(x), y); loss.backward(); opt.step()
            loss_sum += loss.item() * len(y); n += len(y)
        _, _, vloss = _run_eval(model, val_l, device, criterion)
        history.append({"epoch": ep, "train_loss": loss_sum / n, "val_loss": vloss})
    train_time = time.time() - t0

    t1 = time.time()
    ys, preds, _ = _run_eval(model, eval_l, device, criterion)
    inf_ms = (time.time() - t1) / max(len(ys), 1) * 1000
    m = compute_metrics(ys, preds, classes)
    return {f"{eval_split}_macro_f1": m["macro_f1"], "accuracy": m["accuracy"], "macro_f1": m["macro_f1"],
            "train_time": train_time, "params": sum(p.numel() for p in model.parameters()),
            "trainable_params": sum(p.numel() for p in params), "inference_ms_per_image": inf_ms,
            "metrics": m, "history": history, "class_names": classes}
