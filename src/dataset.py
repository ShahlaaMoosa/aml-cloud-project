"""Data loading.   OWNER: P2.   Reads data/splits.json made by scripts/split_data.py.
splits.json format: {"classes": [...], "train": [[relative_path, label], ...], "val": [...], "test": [...]}
Use get_loaders(use_fake=True) to develop before the real split exists.
"""
import json
from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.datasets import FakeData

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


class CloudDataset(Dataset):
    def __init__(self, items, root, transform):
        self.items, self.root, self.transform = items, Path(root), transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        img = Image.open(self.root / path).convert("RGB")
        return self.transform(img), label


def train_transform(size, strength):
    """Augmentation ONLY for the training split. strength in [0,1] is a GA gene."""
    return transforms.Compose([
        transforms.RandomResizedCrop(size, scale=(1.0 - 0.6 * strength, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.4 * strength, contrast=0.4 * strength),
        transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


def eval_transform(size):
    return transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor(),
                               transforms.Normalize(MEAN, STD)])


def get_loaders(batch_size=32, aug_strength=0.5, image_size=224, use_fake=False, num_classes=11,
                splits_path="data/splits.json", data_root="data/images", num_workers=2):
    """Returns (train_loader, val_loader, test_loader, class_names)."""
    if use_fake:
        mk = lambda n: DataLoader(FakeData(n, (3, image_size, image_size), num_classes,
                                           transform=transforms.ToTensor()), batch_size=batch_size)
        return mk(64), mk(32), mk(32), [str(i) for i in range(num_classes)]
    sp = json.load(open(splits_path))
    ds = {k: CloudDataset(sp[k], data_root, train_transform(image_size, aug_strength) if k == "train"
                          else eval_transform(image_size)) for k in ("train", "val", "test")}
    return (DataLoader(ds["train"], batch_size=batch_size, shuffle=True, num_workers=num_workers),
            DataLoader(ds["val"], batch_size=batch_size, num_workers=num_workers),
            DataLoader(ds["test"], batch_size=batch_size, num_workers=num_workers), sp["classes"])
