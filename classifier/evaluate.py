"""Evaluate the saved fish classifier on the test set.

Run from the repo root:
    python classifier/evaluate.py [dataset_dir]

dataset_dir must contain a test/ folder. If omitted, FishImgDataset_clean/ is used when it exists,
otherwise config.TEST_DIR (the original dataset, which has duplicate photos across splits).

Loads models/fish_classifier.pth and writes to outputs/:
    metrics.json, classification_report.csv, confusion_matrix.png, confusion_matrix_normalized.png
"""
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             ConfusionMatrixDisplay, precision_recall_fscore_support)
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

# Ensure project root is on sys.path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config

def is_valid(path):
    try:
        Image.open(path).verify()
        return True
    except Exception:
        return False

def build_model(n_classes: int):
    # Same layout as train_classifier.py: EfficientNet-B0 with a new final layer.
    m = models.efficientnet_b0(weights=None)
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, n_classes)
    return m

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    if not config.MODEL_PATH.exists():
        raise SystemExit(f"Model file not found: {config.MODEL_PATH}")

    ckpt = torch.load(config.MODEL_PATH, map_location=device, weights_only=True)
    classes = ckpt.get("classes") or ckpt.get("class_names")
    if not classes:
        raise SystemExit("Checkpoint does not contain 'classes' or 'class_names'.")

    state_dict = ckpt.get("model") or ckpt.get("model_state")
    img_size = ckpt.get("img_size", config.IMG_SIZE)

    model = build_model(len(classes))
    model.load_state_dict(state_dict)
    model.to(device).eval()

    norm = transforms.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD)
    eval_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        norm
    ])

    # Which test set? Command-line path > clean dataset > original dataset.
    if len(sys.argv) > 1:
        test_dir = Path(sys.argv[1]).resolve() / "test"
    elif (ROOT / "FishImgDataset_clean" / "test").exists():
        test_dir = ROOT / "FishImgDataset_clean" / "test"
    else:
        test_dir = config.TEST_DIR
        print("WARNING: using the original dataset, which has duplicate photos across splits.")
    if not test_dir.exists():
        raise SystemExit(f"Test directory not found: {test_dir}")
    print(f"Test set: {test_dir}")

    test_ds = datasets.ImageFolder(str(test_dir), transform=eval_tf, is_valid_file=is_valid)
    if len(test_ds) == 0:
        raise SystemExit(f"No test images found in {test_dir}")
    # The model's output index must mean the same species as the folder index.
    if test_ds.classes != list(classes):
        raise SystemExit("Class folders in the test set do not match the model's classes "
                         "(different species or a different order).")

    workers = 0 if os.name == "nt" else 2
    loader = DataLoader(test_ds, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=workers)

    y_true, y_pred, top3_hits = [], [], 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            y_pred.extend(out.argmax(1).cpu().tolist())
            y_true.extend(y.cpu().tolist())
            k = min(3, len(classes))
            top3_hits += (out.topk(k, dim=1).indices == y.unsqueeze(1)).any(1).sum().item()

    y = np.array(y_true)
    p = np.array(y_pred)
    acc = accuracy_score(y, p)
    top3 = top3_hits / len(y)

    mp, mr, mf1, _ = precision_recall_fscore_support(y, p, average="macro", zero_division=0)
    is_inv = np.array([c in config.INVASIVE_SPECIES for c in classes])
    print(f"Invasive classes found in the model: {is_inv.sum()} of {len(classes)}")   # should be 14
    ip, ir, if1, _ = precision_recall_fscore_support(is_inv[y], is_inv[p], average="binary", zero_division=0)

    print(f"Test Accuracy:  {acc:.4f}")
    print(f"Top-3 Accuracy: {top3:.4f}")
    print(f"Macro F1:       {mf1:.4f}")
    print(f"Invasive F1:    {if1:.4f}")

    # Training details (best val accuracy, epochs, minutes) are not in the checkpoint,
    # so keep them from the metrics.json written by train_classifier.py instead of erasing them.
    OUT_DIR = ROOT / "classifier" / "outputs"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    metrics_path = OUT_DIR / "metrics.json"
    old = json.load(open(metrics_path, encoding="utf-8")) if metrics_path.exists() else {}

    metrics = dict(
        test_accuracy=acc,
        top3_accuracy=top3,
        macro_precision=mp,
        macro_recall=mr,
        macro_f1=mf1,
        invasive_precision=ip,
        invasive_recall=ir,
        invasive_f1=if1,
        best_val_accuracy=old.get("best_val_accuracy", ckpt.get("val_acc")),
        epochs_run=old.get("epochs_run", ckpt.get("epochs_run")),
        train_minutes=old.get("train_minutes", ckpt.get("train_minutes")),
        num_classes=len(classes),
        test_images=len(y)
    )

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    pd.DataFrame(
        classification_report(y, p, target_names=classes, output_dict=True, zero_division=0)
    ).T.to_csv(OUT_DIR / "classification_report.csv")

    for name, mode in [("confusion_matrix", None), ("confusion_matrix_normalized", "true")]:
        fig, ax = plt.subplots(figsize=(14, 12))
        ConfusionMatrixDisplay.from_predictions(
            y, p, display_labels=classes, normalize=mode, ax=ax,
            xticks_rotation=90, colorbar=False, include_values=False
        )
        plt.tight_layout()
        plt.savefig(OUT_DIR / f"{name}.png", dpi=150)
        plt.close()

    cm = confusion_matrix(y, p)
    np.fill_diagonal(cm, 0)                                   # most common mistakes
    print("\nMost confused species:")
    for i, j in zip(*np.unravel_index(np.argsort(cm, axis=None)[::-1][:5], cm.shape)):
        print(f"  {classes[i]} -> predicted as {classes[j]}: {cm[i, j]} images")

    print(f"\nSaved evaluation outputs to {OUT_DIR}")

if __name__ == "__main__":
    main()
