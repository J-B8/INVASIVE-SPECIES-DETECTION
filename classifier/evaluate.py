"""Evaluate the saved fish classifier on the test set.

Run:
    python classifier/evaluate.py

Loads models/fish_classifier.pth and evaluates on FishImgDataset/test/.
Produces:
    outputs/metrics.json
    outputs/classification_report.csv
    outputs/confusion_matrix.png
    outputs/confusion_matrix_normalized.png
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
    m = models.efficientnet_b0(weights=None)
    in_f = m.classifier[1].in_features
    m.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(in_f, n_classes))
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

    test_dir = config.TEST_DIR
    if not test_dir.exists():
        raise SystemExit(f"Test directory not found: {test_dir}")

    test_ds = datasets.ImageFolder(str(test_dir), transform=eval_tf, is_valid_file=is_valid)
    if len(test_ds) == 0:
        raise SystemExit(f"No test images found in {test_dir}")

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
    ip, ir, if1, _ = precision_recall_fscore_support(is_inv[y], is_inv[p], average="binary", zero_division=0)

    print(f"Test Accuracy:  {acc:.4f}")
    print(f"Top-3 Accuracy: {top3:.4f}")
    print(f"Macro F1:       {mf1:.4f}")
    print(f"Invasive F1:    {if1:.4f}")

    metrics = dict(
        test_accuracy=acc,
        top3_accuracy=top3,
        macro_precision=mp,
        macro_recall=mr,
        macro_f1=mf1,
        invasive_precision=ip,
        invasive_recall=ir,
        invasive_f1=if1,
        best_val_accuracy=ckpt.get("val_acc", acc),
        epochs_run=ckpt.get("epochs_run", None),
        train_minutes=ckpt.get("train_minutes", None),
        num_classes=len(classes),
        test_images=len(y)
    )

    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.OUTPUT_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    pd.DataFrame(
        classification_report(y, p, target_names=classes, output_dict=True, zero_division=0)
    ).T.to_csv(config.OUTPUT_DIR / "classification_report.csv")

    for name, mode in [("confusion_matrix", None), ("confusion_matrix_normalized", "true")]:
        fig, ax = plt.subplots(figsize=(14, 12))
        ConfusionMatrixDisplay.from_predictions(
            y, p, display_labels=classes, normalize=mode, ax=ax,
            xticks_rotation=90, colorbar=False, include_values=False
        )
        plt.tight_layout()
        plt.savefig(config.OUTPUT_DIR / f"{name}.png", dpi=150)
        plt.close()

    print(f"\nSaved evaluation outputs to {config.OUTPUT_DIR}")

if __name__ == "__main__":
    main()
