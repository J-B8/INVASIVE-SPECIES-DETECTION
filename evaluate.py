"""Evaluate the saved classifier on the test set.

    python evaluate.py

Reuses the data loading, preprocessing and model builder from train_invasive.py,
so the result matches training and the app (224x224 resize, no center crop).

Produces in outputs/:
  classification_report.csv, confusion_matrix.png,
  confusion_matrix_normalized.png, metrics.json
"""
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader

import config
from train_invasive import (KEEP, NUM_WORKERS, OTHER_NAME, USE_OTHER_NATIVE,
                            FishDS, build_model, collect_samples, eval_tf)
from utils import get_device, save_json


def plot_matrix(data, class_names, title, path, fmt):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(class_names)
    fig, ax = plt.subplots(figsize=(11, 9.5), dpi=200)
    im = ax.imshow(data, cmap="Blues", vmin=0, vmax=1.0 if fmt != "d" else None)
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=10)
    ax.set_yticklabels(class_names, fontsize=10)
    ax.set_xlabel("Predicted species", fontsize=12)
    ax.set_ylabel("True species", fontsize=12)
    ax.set_title(title, fontsize=14, pad=14)
    thr = data.max() / 2
    for i in range(n):
        for j in range(n):
            v = data[i, j]
            if (fmt == "d" and v == 0) or (fmt != "d" and v < 0.005):
                continue
            ax.text(j, i, format(v, fmt), ha="center", va="center", fontsize=9,
                    color="white" if v > thr else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    device = get_device()
    ckpt = torch.load(config.MODEL_PATH, map_location=device, weights_only=True)
    class_names = ckpt["class_names"]

    expected = KEEP + ([OTHER_NAME] if USE_OTHER_NATIVE else [])
    if class_names != expected:
        raise SystemExit("Checkpoint classes differ from KEEP in train_invasive.py:\n"
                         f"  checkpoint: {class_names}\n  expected:   {expected}")

    test_samples = collect_samples("test")
    if not test_samples:
        raise SystemExit("No test images found in FishImgDataset/test/.")
    test_loader = DataLoader(FishDS(test_samples, eval_tf), batch_size=16,
                             num_workers=NUM_WORKERS)

    model = build_model(len(class_names))
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()

    y_true, y_pred, topk_hits = [], [], 0
    k = min(3, len(class_names))
    with torch.no_grad():
        for x, y in test_loader:
            out = model(x.to(device)).cpu()
            y_pred.extend(out.argmax(1).tolist())
            y_true.extend(y.tolist())
            topk_hits += (out.topk(k, dim=1).indices == y.unsqueeze(1)).any(1).sum().item()
    y_true, y_pred = np.array(y_true), np.array(y_pred)

    acc = float((y_true == y_pred).mean())
    topk = topk_hits / len(y_true)
    print(f"Test accuracy: {acc:.4f} | top-{k} accuracy: {topk:.4f}")

    report = classification_report(y_true, y_pred, labels=range(len(class_names)),
                                   target_names=class_names, output_dict=True,
                                   zero_division=0)
    pd.DataFrame(report).T.to_csv(config.OUTPUT_DIR / "classification_report.csv")
    print(classification_report(y_true, y_pred, labels=range(len(class_names)),
                                target_names=class_names, zero_division=0))

    save_json({
        "model": ckpt["model_name"],
        "model_mtime": config.MODEL_PATH.stat().st_mtime,
        "test_accuracy": acc,
        f"top{k}_accuracy": topk,
        "macro_precision": float(report["macro avg"]["precision"]),
        "macro_recall": float(report["macro avg"]["recall"]),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "per_class": {c: report[c] for c in class_names},
    }, config.OUTPUT_DIR / "metrics.json")

    cm = confusion_matrix(y_true, y_pred, labels=range(len(class_names)))
    cm_norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    plot_matrix(cm, class_names, f"Confusion matrix (test set, counts) - accuracy {acc:.2%}",
                config.OUTPUT_DIR / "confusion_matrix.png", "d")
    plot_matrix(cm_norm, class_names, "Normalized confusion matrix (row = true class)",
                config.OUTPUT_DIR / "confusion_matrix_normalized.png", ".2f")
    print(f"Saved reports to {config.OUTPUT_DIR}")


if __name__ == "__main__":
    main()