"""Evaluate the best saved model on the test set.

Produces in outputs/:
  classification_report.csv, confusion_matrix.png, metrics.json
Reports both 31-class (species) metrics and a binary invasive-vs-not view.
"""
import numpy as np
import torch
from sklearn.metrics import (classification_report, confusion_matrix,
                             precision_recall_fscore_support)

import config
from dataset import get_dataloaders
from model import build_model
from utils import get_device, is_invasive, save_json


def main():
    device = get_device()
    ckpt = torch.load(config.MODEL_PATH, map_location=device, weights_only=True)
    class_names = ckpt["class_names"]

    _, _, test_loader, test_classes, _ = get_dataloaders()
    if test_loader is None:
        raise SystemExit("No test set found in data/test/.")
    if test_classes != class_names:
        raise SystemExit("Test classes differ from the classes the model was trained on.")

    model = build_model(ckpt["model_name"], len(class_names), pretrained=False)
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()

    y_true, y_pred, top3_hits = [], [], 0
    with torch.no_grad():
        for x, y in test_loader:
            out = model(x.to(device)).cpu()
            y_pred.extend(out.argmax(1).tolist())
            y_true.extend(y.tolist())
            k = min(3, out.size(1))
            top3_hits += (out.topk(k, dim=1).indices == y.unsqueeze(1)).any(1).sum().item()
    y_true, y_pred = np.array(y_true), np.array(y_pred)

    acc = float((y_true == y_pred).mean())
    top3 = top3_hits / len(y_true)
    print(f"Test accuracy: {acc:.4f} | top-3 accuracy: {top3:.4f}")

    report = classification_report(y_true, y_pred, target_names=class_names,
                                   output_dict=True, zero_division=0)
    import pandas as pd
    pd.DataFrame(report).T.to_csv(config.OUTPUT_DIR / "classification_report.csv")
    print(classification_report(y_true, y_pred, target_names=class_names, zero_division=0))

    # ---- binary invasive vs. not-invasive view
    inv_lookup = np.array([is_invasive(n) for n in class_names])
    t_inv, p_inv = inv_lookup[y_true], inv_lookup[y_pred]
    prec, rec, f1, _ = precision_recall_fscore_support(
        t_inv, p_inv, average="binary", zero_division=0)
    print(f"Invasive detection -> precision {prec:.3f} | recall {rec:.3f} | F1 {f1:.3f}")

    save_json({
        "model": ckpt["model_name"],
         "model_mtime": config.MODEL_PATH.stat().st_mtime,
        "test_accuracy": acc,
        "top3_accuracy": top3,
        "macro_f1": report["macro avg"]["f1-score"],
        "invasive_precision": float(prec),
        "invasive_recall": float(rec),
        "invasive_f1": float(f1),
        "invasive_classes": [n for n, f in zip(class_names, inv_lookup) if f],
    }, config.OUTPUT_DIR / "metrics.json")

    # ---- confusion matrix
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cm = confusion_matrix(y_true, y_pred, labels=range(len(class_names)))
    cm_norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(14, 12))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=90, fontsize=7)
    ax.set_yticklabels(class_names, fontsize=7)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title("Normalized confusion matrix")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(config.OUTPUT_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)
    print(f"Saved reports to {config.OUTPUT_DIR}")


if __name__ == "__main__":
    main()
