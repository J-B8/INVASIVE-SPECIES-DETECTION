"""Freshwater fish classifier: EfficientNet-B0 transfer learning + full evaluation.
Run from the repo root:  python classifier/train_classifier.py [path/to/FishImgDataset]
"""
import os, sys, json, time, torch, torch.nn as nn, numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             ConfusionMatrixDisplay, precision_recall_fscore_support)

# ---------------- 1. SETTINGS ----------------
ROOT = Path(globals().get("__file__", "train_classifier.py")).resolve().parent   # folder of this script
if ROOT.name == "classifier": ROOT = ROOT.parent                    # in the repo, the root is one level up
DATA = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else (ROOT / "FishImgDataset_clean" if (ROOT / "FishImgDataset_clean").exists() else ROOT / "FishImgDataset")
IMG, BATCH, EPOCHS, LR, PATIENCE = 224, 32, 25, 3e-4, 5
WORKERS = 0 if os.name == "nt" else 2                               # Windows needs 0
INVASIVE = {"Big Head Carp", "Catfish", "Gold Fish", "Gourami", "Grass Carp", "Indian Carp",
            "Jaguar Gapote", "Janitor Fish", "Knifefish", "Mosquito Fish", "Pangasius",
            "Silver Barb", "Silver Carp", "Tilapia"}
device = "cuda" if torch.cuda.is_available() else "cpu"

OUT_DIR = ROOT / "classifier" / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR = ROOT / "classifier" / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
ROOT_MODELS_DIR = ROOT / "models"
ROOT_MODELS_DIR.mkdir(parents=True, exist_ok=True)

# ---------------- 2. DATA + PREPROCESSING ----------------
def is_valid(path):                           # cleaning: skip corrupted / unreadable images
    try:
        Image.open(path).verify()
        return True
    except Exception:
        return False

norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])   # ImageNet mean/std
train_tf = transforms.Compose([                # augmentation: training images only
    transforms.RandomResizedCrop(IMG, scale=(0.6, 1.0)), transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15), transforms.ColorJitter(0.3, 0.3, 0.3),
    transforms.ToTensor(), norm])
eval_tf = transforms.Compose([transforms.Resize((IMG, IMG)), transforms.ToTensor(), norm])

sets = {s: datasets.ImageFolder(f"{DATA}/{s}", train_tf if s == "train" else eval_tf,
                                is_valid_file=is_valid) for s in ["train", "val", "test"]}
loaders = {s: DataLoader(d, BATCH, shuffle=(s == "train"), num_workers=WORKERS) for s, d in sets.items()}
classes = sets["train"].classes                # label encoding: folder name -> class index
assert INVASIVE <= set(classes), f"Not in dataset: {INVASIVE - set(classes)}"
for md in (MODELS_DIR, ROOT_MODELS_DIR):
    json.dump(classes, open(md / "class_names.json", "w"), indent=2)

# dataset statistics (for the Dataset Presentation part of the demo)
summary = pd.DataFrame({s: np.bincount(d.targets, minlength=len(classes)) for s, d in sets.items()}, index=classes)
summary["total"] = summary.sum(axis=1)
summary.to_csv(OUT_DIR / "dataset_summary.csv")
print(f"{len(classes)} classes | images: " + ", ".join(f"{s}={len(d)}" for s, d in sets.items()))
print(summary.to_string())                    # images per species in each split
summary.drop(columns="total").plot.bar(stacked=True, figsize=(14, 5), title="Images per species")
plt.tight_layout(); plt.savefig(OUT_DIR / "class_distribution.png", dpi=150); plt.close()

fig, axes = plt.subplots(3, 6, figsize=(14, 7))   # sample images
for ax, i in zip(axes.flat, np.random.choice(len(sets["train"]), 18, replace=False)):
    path, label = sets["train"].samples[i]
    ax.imshow(Image.open(path)); ax.set_title(classes[label], fontsize=8); ax.axis("off")
plt.tight_layout(); plt.savefig(OUT_DIR / "sample_images.png", dpi=150); plt.close()

# ---------------- 3. MODEL ----------------
model = models.efficientnet_b0(weights="DEFAULT")                      # pretrained on ImageNet
model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(classes))   # new species head
model.to(device)
counts = summary["train"].values
weights = torch.tensor(counts.sum() / (len(classes) * counts), dtype=torch.float).to(device)  # handle imbalance
loss_fn = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.1)
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)

def run(split, train=False):
    """One pass over a split. Returns loss, accuracy, top-3 accuracy, true labels, predictions."""
    model.train(train)
    loss_sum, top3, true, pred = 0, 0, [], []
    with torch.set_grad_enabled(train):
        for x, y in loaders[split]:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = loss_fn(out, y)
            if train:
                opt.zero_grad(); loss.backward(); opt.step()
            loss_sum += loss.item() * len(y)
            top3 += (out.topk(3).indices == y[:, None]).any(1).sum().item()
            true += y.tolist(); pred += out.argmax(1).tolist()
    n = len(true)
    return loss_sum / n, accuracy_score(true, pred), top3 / n, true, pred

# ---------------- 4. TRAINING ----------------
history, best, wait, start = [], 0, 0, time.time()
for ep in range(1, EPOCHS + 1):
    tl, ta, *_ = run("train", train=True)
    vl, va, *_ = run("val")
    sched.step()
    history.append(dict(epoch=ep, train_loss=tl, train_acc=ta, val_loss=vl, val_acc=va))
    print(f"Epoch {ep:2d} | train loss {tl:.3f} acc {ta:.3f} | val loss {vl:.3f} acc {va:.3f}")
    if va > best:                              # keep the best model, stop if no improvement
        best, wait = va, 0
        ckpt_data = {"model": model.state_dict(), "classes": classes,
                     "model_name": "efficientnet_b0", "img_size": IMG}
        for md in (MODELS_DIR, ROOT_MODELS_DIR):
            torch.save(ckpt_data, md / "fish_classifier.pth")
    else:
        wait += 1
        if wait >= PATIENCE:
            print("Early stopping"); break
train_minutes = (time.time() - start) / 60
json.dump(history, open(OUT_DIR / "history.json", "w"), indent=2)

h = pd.DataFrame(history)                      # training curves
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
h.plot(x="epoch", y=["train_loss", "val_loss"], ax=ax[0], title="Loss")
h.plot(x="epoch", y=["train_acc", "val_acc"], ax=ax[1], title="Accuracy")
plt.tight_layout(); plt.savefig(OUT_DIR / "training_curves.png", dpi=150); plt.close()

# ---------------- 5. EVALUATION ON THE TEST SET ----------------
model.load_state_dict(torch.load(MODELS_DIR / "fish_classifier.pth", map_location=device)["model"])
_, acc, top3, y, p = run("test")
mp, mr, mf1, _ = precision_recall_fscore_support(y, p, average="macro", zero_division=0)

is_inv = np.array([c in INVASIVE for c in classes])          # invasive vs non-invasive view
ip, ir, if1, _ = precision_recall_fscore_support(is_inv[y], is_inv[p], average="binary", zero_division=0)

metrics = dict(test_accuracy=acc, top3_accuracy=top3, macro_precision=mp, macro_recall=mr, macro_f1=mf1,
               invasive_precision=ip, invasive_recall=ir, invasive_f1=if1,
               best_val_accuracy=best, epochs_run=len(history), train_minutes=round(train_minutes, 1),
               num_classes=len(classes), test_images=len(y))
json.dump(metrics, open(OUT_DIR / "metrics.json", "w"), indent=2)
pd.DataFrame(classification_report(y, p, target_names=classes, output_dict=True, zero_division=0)
             ).T.to_csv(OUT_DIR / "classification_report.csv")

for name, mode in [("confusion_matrix", None), ("confusion_matrix_normalized", "true")]:
    fig, ax = plt.subplots(figsize=(14, 12))
    ConfusionMatrixDisplay.from_predictions(y, p, display_labels=classes, normalize=mode, ax=ax,
                                            xticks_rotation=90, colorbar=False, include_values=False)
    plt.tight_layout(); plt.savefig(OUT_DIR / f"{name}.png", dpi=150); plt.close()

cm = confusion_matrix(y, p); np.fill_diagonal(cm, 0)         # most common mistakes
print("\nMost confused species:")
for i, j in zip(*np.unravel_index(np.argsort(cm, axis=None)[::-1][:5], cm.shape)):
    print(f"  {classes[i]} -> predicted as {classes[j]}: {cm[i, j]} images")
print("\n" + json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in metrics.items()}, indent=2))