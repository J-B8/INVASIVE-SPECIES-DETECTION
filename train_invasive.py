"""
train_invasive.py - one-file trainer for the invasive fish classifier.

Put this in the project root (next to FishImgDataset/) and run:
    python train_invasive.py

Expects: FishImgDataset/{train,val,test}/<class folders>
Only the 14 invasive classes below are used (other folders are ignored,
unless USE_OTHER_NATIVE = True, which adds an "other_native" class).

Outputs (in ./models and ./outputs):
    models/fish_classifier.pth   checkpoint (state dict + class names)
    models/class_names.json
    outputs/metrics.json         test metrics
    outputs/history.json         per-epoch train/val curves
"""
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms as T

# ----------------------------- CONFIG ---------------------------------
try:
    ROOT = Path(__file__).resolve().parent
except NameError:  # running inside a notebook cell
    ROOT = Path.cwd()
DATA_DIR = ROOT / "FishImgDataset"
MODELS_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"

KEEP = [
    "Big Head Carp", "Catfish", "Gold Fish", "Gourami", "Grass Carp",
    "Indian Carp", "Jaguar Gapote", "Janitor Fish", "Knifefish",
    "Mosquito Fish", "Pangasius", "Silver Barb", "Silver Carp", "Tilapia",
]

# Optional: add a class made from the other (native) species so native fish
# are not forced into an invasive label. Set True to enable.
USE_OTHER_NATIVE = False
OTHER_NAME = "other_native"
OTHER_CAP = {"train": 1200, "val": 150, "test": 150}  # max images per split

IMG_SIZE = 224
BATCH_SIZE = 16
HEAD_EPOCHS = 5
FINETUNE_EPOCHS = 20
HEAD_LR = 1e-3
FINETUNE_LR = 1e-4
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.1
PATIENCE = 6
USE_CLASS_WEIGHTS = True
SEED = 42
NUM_WORKERS = 0 if os.name == "nt" else 2  # Windows dataloader workers are flaky
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
# ----------------------------------------------------------------------

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

# Data Augmentation
train_tf = T.Compose([
    T.RandomResizedCrop(IMG_SIZE, scale=(0.5, 1.0), ratio=(0.75, 1.33)),
    T.RandomHorizontalFlip(),
    T.RandomVerticalFlip(p=0.1),
    T.RandomRotation(25),
    T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1),
    T.RandomApply([T.GaussianBlur(5, sigma=(0.1, 2.0))], p=0.2),
    T.RandomPerspective(distortion_scale=0.2, p=0.3),
    T.ToTensor(),
    T.Normalize(MEAN, STD),
    T.RandomErasing(p=0.25, scale=(0.02, 0.15)),
])
eval_tf = T.Compose([
    T.Resize(int(IMG_SIZE * 1.14)),
    T.CenterCrop(IMG_SIZE),
    T.ToTensor(),
    T.Normalize(MEAN, STD),
])


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def list_images(folder):
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in EXTS)


def collect_samples(split):
    """Return [(path, label_idx)] for one split."""
    samples = []
    for idx, cls in enumerate(KEEP):
        folder = DATA_DIR / split / cls
        if not folder.is_dir():
            raise FileNotFoundError(f"Missing folder: {folder}")
        samples += [(p, idx) for p in list_images(folder)]

    if USE_OTHER_NATIVE:
        others = []
        for d in sorted((DATA_DIR / split).iterdir()):
            if d.is_dir() and d.name not in KEEP and d.name.lower() != "not_fish":
                others += list_images(d)
        rng = random.Random(SEED)
        rng.shuffle(others)
        others = others[:OTHER_CAP[split]]
        samples += [(p, len(KEEP)) for p in others]
    return samples


class FishDS(Dataset):
    def __init__(self, samples, tf):
        self.samples, self.tf = samples, tf

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, label = self.samples[i]
        img = Image.open(path).convert("RGB")
        return self.tf(img), label


def build_model(n_classes):
    m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
    in_f = m.classifier[1].in_features
    m.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(in_f, n_classes))
    return m


def set_backbone_trainable(model, trainable):
    for p in model.features.parameters():
        p.requires_grad = trainable


def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None, use_amp=False):
    train = optimizer is not None
    model.train(train)
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", enabled=use_amp):
                out = model(x)
                loss = criterion(out, y)
            if train:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            total_loss += loss.item() * x.size(0)
            correct += (out.argmax(1) == y).sum().item()
            n += x.size(0)
    return total_loss / n, correct / n


@torch.no_grad()
def predict_all(model, loader, device):
    model.eval()
    probs, labels = [], []
    for x, y in loader:
        out = model(x.to(device))
        probs.append(torch.softmax(out, 1).cpu())
        labels.append(y)
    return torch.cat(probs).numpy(), torch.cat(labels).numpy()


def main():
    seed_everything(SEED)
    MODELS_DIR.mkdir(exist_ok=True)
    OUTPUT_DIR.mkdir(exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(f"Device: {device}")

    class_names = KEEP + ([OTHER_NAME] if USE_OTHER_NATIVE else [])
    n_classes = len(class_names)

    train_s, val_s, test_s = (collect_samples(s) for s in ("train", "val", "test"))
    print(f"Classes: {n_classes} | train {len(train_s)} | val {len(val_s)} | test {len(test_s)}")

    counts = np.bincount([l for _, l in train_s], minlength=n_classes)
    for name, c in zip(class_names, counts):
        print(f"  {name:<16} {c} train images")

    train_dl = DataLoader(FishDS(train_s, train_tf), BATCH_SIZE, shuffle=True,
                          num_workers=NUM_WORKERS, pin_memory=use_amp)
    val_dl = DataLoader(FishDS(val_s, eval_tf), BATCH_SIZE, num_workers=NUM_WORKERS)
    test_dl = DataLoader(FishDS(test_s, eval_tf), BATCH_SIZE, num_workers=NUM_WORKERS)

    model = build_model(n_classes).to(device)

    if USE_CLASS_WEIGHTS:
        w = counts.sum() / (n_classes * np.maximum(counts, 1))
        weight = torch.tensor(w, dtype=torch.float32, device=device)
    else:
        weight = None
    criterion = nn.CrossEntropyLoss(weight=weight, label_smoothing=LABEL_SMOOTHING)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history, best_acc, bad_epochs = [], 0.0, 0
    best_path = MODELS_DIR / "fish_classifier.pth"

    def save_best():
        torch.save({
            "model_state": model.state_dict(),
            "class_names": class_names,
            "model_name": "efficientnet_b0",
            "img_size": IMG_SIZE,
        }, best_path)

    # ---------------- Phase 1: train the head only ----------------
    print("\n=== Phase 1: head only ===")
    set_backbone_trainable(model, False)
    opt = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                            lr=HEAD_LR, weight_decay=WEIGHT_DECAY)
    for ep in range(1, HEAD_EPOCHS + 1):
        t0 = time.time()
        tl, ta = run_epoch(model, train_dl, criterion, device, opt, scaler, use_amp)
        vl, va = run_epoch(model, val_dl, criterion, device, use_amp=use_amp)
        history.append({"phase": 1, "epoch": ep, "train_loss": tl, "train_acc": ta,
                        "val_loss": vl, "val_acc": va})
        print(f"[H {ep}/{HEAD_EPOCHS}] train {tl:.3f}/{ta:.3f}  val {vl:.3f}/{va:.3f}  "
              f"({time.time()-t0:.0f}s)")
        if va > best_acc:
            best_acc = va
            save_best()

    # ---------------- Phase 2: fine-tune everything ----------------
    print("\n=== Phase 2: fine-tune all layers ===")
    set_backbone_trainable(model, True)
    opt = torch.optim.AdamW(model.parameters(), lr=FINETUNE_LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=FINETUNE_EPOCHS)
    for ep in range(1, FINETUNE_EPOCHS + 1):
        t0 = time.time()
        tl, ta = run_epoch(model, train_dl, criterion, device, opt, scaler, use_amp)
        vl, va = run_epoch(model, val_dl, criterion, device, use_amp=use_amp)
        sched.step()
        history.append({"phase": 2, "epoch": ep, "train_loss": tl, "train_acc": ta,
                        "val_loss": vl, "val_acc": va})
        print(f"[F {ep}/{FINETUNE_EPOCHS}] train {tl:.3f}/{ta:.3f}  val {vl:.3f}/{va:.3f}  "
              f"({time.time()-t0:.0f}s)")
        if va > best_acc:
            best_acc, bad_epochs = va, 0
            save_best()
            print("   saved new best")
        else:
            bad_epochs += 1
            if bad_epochs >= PATIENCE:
                print(f"Early stopping (no val improvement for {PATIENCE} epochs)")
                break

    # ---------------- Final test evaluation ----------------
    print("\n=== Test evaluation (best checkpoint) ===")
    ckpt = torch.load(best_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    probs, labels = predict_all(model, test_dl, device)
    preds = probs.argmax(1)

    top1 = float((preds == labels).mean())
    k = min(3, n_classes)
    topk = float(np.mean([labels[i] in np.argsort(probs[i])[-k:] for i in range(len(labels))]))
    report = classification_report(labels, preds, target_names=class_names,
                                   output_dict=True, zero_division=0)
    print(classification_report(labels, preds, target_names=class_names, zero_division=0))
    print("Confusion matrix (rows = true, cols = predicted):")
    print(confusion_matrix(labels, preds))

    metrics = {
        "test_accuracy": top1,
        f"top{k}_accuracy": topk,
        "best_val_accuracy": best_acc,
        "macro_precision": report["macro avg"]["precision"],
        "macro_recall": report["macro avg"]["recall"],
        "macro_f1": report["macro avg"]["f1-score"],
        "per_class": {c: report[c] for c in class_names},
    }
    (OUTPUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (OUTPUT_DIR / "history.json").write_text(json.dumps(history, indent=2))
    (MODELS_DIR / "class_names.json").write_text(json.dumps(class_names, indent=2))
    print(f"\nTest acc {top1:.4f} | top-{k} {topk:.4f} | macro F1 {metrics['macro_f1']:.4f}")
    print(f"Saved: {best_path}")


if __name__ == "__main__":
    main()