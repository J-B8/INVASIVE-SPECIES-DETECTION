"""Train the fish classifier (two-phase transfer learning).

Phase 1: freeze backbone, train the new head.
Phase 2: unfreeze everything, fine-tune with a lower learning rate.

Usage:
    python train_model.py
    python train_model.py --model resnet50 --epochs-finetune 30 --batch-size 16
"""
import argparse
import time

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

import config
from dataset import get_dataloaders
from model import build_model, freeze_backbone, unfreeze_all
from utils import get_device, save_json, set_seed


def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None, amp=False):
    train = optimizer is not None
    model.train(train)
    loss_sum, correct, total = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for x, y in tqdm(loader, leave=False, desc="train" if train else "val"):
            x, y = x.to(device), y.to(device)
            with torch.autocast(device_type=device.type, enabled=amp):
                out = model(x)
                loss = criterion(out, y)
            if train:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            loss_sum += loss.item() * x.size(0)
            correct += (out.argmax(1) == y).sum().item()
            total += x.size(0)
    return loss_sum / total, correct / total


def fit(phase, epochs, lr, model, loaders, criterion, device, state, args):
    if epochs <= 0:
        return
    train_loader, val_loader = loaders
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=config.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    bad_epochs = 0

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, device, optimizer, scaler, amp)
        va_loss, va_acc = run_epoch(model, val_loader, criterion, device, amp=amp)
        scheduler.step()

        h = state["history"]
        h["phase"].append(phase)
        h["train_loss"].append(tr_loss); h["train_acc"].append(tr_acc)
        h["val_loss"].append(va_loss);   h["val_acc"].append(va_acc)

        improved = va_acc > state["best_val_acc"]
        if improved:
            state["best_val_acc"] = va_acc
            bad_epochs = 0
            torch.save({
                "model_state": model.state_dict(),
                "model_name": args.model,
                "class_names": state["class_names"],
                "img_size": config.IMG_SIZE,
                "val_acc": va_acc,
            }, config.MODEL_PATH)
        else:
            bad_epochs += 1

        print(f"[{phase}] epoch {epoch:02d}/{epochs} | "
              f"train loss {tr_loss:.4f} acc {tr_acc:.4f} | "
              f"val loss {va_loss:.4f} acc {va_acc:.4f} | "
              f"{time.time() - t0:.0f}s {'<- saved' if improved else ''}")

        if bad_epochs >= config.PATIENCE:
            print(f"Early stopping ({config.PATIENCE} epochs without improvement).")
            break


def plot_history(history):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(history["train_loss"], label="train"); ax[0].plot(history["val_loss"], label="val")
    ax[0].set_title("Loss"); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].plot(history["train_acc"], label="train"); ax[1].plot(history["val_acc"], label="val")
    ax[1].set_title("Accuracy"); ax[1].set_xlabel("epoch"); ax[1].legend()
    fig.tight_layout()
    fig.savefig(config.OUTPUT_DIR / "training_curves.png", dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=config.MODEL_NAME)
    p.add_argument("--train-dir", default=str(config.TRAIN_DIR))
    p.add_argument("--val-dir", default=str(config.VAL_DIR))
    p.add_argument("--test-dir", default=str(config.TEST_DIR))
    p.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    p.add_argument("--epochs-head", type=int, default=config.EPOCHS_HEAD)
    p.add_argument("--epochs-finetune", type=int, default=config.EPOCHS_FINETUNE)
    args = p.parse_args()

    set_seed()
    device = get_device()
    print(f"Device: {device} | Model: {args.model}")

    train_loader, val_loader, _, class_names, train_targets = get_dataloaders(
        train_dir=args.train_dir,
        val_dir=args.val_dir,
        test_dir=args.test_dir,
        batch_size=args.batch_size,
    )
    print(f"Classes: {len(class_names)} | train batches: {len(train_loader)} | "
          f"val batches: {len(val_loader)}")
    save_json(class_names, config.CLASS_NAMES_PATH)

    model = build_model(args.model, len(class_names), config.PRETRAINED).to(device)

    weight = None
    if config.USE_CLASS_WEIGHTS:
        counts = np.bincount(train_targets, minlength=len(class_names)).astype(np.float32)
        w = counts.sum() / (len(class_names) * np.maximum(counts, 1))
        weight = torch.tensor(w, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weight, label_smoothing=config.LABEL_SMOOTHING)

    state = {"best_val_acc": 0.0, "class_names": class_names,
             "history": {"phase": [], "train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}}

    loaders = (train_loader, val_loader)
    freeze_backbone(model)
    fit("head", args.epochs_head, config.LR_HEAD, model, loaders, criterion, device, state, args)
    unfreeze_all(model)
    fit("finetune", args.epochs_finetune, config.LR_FINETUNE, model, loaders, criterion, device, state, args)

    save_json(state["history"], config.OUTPUT_DIR / "history.json")
    plot_history(state["history"])
    print(f"\nBest validation accuracy: {state['best_val_acc']:.4f}")
    print(f"Model saved to: {config.MODEL_PATH}")
    print("Next: python evaluate.py")


if __name__ == "__main__":
    main()
