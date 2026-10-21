
"""Datasets, transforms, and dataloaders."""
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

import config


def get_transforms(img_size: int = config.IMG_SIZE):
    """Create separate transforms for training and evaluation."""
    norm = transforms.Normalize(
        config.IMAGENET_MEAN,
        config.IMAGENET_STD,
    )

    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.6, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(
            brightness=0.2,
            contrast=0.2,
            saturation=0.2,
        ),
        transforms.ToTensor(),
        norm,
    ])

    eval_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        norm,
    ])

    return train_tf, eval_tf


def get_dataloaders(
    train_dir: Path = config.TRAIN_DIR,
    val_dir: Path = config.VAL_DIR,
    test_dir: Path = config.TEST_DIR,
    batch_size: int = config.BATCH_SIZE,
    img_size: int = config.IMG_SIZE,
    num_workers: int = config.NUM_WORKERS,
):
    """Return train, validation, test loaders, class names, and targets."""

    train_dir = Path(train_dir)
    val_dir = Path(val_dir)
    test_dir = Path(test_dir)

    for folder in (train_dir, val_dir, test_dir):
        if not folder.exists() or not any(folder.iterdir()):
            raise FileNotFoundError(
                f"Dataset folder is missing or empty: {folder}"
            )

    train_tf, eval_tf = get_transforms(img_size)

    train_set = datasets.ImageFolder(train_dir, transform=train_tf)
    val_set = datasets.ImageFolder(val_dir, transform=eval_tf)
    test_set = datasets.ImageFolder(test_dir, transform=eval_tf)

    class_names = train_set.classes

    for name, dataset in (
        ("validation", val_set),
        ("test", test_set),
    ):
        if dataset.classes != class_names:
            raise ValueError(
                f"Class folders in train and {name} sets do not match."
            )

    pin = torch.cuda.is_available()

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin,
    )

    val_loader = DataLoader(
        val_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
    )

    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
    )

    return (
        train_loader,
        val_loader,
        test_loader,
        class_names,
        train_set.targets,
    )
