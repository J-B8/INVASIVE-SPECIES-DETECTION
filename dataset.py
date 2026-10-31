"""Datasets, transforms, and dataloaders.

Training augmentation is stronger than before and adds BackgroundPatchMix, which pastes
random background patches (grass, wood, buckets, clutter...) around the edges of the
photo. This stops the model from using the background as a clue for the species.
"""
import random
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

import config

EXTS = {".jpg", ".jpeg", ".png", ".webp"}
# Optional folder of extra background photos with NO fish in them
# (grass, bamboo, wood, concrete, buckets, baskets, hands, market tables...).
EXTRA_BG_DIR = Path("backgrounds")
NOT_FISH_NAMES = {"notfish", "nofish"}


def _norm(name: str) -> str:
    return name.lower().replace("_", "").replace("-", "").replace(" ", "")


def find_background_images(train_dir: Path) -> list:
    """Background sources: the not_fish training folder plus ./backgrounds if it exists."""
    paths = []
    for cls in Path(train_dir).iterdir():
        if cls.is_dir() and _norm(cls.name) in NOT_FISH_NAMES:
            paths += [p for p in cls.rglob("*") if p.suffix.lower() in EXTS]
    if EXTRA_BG_DIR.exists():
        paths += [p for p in EXTRA_BG_DIR.rglob("*") if p.suffix.lower() in EXTS]
    return paths


class BackgroundPatchMix:
    """Paste 1-3 random background patches onto the image, away from its centre.

    The fish is usually in the middle of the photo, so patches are placed outside a
    central ellipse. The label is unchanged.
    """

    def __init__(self, bg_paths, p: float = 0.5, max_patches: int = 3):
        self.bg_paths = list(bg_paths)
        self.p = p
        self.max_patches = max_patches

    def __call__(self, img: Image.Image) -> Image.Image:
        if not self.bg_paths or random.random() > self.p:
            return img
        img = img.copy()
        W, H = img.size
        for _ in range(random.randint(1, self.max_patches)):
            try:
                bg = Image.open(random.choice(self.bg_paths)).convert("RGB")
                bg.thumbnail((512, 512))
            except Exception:
                continue
            pw = max(8, int(W * random.uniform(0.2, 0.5)))
            ph = max(8, int(H * random.uniform(0.2, 0.5)))
            bw, bh = bg.size
            cw, ch = min(bw, pw), min(bh, ph)
            x0, y0 = random.randint(0, bw - cw), random.randint(0, bh - ch)
            patch = bg.crop((x0, y0, x0 + cw, y0 + ch)).resize((pw, ph))
            if random.random() < 0.5:
                patch = patch.transpose(Image.FLIP_LEFT_RIGHT)

            for _try in range(10):  # find a centre outside the middle ellipse
                cx, cy = random.randint(0, W), random.randint(0, H)
                inside = ((cx - W / 2) / (0.3 * W)) ** 2 + ((cy - H / 2) / (0.3 * H)) ** 2 < 1
                if not inside:
                    img.paste(patch, (cx - pw // 2, cy - ph // 2))
                    break
        return img


def get_transforms(img_size: int = config.IMG_SIZE, bg_paths=None):
    """Create separate transforms for training and evaluation."""
    norm = transforms.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD)

    train_steps = []
    if bg_paths:
        train_steps.append(BackgroundPatchMix(bg_paths, p=0.5))
    train_steps += [
        transforms.RandomResizedCrop(img_size, scale=(0.4, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(p=0.2),
        transforms.RandomRotation(30),
        transforms.RandomPerspective(distortion_scale=0.2, p=0.3),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05),
        transforms.RandomGrayscale(p=0.05),
        transforms.RandomApply([transforms.GaussianBlur(5, sigma=(0.1, 1.5))], p=0.2),
        transforms.ToTensor(),
        norm,
        transforms.RandomErasing(p=0.25, scale=(0.02, 0.12), value="random"),
    ]
    train_tf = transforms.Compose(train_steps)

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

    bg_paths = find_background_images(train_dir)
    print(f"Background-patch augmentation: {len(bg_paths)} background images found")
    train_tf, eval_tf = get_transforms(img_size, bg_paths)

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