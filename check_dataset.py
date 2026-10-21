"""Sanity-check the dataset folders before training:  python check_dataset.py"""
from pathlib import Path

import config
from utils import normalize_name

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def count(split_dir: Path) -> dict:
    out = {}
    if split_dir.exists():
        for d in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            out[d.name] = sum(1 for f in d.rglob("*") if f.suffix.lower() in IMG_EXT)
    return out


def main():
    expected = {normalize_name(n): n for n in config.EXPECTED_CLASSES}
    for split, path in (("train", config.TRAIN_DIR), ("test", config.TEST_DIR)):
        c = count(path)
        print(f"\n== {split} ({path}) ==")
        if not c:
            print("  no class folders found")
            continue
        for name, n in c.items():
            flag = "" if normalize_name(name) in expected else "  <-- not in expected species list"
            print(f"  {name:<28}{n:>6}{flag}")
        missing = [v for k, v in expected.items() if k not in {normalize_name(x) for x in c}]
        print(f"  total images: {sum(c.values())} | classes: {len(c)}")
        if missing:
            print(f"  missing expected classes: {missing}")


if __name__ == "__main__":
    main()
