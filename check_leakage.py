"""Check for near-duplicate images across the train / val / test splits.

Why: if the dataset was augmented (flipped, rotated, cropped) BEFORE it was split,
copies of the same photo can land in different splits and inflate val/test accuracy.

Method: a 64-bit difference hash (dHash) per image, compared by Hamming distance.
Val/test images are also checked mirrored, so horizontal flips are caught. Exact
file duplicates (MD5) are reported too. Large rotations and heavy crops are NOT
reliably caught, so a clean result lowers the leakage risk but does not remove it.

Usage (from the project folder, next to config.py):
    python check_leakage.py
    python check_leakage.py --threshold 8      # looser matching (max 64)

Needs only Pillow and numpy (both already installed with torchvision).
Writes outputs/leakage_report.csv with every flagged pair so you can eyeball them.
"""
import argparse
import csv
import hashlib
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from torchvision.datasets.folder import IMG_EXTENSIONS  # same list ImageFolder uses

import config

EXTS = set(IMG_EXTENSIONS)
POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def dhash(img):
    """64-bit difference hash of a PIL image, as one uint64."""
    g = np.asarray(img.convert("L").resize((9, 8), Image.LANCZOS), dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return np.packbits(bits).view(np.uint64)[0]


def hamming(hashes, q):
    """Hamming distance between one hash and an array of hashes."""
    x = np.bitwise_xor(hashes, q)
    return POPCOUNT[x.view(np.uint8)].reshape(-1, 8).sum(axis=1)


def load_split(folder):
    paths, labels, h, hm, md5 = [], [], [], [], []
    files = [p for p in sorted(Path(folder).rglob("*")) if p.suffix.lower() in EXTS]
    if not files:
        found = Counter(p.suffix.lower() for p in Path(folder).rglob("*") if p.is_file())
        print(f"  no images matched. File extensions actually present: {dict(found)}")
    for n, p in enumerate(files, 1):
        try:
            with Image.open(p) as im:
                im = im.convert("RGB")
                h.append(dhash(im))
                hm.append(dhash(ImageOps.mirror(im)))
            md5.append(hashlib.md5(p.read_bytes()).hexdigest())
        except Exception as e:  # unreadable / corrupt file
            print(f"  skipped {p}: {e}")
            continue
        paths.append(p)
        labels.append(p.parent.name)
        if n % 1000 == 0:
            print(f"  hashed {n}/{len(files)} in {Path(folder).name}")
    return {"paths": paths, "labels": labels, "h": np.array(h, dtype=np.uint64),
            "hm": np.array(hm, dtype=np.uint64), "md5": md5}


def compare(src, ref, src_name, ref_name, thr):
    """Flag images in `src` that have a (near-)duplicate in `ref`."""
    rows = []
    ref_md5 = {}
    for j, m in enumerate(ref["md5"]):
        ref_md5.setdefault(m, j)
    for i, p in enumerate(src["paths"]):
        d, dm = hamming(ref["h"], src["h"][i]), hamming(ref["h"], src["hm"][i])
        j, jm = int(d.argmin()), int(dm.argmin())
        dist, kind, best = (int(d[j]), "same", j)
        if int(dm[jm]) < dist:
            dist, kind, best = int(dm[jm]), "mirrored", jm
        exact = src["md5"][i] in ref_md5
        if exact:
            best, dist, kind = ref_md5[src["md5"][i]], 0, "exact"
        if exact or dist <= thr:
            rows.append({
                "src_split": src_name, "src_image": str(p),
                "ref_split": ref_name, "ref_image": str(ref["paths"][best]),
                "hamming": dist, "match_type": kind,
                "same_label": src["labels"][i] == ref["labels"][best],
            })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threshold", type=int, default=6,
                    help="max Hamming distance (of 64 bits) to call a near-duplicate")
    args = ap.parse_args()

    splits = {}
    for name, folder in (("train", config.TRAIN_DIR), ("val", config.VAL_DIR),
                         ("test", config.TEST_DIR)):
        print(f"Hashing {name}: {folder}")
        splits[name] = load_split(folder)
        print(f"  {len(splits[name]['paths'])} images")
    if not all(len(s["paths"]) for s in splits.values()):
        raise SystemExit("\nOne or more splits had no readable images, so nothing was checked.")

    all_rows = []
    print(f"\nNear-duplicate check (Hamming <= {args.threshold} of 64 bits):")
    for src, ref in (("val", "train"), ("test", "train"), ("test", "val")):
        if not len(splits[ref]["h"]) or not len(splits[src]["h"]):
            continue
        rows = compare(splits[src], splits[ref], src, ref, args.threshold)
        all_rows += rows
        n = len(splits[src]["paths"])
        exact = sum(r["match_type"] == "exact" for r in rows)
        flips = sum(r["match_type"] == "mirrored" for r in rows)
        mism = sum(not r["same_label"] for r in rows)
        print(f"  {src:>4} vs {ref:<5}: {len(rows):5d}/{n} flagged "
              f"({100 * len(rows) / n:5.1f}%) | exact {exact} | mirrored {flips} "
              f"| different label {mism}")

    out = Path(config.OUTPUT_DIR) / "leakage_report.csv"
    with open(out, "w", newline="") as f:
        cols = ["src_split", "src_image", "ref_split", "ref_image",
                "hamming", "match_type", "same_label"]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(all_rows)
    print(f"\nFlagged pairs saved to {out}")
    print("Open a few pairs and look at them: the threshold is a heuristic.")
    print("A high % for val/test vs train means your scores are inflated;"
          " re-split before trusting them.")


if __name__ == "__main__":
    main()