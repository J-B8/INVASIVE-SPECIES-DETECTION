"""Build a leak-free dataset: keep ONE copy of every photo, then re-split each species 70/15/15.
Run:  python make_clean_split.py [source_dir] [output_dir]
Needs: pip install imagehash
"""
import sys, shutil, random, collections, imagehash
from pathlib import Path
from PIL import Image, ImageOps

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else "FishImgDataset")        # has train/ val/ test/
DST = Path(sys.argv[2] if len(sys.argv) > 2 else "FishImgDataset_clean")  # new folder, original is untouched
SPLIT = (0.70, 0.15, 0.15)                                                # train / val / test
random.seed(42)

files = [f for f in SRC.rglob("*") if f.suffix.lower() in {".jpg", ".jpeg", ".png"}]
if not files:
    sys.exit(f"No images found in {SRC.resolve()}. Check the source path.")

# 1. Fingerprint every image. Identical files and flipped copies get the same fingerprint.
groups = collections.defaultdict(list)
for f in files:
    try:
        img = Image.open(f).convert("RGB")
    except Exception:
        continue                                                          # skip corrupted files
    key = min(str(imagehash.phash(img)), str(imagehash.phash(ImageOps.mirror(img))))
    groups[key].append(f)

# 2. Keep one image per group. Drop groups whose copies sit in different species folders (unclear label).
by_species, conflicts = collections.defaultdict(list), 0
for g in groups.values():
    labels = {f.relative_to(SRC).parts[1] for f in g}                     # SRC/split/species/file
    if len(labels) > 1:
        conflicts += 1
        print("Conflicting labels:", [str(f.relative_to(SRC)) for f in g])
        continue
    by_species[labels.pop()].append(g[0])

# 3. Split each species separately, so every species appears in train, val and test.
for species, imgs in sorted(by_species.items()):
    random.shuffle(imgs)
    n_test = max(1, round(len(imgs) * SPLIT[2]))
    n_val = max(1, round(len(imgs) * SPLIT[1]))
    parts = {"test": imgs[:n_test], "val": imgs[n_test:n_test + n_val], "train": imgs[n_test + n_val:]}
    for name, items in parts.items():
        out = DST / name / species
        out.mkdir(parents=True, exist_ok=True)
        for i, f in enumerate(items):                                     # new names avoid overwriting
            shutil.copy2(f, out / f"{i:04d}{f.suffix.lower()}")

kept = sum(len(v) for v in by_species.values())
print(f"{len(files)} files found -> {kept} unique photos kept")
print(f"{len(files) - kept} duplicates or conflicting files removed ({conflicts} groups had conflicting species labels)")
print(f"Clean dataset written to: {DST.resolve()}")