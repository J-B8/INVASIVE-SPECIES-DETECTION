# Deep Learning-Based Classification of Freshwater Fish Species for Invasive Species Detection

A two-model pipeline for freshwater fish images: a **YOLO detector** finds every fish in a
photo, and an **EfficientNet-B0 classifier** identifies the species. A Streamlit web app
sits on top. Species on the invasive list trigger a warning alert.

## How it works
```
photo → YOLO detector → one box per fish → crop → species classifier → result card
                                                       (all 31 species in dataset)
```
1. **Detect.** A YOLOv8 model returns a bounding box for each fish in the photo.
2. **Classify.** Each crop goes to an EfficientNet-B0 classifier trained on all 31 species.
   Tall or square crops are also tried rotated by ±90°; the most confident orientation is kept.
3. **Decide.** Each crop gets one status:
   - **Invasive** (⚠️ red): top species is in `INVASIVE_SPECIES` and passes the confidence threshold.
   - **Species identified** (✅ green): top species is not invasive and passes the threshold.
   - **Low confidence** (🤔 yellow): confidence is below the threshold.
   - **Unknown / not a fish**: blank, featureless, or the no-detection fallback rejects it.
4. **No-detection fallback.** If YOLO finds no fish, the whole image is classified but accepted
   only if the classifier is at least 85 % confident. Otherwise it shows "Not a fish."
5. **Species info.** Each detected fish shows an expandable details card (scientific name, common
   names, habitat, size, diet, status, notes) sourced from FishBase / NAST.
6. **Overall summary.** After all photos are processed, a bar chart shows the total detections
   per species across every uploaded image, split by invasive (🔴) and native (🟢).

---

## Species

The classifier is trained on **all 31 species** found in `FishImgDataset_clean/{train,val,test}`.
Add a new folder and retrain to include a new species; the training script picks up classes
automatically.

### Invasive species (14)

| Species | | Species | |
|---|---|---|---|
| Big Head Carp | Grass Carp | Jaguar Gapote | Janitor Fish |
| Catfish | Indian Carp | Knifefish | Mosquito Fish |
| Gold Fish | Pangasius | Silver Barb | Silver Carp |
| Gourami | Tilapia | | |

Defined in `INVASIVE_SPECIES` in `config.py`. Edit the set to match your region.

### Native / non-invasive species (17)

Bangus, Black Spotted Barb, Climbing Perch, Fourfinger Threadfin, Freshwater Eel,
Glass Perchlet, Goby, Green Spotted Puffer, Indo-Pacific Tarpon, Long-Snouted Pipefish,
Mudfish, Mullet, Perch, Scat Fish, Silver Perch, Snakehead, Tenpounder.

---

## Dataset and splits

The classifier uses the Cabuyao Port Fish Image Dataset on Kaggle
(`markdaniellampa/fishspecies-augmented-v3`, 31 species). The original train/val/test folders
shared the same photos (identical, mirrored, and rotated copies), which inflated early results,
so the splits were rebuilt with `make_clean_split.py`:

1. Each image is fingerprinted with a mirror-invariant perceptual hash and grouped by its
   Roboflow source name.
2. One image is kept per group. Groups whose copies sat under different species would be
   dropped (none were found).
3. Each species is re-split 70 / 15 / 15 with seed 42.

Result: 13,452 files → **8,234 unique photos** (5,762 train / 1,236 val / 1,236 test);
5,218 duplicates removed. The classes are imbalanced (Grass Carp has 721 training images,
Green Spotted Puffer 67), which is handled with class weights.

---

## Project structure
```
app.py                   Streamlit web app (upload / camera → detection + classification)
config.py                Paths, thresholds, INVASIVE_SPECIES set, class-name loading
predict.py               Classifier inference wrapper (also a CLI: python predict.py fish.jpg)
fish_info.py             Species details lookup table (scientific name, habitat, diet, etc.)
utils.py                 Seed, device, name matching, JSON helpers
make_clean_split.py      Rebuilds deduplicated train/val/test splits (see Dataset and splits)
requirements.txt         Python dependencies
packages.txt             System packages for Streamlit Cloud
README.md                This file

classifier/
  train_classifier.py    Training: data loading, augmentation, evaluation, all outputs
  evaluate.py            Re-evaluate a saved model on the test set without retraining

detector/
  train.py               YOLOv8n scratch-training script
  evaluate.py            YOLO detector test evaluation
  evaluation/            Detector evaluation results
  models/                Detector weights (yolo_fish_detector.pt)
  runs/                  Detector training outputs (weights, curves)

models/
  fish_classifier.pth    Species classifier checkpoint (dict: model, classes, model_name, img_size)
  class_names.json       Class name list written by training

classifier/outputs/      Classifier evaluation outputs (metrics.json, plots, reports)

FishImgDataset_clean/    train/ val/ test/ — one folder per species
yolo_open_images/        YOLO-format fish detection dataset and data.yaml

archive/                 Obsolete scripts (train_invasive.py, eval_yolo_scratch.py, old runs)

.streamlit/
  config.toml            Streamlit dark theme configuration
```

---

## Setup
```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt   # for GPU: install torch from pytorch.org first
```

## Models

Both files must be present before running the app:
```
models/fish_classifier.pth          species classifier
detector/models/yolo_fish_detector.pt  YOLO fish detector
models/class_names.json             written automatically by training
```
Paths are set in `config.py` (`MODEL_PATH`, `DETECTOR_PATH`).

## Train

**Classifier** (all species, EfficientNet-B0)
```bash
python classifier/train_classifier.py
```
Reads images from `FishImgDataset_clean/train/`, validates on `val/`. Outputs:
- `models/fish_classifier.pth` and `models/class_names.json`
- `classifier/outputs/metrics.json`, `history.json`, `classification_report.csv`
- `classifier/outputs/confusion_matrix.png`, `confusion_matrix_normalized.png`,
  `training_curves.png`, `dataset_summary.csv`, `class_distribution.png`, `sample_images.png`

Training setup: EfficientNet-B0 pre-trained on ImageNet with a 31-output last layer, trained end
to end at 224 × 224, batch size 32. AdamW (learning rate 3e-4, weight decay 1e-4), cosine
schedule, cross-entropy with label smoothing 0.1 and class weights. Early stopping with patience 5
(maximum 25 epochs); the checkpoint with the best validation accuracy is kept.

Google Colab:
```python
%cd /content/freshwater-fish-classifier
!pip install -q scikit-learn
!python classifier/train_classifier.py
```

**Detector** (YOLOv8n, trained from scratch)
```bash
python detector/train.py
```

## Evaluate
```bash
python classifier/evaluate.py          # re-evaluate classifier on test set
```
Writes `classifier/outputs/metrics.json`, `classification_report.csv`, and confusion matrix plots
without retraining.

## Run the app
```bash
streamlit run app.py
```

**Tabs:**
- 📁 Upload images — analyze one or more photos
- 📷 Camera — capture a photo live
- 📋 Species list — full catalog with invasive / native filter

**Sidebar:** detection sensitivity, confidence threshold, top-K predictions, model info,
and test-set metrics.

**Results per photo:**
- Annotated image with bounding boxes
- Per-fish result card (species, confidence, top-K bar chart)
- Expandable species info card (scientific name, habitat, diet, status, notes)

**Overall summary:** bar chart of detections per species across all uploaded photos,
split by invasive 🔴 and native 🟢.

CLI alternative (classifier only):
```bash
python predict.py fish.jpg
```

## Customising the invasive list
Edit `INVASIVE_SPECIES` in `config.py`. The default list is a starting point — verify
it against official sources for your region (BFAR, DENR, CABI Invasive Species Compendium).
Invasive status is region-dependent.

---

## Results

Species classifier, evaluated on the deduplicated `FishImgDataset_clean/test/` set
(held out, never seen during training). Best checkpoint: epoch 12 of 17 (early stopping).

| Metric | Value |
|---|---|
| Test accuracy | **92.80 %** |
| Top-3 accuracy | **98.06 %** |
| Macro F1 | **0.916** |
| Macro precision | 0.923 |
| Macro recall | 0.917 |
| Invasive F1 | **0.969** |
| Invasive precision | 0.960 |
| Invasive recall | 0.979 |
| Best validation accuracy | 92.96 % |
| Classes | 31 |
| Test images | 1,236 |

Invasive vs. non-invasive is scored with invasive as the positive class: 14 of the 657 invasive
test images were missed, and 27 non-invasive images were flagged as invasive. The weakest classes
are Mudfish (F1 0.700), Tenpounder (F1 0.759, recall 0.629), and Bangus (F1 0.772); most
Tenpounder errors are predicted as Bangus.

Results come from one training run. An earlier 98.24 % result was invalid because photos
appeared in more than one split (see Dataset and splits); all results before the rebuild were
discarded.

---

## Known limitations
- Some classes have small test sets (15 to 23 images), so one error changes their recall by
  4 to 7 percentage points.
- All results come from one training run on one dataset, and some of its images look like web
  photos rather than field photos. Accuracy may differ on new field photos.
- The classifier is closed-set: it always picks one of the 31 species. Non-fish rejection relies
  on the YOLO detector, the blank-image check, and confidence thresholds, not on the model itself.
- The end-to-end pipeline (detector + classifier) was not evaluated separately; the numbers above
  are for the classifier on its own test set.
- The detector may miss some fish; a missed fish never reaches the classifier.
- Boxes can be tight, sometimes cutting off a tail or head.
- Species info in `fish_info.py` is a draft — verify every entry against FishBase / NAST
  before publication.

## Credits and licenses
- Kaggle `markdaniellampa/fishspecies-augmented-v3` (Cabuyao Port Fish Image Dataset);
  iNaturalist photos (check each photo's license).
- Open Images V7 (CC BY 4.0).
- Ultralytics YOLO (AGPL-3.0), PyTorch / torchvision, Streamlit.
- Species data: FishBase (fishbase.org); NAST Philippines assessment of introduced freshwater fishes.