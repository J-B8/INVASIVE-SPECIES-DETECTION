# Deep Learning-Based Classification of Freshwater Fish Species

A two-model pipeline for freshwater fish images: a **YOLO detector** finds every fish in a
photo, and an **EfficientNet-B0 classifier** identifies the species. A Streamlit web app
sits on top. Species on the invasive list trigger a warning alert.

## How it works
```
photo -> YOLO detector -> one box per fish -> crop -> species classifier -> result card
                                                      (all species in dataset)
```
1. **Detect.** A YOLOv8 model trained on a single class (`fish`) returns a bounding box for each fish.
2. **Classify.** Each crop goes to an EfficientNet-B0 classifier trained on **all species** in the
   dataset. Tall or square crops are also tried rotated by ±90°, and the most confident result
   is kept.
3. **Decide.** Each crop gets one status:
   - **Invasive** (⚠️ red): the top species is on the invasive list and passes the confidence
     threshold (60 % by default, adjustable in the sidebar).
   - **Species identified** (✅ green): the top species is not invasive and passes the threshold.
   - **Low confidence** (🤔 yellow): the confidence is below the threshold.
   - **Unknown / not a fish**: the crop is blank, featureless, or the no-detection fallback rejects it.
4. **No detection fallback.** If YOLO finds no fish, the whole image is classified, but the result
   is accepted only if the classifier is at least 85 % confident. Otherwise it shows "Not a fish".

## Species

The classifier is trained on **all species** found in `FishImgDataset/{train,val,test}`. The
default dataset contains 31 species. Add a new folder to include a new species; the training
script picks up classes automatically.

### Invasive species (14)

Big Head Carp, Catfish, Gold Fish, Gourami, Grass Carp, Indian Carp, Jaguar Gapote, Janitor Fish,
Knifefish, Mosquito Fish, Pangasius, Silver Barb, Silver Carp, Tilapia.

These are defined in `INVASIVE_SPECIES` in `config.py`. Edit the set to match your region.

### Non-invasive species (17)

Bangus, Black Spotted Barb, Climbing Perch, Fourfinger Threadfin, Freshwater Eel, Glass Perchlet,
Goby, Green Spotted Puffer, Indo-Pacific Tarpon, Long-Snouted Pipefish, Mudfish, Mullet, Perch,
Scat Fish, Silver Perch, Snakehead, Tenpounder.

## Project structure
```
app.py                   Streamlit web app (upload / camera -> detection + classification)
config.py                Paths, thresholds, INVASIVE_SPECIES set, class-name loading
predict.py               Classifier inference wrapper (also a CLI: python predict.py fish.jpg)
utils.py                 Seed, device, name matching, JSON helpers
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
  runs/                  Detector training outputs (weights, curves)

models/
  fish_classifier.pth    Species classifier checkpoint
  yolo_fish_detector.pt  YOLO fish detector weights (loaded by the app)
  fish_detector.pt       Older detector checkpoint (unused by the app)
  class_names.json       Class name list (written by training)

outputs/                 Classifier evaluation outputs (metrics, plots, reports)

FishImgDataset/          train/ val/ test/ (one folder per species)
yolo_open_images/        YOLO-format fish detection dataset and data.yaml

archive/                 Obsolete scripts and old YOLO results
  train_invasive.py      Old 14-class invasive-only trainer
  eval_yolo_scratch.py   Old YOLO evaluation script
  results/               Old YOLO evaluation results
  runs/                  Old YOLO training runs

.streamlit/
  config.toml            Streamlit theme configuration
```

## 1. Setup
```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt   # for GPU, install torch from pytorch.org first
```

## 2. Models
Put both files in `models/`:
```
models/fish_classifier.pth        species classifier (+ class names)
models/yolo_fish_detector.pt      YOLO fish detector
```
The paths are set by `MODEL_PATH` and `DETECTOR_PATH` in `config.py`.

## 3. Train

**Classifier** (all species)
```bash
python classifier/train_classifier.py
```
Trains an EfficientNet-B0 on every species folder in `FishImgDataset/train/`. Outputs:
- `models/fish_classifier.pth` and `models/class_names.json`
- `outputs/metrics.json`, `history.json`, `classification_report.csv`
- `outputs/confusion_matrix.png`, `confusion_matrix_normalized.png`, `training_curves.png`
- `outputs/dataset_summary.csv`, `class_distribution.png`, `sample_images.png`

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

## 4. Evaluate
To re-evaluate the classifier on the test set without retraining:
```bash
python classifier/evaluate.py
```
Writes `outputs/metrics.json`, `classification_report.csv`, and confusion matrix plots.

## 5. Run the app
```bash
streamlit run app.py
```
Tabs: upload images, camera, and a species list. Sidebar: detection sensitivity, classifier
confidence threshold, top-K predictions, model info, and test metrics.

CLI alternative (classifier only):
```bash
python predict.py fish.jpg
```

## Customising the invasive list
Edit `INVASIVE_SPECIES` in `config.py`. The default is a starting point; verify it against
official sources for your region (BFAR, DENR, CABI Invasive Species Compendium). Invasive
status is region-dependent.

## Results

*(placeholder — training runs tomorrow)*

## Known limitations
- The classifier's test images come from the same source dataset as training, so test accuracy
  may not carry over to new field photos.
- The detector may miss some fish; a missed fish never reaches the classifier.
- Boxes can be tight, sometimes cutting off a tail or head.
- Without a `not_fish` class, non-fish rejection relies on the YOLO detector, the blank-image
  check, and confidence thresholds.

## Credits and licenses
- Kaggle `markdaniellampa/fish-dataset`; iNaturalist photos (check each photo's license).
- Open Images V7 (CC BY 4.0).
- Ultralytics YOLO (AGPL-3.0), PyTorch / torchvision, Streamlit.
