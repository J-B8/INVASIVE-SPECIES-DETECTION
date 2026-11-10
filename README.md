# Deep Learning-Based Classification of Freshwater Fish Species for Invasive Species Detection

A two-model pipeline for freshwater fish images: a **YOLO detector** finds every fish in a
photo, and a **PyTorch transfer-learning classifier** identifies which **invasive species** each
one is. A Streamlit web app sits on top.

## How it works
```
photo -> YOLO detector -> one box per fish -> crop -> invasive species classifier -> result card
                                                      (14 invasive species)
```
1. **Detect.** A YOLOv8 model trained on a single class (`fish`) returns a bounding box for each fish.
2. **Classify.** Each crop goes to an EfficientNet-B0 classifier with **14 outputs, one per invasive
   species**. Tall or square crops are also tried rotated by 90 degrees, and the most confident
   result is kept.
3. **Decide.** Each crop gets one status:
   - **Invasive**: the top species reaches the confidence threshold (60% by default, adjustable in
     the sidebar). The species name and confidence are shown.
   - **Not invasive / no invasive species detected**: the confidence is below the threshold. No
     species name is shown, because the model only knows the 14 invasive species and a low score
     means the fish does not match any of them.
   - **Unknown / not a fish**: the crop is blank or featureless, or the no-detection fallback below rejects it.
4. **No detection fallback.** If YOLO finds no fish, the whole image is classified, but the result
   is accepted only if the classifier is at least 85% confident. Otherwise it shows "Not a fish".

Both models were trained by us. The classifier is trained only on invasive species, so the
project title (invasive species detection) matches what the model actually recognizes.

## Invasive species covered (14)
Big Head Carp, Catfish, Gold Fish, Gourami, Grass Carp, Indian Carp, Jaguar Gapote, Janitor Fish,
Knifefish, Mosquito Fish, Pangasius, Silver Barb, Silver Carp, Tilapia.

The source dataset has 31 species. The other 17 (Bangus, Black Spotted Barb, Climbing Perch,
Fourfinger Threadfin, Freshwater Eel, Glass Perchlet, Goby, Green Spotted Puffer, Indo-Pacific
Tarpon, Long-Snouted Pipefish, Mudfish, Mullet, Perch, Scat Fish, Silver Perch, Snakehead,
Tenpounder) are native or not usually treated as invasive and were left out of training.

## Project structure
```
app.py                  Streamlit web app (upload / camera -> boxes, species, invasive alerts, species list)
config.py               Paths, thresholds and the INVASIVE_SPECIES list
train_invasive.py       One-file training: data loading, augmentation, two-phase training, test evaluation
evaluate.py             Classifier test evaluation: metrics.json, classification report, confusion matrices
train_yolo_scratch.py   YOLOv8n scratch-training script
eval_yolo_scratch.py    YOLO detector test evaluation script
audit_fish_annotations.py  FiftyOne annotation audit script
predict.py              Classifier inference wrapper, includes the model builder (also a CLI)
utils.py                Seed, device, name matching, JSON helpers
FishImgDataset/         train/ val/ test/ (one folder per class)
yolo_open_images/       YOLO-format fish detection dataset and data.yaml
models/                 fish_classifier.pth, yolo_fish_detector.pt, class_names.json
outputs/                metrics.json, history.json, classification_report.csv, confusion_matrix*.png
runs/                   YOLO training and evaluation outputs
```
The scripts from the earlier 31-class version (`train_model.py`, `dataset.py` and `model.py`)
are no longer used. `evaluate.py` was rewritten for the 14-class model and reuses the data
loading, preprocessing and model builder from `train_invasive.py`, so keep both files together.

## 1. Setup
```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt   # for GPU, install torch from pytorch.org first
```
The app also needs `ultralytics` (YOLO). The training and evaluation scripts need `scikit-learn`,
`pandas` and `matplotlib`, so make sure all four are in `requirements.txt`.

## 2. Models
Put both files in `models/`:
```
models/fish_classifier.pth        species classifier (+ class names)
models/yolo_fish_detector.pt      YOLO fish detector
```
The paths are set by `MODEL_PATH` and `DETECTOR_PATH` in `config.py`. The detector filename must
match `DETECTOR_PATH` exactly, or the app shows "Missing model files".

## 3. Datasets
**Classifier.** Kaggle dataset `markdaniellampa/fish-dataset` (fish found at the Marinig Fishing
Port, Cabuyao City), arranged as `FishImgDataset/{train,val,test}/<Class Name>/img001.jpg`.
Only the 14 invasive-species folders above are used for training. Catfish additionally includes
iNaturalist photos (train split only).

**Detector.** The fish detection dataset is prepared in YOLO format under
`yolo_open_images/`, with `data.yaml` defining the training, validation,
and test splits.

The dataset uses fish bounding-box annotations. A FiftyOne audit script
(`audit_fish_annotations.py`) was created to inspect the train, validation,
and test datasets. It checks for missing annotations, empty annotations,
group-of-fish boxes, depiction boxes, and invalid bounding boxes. The script
audits annotations but does not automatically remove or correct them.

## 4. Train
**Classifier**
```bash
python train_invasive.py
```
Settings are at the top of `train_invasive.py`. What it does:

- **Model:** EfficientNet-B0 pretrained on ImageNet, with a new 14-class head.
- **Phase 1 (head only):** the backbone is frozen and only the new head is trained for 5 epochs
  (AdamW, lr 1e-3).
- **Phase 2 (fine-tune):** all layers are unfrozen and trained for up to 20 epochs (lr 1e-4,
  cosine schedule), with early stopping after 6 epochs without validation improvement.
- **Loss:** cross-entropy with label smoothing (0.1) and class weights for imbalanced classes.
- **Augmentation (training only):** random resized crop, horizontal and vertical flips, rotation,
  color jitter, Gaussian blur, perspective, and random erasing. Validation and test images are only
  resized to 224x224, the same preprocessing the app uses.
- **Selection:** the best checkpoint is chosen on the validation set. The test set is used once, at
  the end, and never for model selection.

The model was trained on Google Colab (GPU). Upload the project, then:
```python
%cd /content/freshwater-fish-classifier
!pip install -q scikit-learn
!python train_invasive.py
```
Download `models/fish_classifier.pth`, `models/class_names.json` and `outputs/metrics.json` back
into the local project.

**Detector** (YOLOv8n, trained from scratch)

The detector uses the YOLOv8n architecture initialized from
`yolov8n.yaml`. It is trained from random initialization with
`pretrained=False`. No pretrained YOLO model weights are used.

Run the training script:

```bash
python train_yolo_scratch.py
```

The training configuration is:

- **Architecture:** YOLOv8n
- **Dataset:** `yolo_open_images/data.yaml`
- **Maximum epochs:** 200
- **Image size:** 640
- **Batch size:** 8
- **Device:** GPU 0
- **Workers:** 0
- **Early stopping patience:** 40 epochs
- **Random seed:** 42
- **Pretrained weights:** Disabled
- **Automatic mixed precision:** Disabled

Training results are saved under:

`runs/yolo_training/`

The best checkpoint is saved inside the training run's `weights/` directory as
`best.pt`. Copy the selected best checkpoint to `models/yolo_fish_detector.pt`
for use by the Streamlit application, if that is the filename configured in `config.py`.

## 5. Evaluate
**Classifier.** `train_invasive.py` evaluates the best checkpoint on the test set when training
ends. To re-evaluate the saved model locally, for example after copying it from Colab, run:

```bash
python evaluate.py
```

It uses the same preprocessing as the app (224x224 resize, no center crop) and writes to
`outputs/`:

- `metrics.json`: test accuracy, top-3 accuracy, macro precision / recall / F1, per-class scores
  and the model file's timestamp. The app reads this file for its sidebar.
- `classification_report.csv`: per-class precision, recall, F1 and support.
- `confusion_matrix.png` and `confusion_matrix_normalized.png`: counts and per-class recall.

Re-run it after any retrain so the sidebar metrics match the model. It stops with an error if the
checkpoint's classes differ from `KEEP` in `train_invasive.py`.

**Detector.** The YOLO detector can be evaluated using the held-out test split defined in
`yolo_open_images/data.yaml`.

Run the detector evaluation script:

```bash
python eval_yolo_scratch.py
```

The evaluation reports:

- Precision
- Recall
- mAP@50
- mAP@50-95

Evaluation plots and results are saved under:

`runs/yolo_evaluation/`

| Model | Metric | Value |
| :--- | :--- | :--- |
| Classifier (14 classes) | Test accuracy | 99.03% |
| Classifier (14 classes) | Top-3 accuracy | 99.57% |
| Classifier (14 classes) | Macro precision / recall / F1 | 0.9907 / 0.9924 / 0.9915 |
| YOLO detector (scratch) | Precision / recall | 0.9571 / 0.8738 |
| YOLO detector (scratch) | mAP@50 / mAP@50-95 |  0.9484 / 0.7990 |

The classifier numbers come from the 14-class test set (928 images) and are not comparable to the
earlier 31-class results. In that test set, 9 images were misclassified. The most common error was
Grass Carp predicted as Indian Carp (3 of 238 Grass Carp images). YOLO results should be reported
only after confirming that the evaluation script loads the intended scratch-trained checkpoint and
evaluates the test split.

## 6. Run the app
```bash
streamlit run app.py
```
Tabs: upload images, camera, and a species list of everything the model recognizes. Sidebar
settings: detection sensitivity (YOLO confidence), classifier confidence threshold, and the number
of top predictions shown. Previous photos are kept in a collapsed list, and the sidebar shows
the model backbone, species count (14) and test metrics. CLI alternative for the classifier alone:
`python predict.py fish.jpg`

## Customising the invasive list
Edit `INVASIVE_SPECIES` in `config.py`, and keep it consistent with the folders used in
`train_invasive.py` (`KEEP`). The default is a starting point only. Verify it against official
sources for your region (e.g. BFAR, DENR, the CABI Invasive Species Compendium). Invasive status
is region-dependent, and some entries (e.g. Tilapia, Pangasius, Gold Fish) are widely farmed, so
decide how you want to treat them. **Catfish** is ambiguous: the Philippine walking catfish is
native, while the African catfish is introduced.

## Known limitations
- The classifier only knows the 14 invasive species. A native fish is never named, and it is
  reported as "not invasive" only when the model's confidence is low. A native lookalike that
  the model scores highly can be flagged as invasive by mistake. Adding an `other_native` class
  (the `USE_OTHER_NATIVE` option in `train_invasive.py`) is the main way to reduce this.
- "Not invasive" means "below the confidence threshold", not a confirmed identification of a
  native species. A blurry photo of an invasive fish can also fall below the threshold.
- Without a `not_fish` class, non-fish rejection relies on the YOLO detector, the blank-image check,
  and the confidence thresholds. Unusual objects can still slip through, so test on your own images.
- The detector may miss some fish, and a missed fish never reaches the classifier. Its performance
  on freshwater field photos may differ from its performance on the detection dataset.
- Boxes can be tight, which sometimes cuts off a tail or head.
- The classifier's test images come from the same source dataset as its training images, so the
  99% accuracy may not carry over to new field photos. Test on your own images before relying on it.

## Tips
- No GPU? Train on Colab, or lower the batch size in `train_invasive.py`.
- Windows DataLoader errors: `NUM_WORKERS` is already 0 on Windows in `train_invasive.py`; also
  set `NUM_WORKERS = 0` in `config.py` if other scripts use it.
- Look at `outputs/confusion_matrix.png` for look-alike pairs (here, Grass Carp vs Indian Carp) and
  collect more images for those classes.

## Credits and licenses
- Kaggle `markdaniellampa/fish-dataset`; iNaturalist photos (check each photo's license).
- Open Images V7 (CC BY 4.0).
- Ultralytics YOLO (AGPL-3.0), PyTorch / torchvision, Streamlit.