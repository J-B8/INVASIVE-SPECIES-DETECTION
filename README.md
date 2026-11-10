# Deep Learning-Based Classification of Freshwater Fish Species for Invasive Species Detection

A two-model pipeline for freshwater fish images: a **YOLO detector** finds every fish in a
photo, and a **PyTorch transfer-learning classifier** names the species of each one. An
invasive-species alert layer and a Streamlit web app sit on top.

## How it works
```
photo -> YOLO detector -> one box per fish -> crop -> species classifier -> result card
                                                      (31 species + not_fish)
```
1. **Detect.** A YOLOv8 model trained on a single class (`fish`) returns a bounding box for each fish.
2. **Classify.** Each crop goes to an EfficientNet-B0 classifier (31 species plus a `not_fish`
   class, so 32 outputs). Tall or square crops are also tried rotated by 90 degrees, and the
   most confident result is kept.
3. **Decide.** Each crop gets one status:
   - **Invasive**: the top species is on the invasive list.
   - **Not on the invasive list**: a confident, non-invasive species.
   - **Not sure**: the confidence is below the cutoff (30% in the app).
   - **Not a fish**: the classifier predicts `not_fish`, or the crop is blank.
   - **Possible invasive**: an extra warning when the top species is not invasive, but an invasive
     species is in the top predictions (at least 10%) and the top-1 confidence is at least 40%.
4. **No detection fallback.** If YOLO finds no fish, the whole image is classified, but the result
   is accepted only if the classifier is at least 85% confident. Otherwise it shows "Not a fish".

Both models were trained by us. The previous pretrained components (OWL-ViT detector, CLIP gate)
are no longer used.

## Project structure
```
app.py              Streamlit web app (upload / camera -> boxes, species, invasive alerts)
config.py           Paths, hyper-parameters and the INVASIVE_SPECIES list
dataset.py          ImageFolder datasets, augmentation (incl. BackgroundPatchMix)
model.py            EfficientNet-B0 / ResNet50 / MobileNetV3 factory
train_model.py      Two-phase training (head -> fine-tune), early stopping
evaluate.py         Test metrics, per-class report, confusion matrix, invasive P/R/F1
predict.py          Classifier inference wrapper (also a CLI)
check_dataset.py    Verifies dataset folders and class names
utils.py            Seed, device, name matching, JSON helpers
FishImgDataset/     train/ val/ test/ (one folder per class, including not_fish)
models/             fish_classifier.pth, yolo_fish_detector.pt, class_names.json
outputs/            curves, reports, confusion matrix, metrics.json
```

## 1. Setup
```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt   # for GPU, install torch from pytorch.org first
```
The app also needs `ultralytics` (YOLO), so make sure it is in `requirements.txt`.

## 2. Models
Put both files in `models/`:
```
models/fish_classifier.pth        species classifier (+ class names)
models/yolo_fish_detector.pt      YOLO fish detector
```
The paths are set by `MODEL_PATH` and `DETECTOR_PATH` in `config.py`.

## 3. Datasets
**Classifier.** Download the Kaggle dataset `markdaniellampa/fish-dataset` (31 species) and
arrange it as `FishImgDataset/{train,val,test}/<Class Name>/img001.jpg`. We added:
- a `not_fish` class (non-fish images such as objects, animals and backgrounds), and
- extra iNaturalist photos for Catfish, Freshwater Eel, Goby and Mudfish (train split only).

Run `python check_dataset.py` to verify the folders. Folder names are matched to the invasive
list ignoring case, spaces, underscores and hyphens.

**Detector.** The `Fish` class of Open Images V7 (bounding boxes, exported to YOLO format with
FiftyOne), with group-of-fish and depiction boxes removed.

## 4. Train
**Classifier**
```bash
python train_model.py
python train_model.py --model resnet50 --batch-size 16 --epochs-finetune 30
```
The final model was fine-tuned on Google Colab with stronger augmentation (BackgroundPatchMix).
The validation set is separate from the test set, and the test set is never used for model selection.

**Detector** (Google Colab, Ultralytics)
```python
from ultralytics import YOLO
model = YOLO("yolov8n.pt")
model.train(data="dataset.yaml", epochs=50, imgsz=640, batch=16, patience=10)
```
The best weights (`weights/best.pt`) are saved as `models/yolo_fish_detector.pt`.

## 5. Evaluate
```bash
python evaluate.py
```
Outputs `outputs/classification_report.csv`, `confusion_matrix.png` and `metrics.json`. The app
reads `metrics.json` for the sidebar, so re-run this after any retrain.

| Model | Metric | Value |
| :--- | :--- | :--- |
| Classifier | Test accuracy | 98.24% |
| Classifier | Top-3 accuracy | 99.53% |
| Classifier | Invasive precision / recall / F1 | 0.992 / 0.989 / 0.991 |
| YOLO detector | Precision / recall | 0.7245 / 0.5344 |
| YOLO detector | mAP@50 / mAP@50-95 | 0.5857 / 0.3957 |

The detector numbers are on the Open Images validation split, not on freshwater field photos.

## 6. Run the app
```bash
streamlit run app.py
```
Sidebar settings: detection sensitivity (YOLO confidence), classifier confidence threshold and
the number of top predictions shown. Previous photos are kept in a collapsed list, and the
sidebar shows the model backbone, species count (31) and test metrics. CLI alternative for the
classifier alone: `python predict.py fish.jpg`

## Customising the invasive list
Edit `INVASIVE_SPECIES` in `config.py`. The default is a starting point only. Verify it against
official sources for your region (e.g. BFAR, DENR, the CABI Invasive Species Compendium).
Invasive status is region-dependent, and some entries (e.g. Tilapia, Pangasius, Goldfish) are
widely farmed, so decide how you want to treat them.

## Known limitations
- The detector's recall is about 0.53, so some fish are missed, and a missed fish never reaches
  the classifier. Its training data is mostly marine and aquarium fish, so more labeled
  freshwater images would help the most.
- Boxes can be tight, which sometimes cuts off a tail or head.
- Non-fish rejection relies on the `not_fish` class and confidence thresholds. Unusual objects
  can still slip through, so test on your own images.
- Field photos differ from dataset photos. Test on your own images before relying on it.

## Tips
- No GPU? Use `--model mobilenet_v3_large` and `--batch-size 16`.
- Windows DataLoader errors: set `NUM_WORKERS = 0` in `config.py`.
- Look at `confusion_matrix.png` for look-alike pairs (e.g. Silver vs Big Head Carp,
  Tilapia vs Perch) and collect more images for those classes.

## Credits and licenses
- Kaggle `markdaniellampa/fish-dataset`; iNaturalist photos (check each photo's license).
- Open Images V7 (CC BY 4.0).
- Ultralytics YOLO (AGPL-3.0), PyTorch / torchvision, Streamlit.