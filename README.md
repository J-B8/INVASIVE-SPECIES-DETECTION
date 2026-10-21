# Deep Learning-Based Classification of Freshwater Fish Species for Invasive Species Detection

Transfer-learning (PyTorch) image classifier for 31 freshwater fish species, with an
invasive-species alert layer and a Streamlit web app.

## Project structure
```
app.py              Streamlit web app (upload / camera -> species + invasive alert)
config.py           All paths, hyper-parameters and the INVASIVE_SPECIES list
dataset.py          ImageFolder datasets, augmentation, stratified train/val split
model.py            EfficientNet-B0 / ResNet50 / MobileNetV3 factory
train_model.py      Two-phase training (head -> fine-tune), early stopping
evaluate.py         Test metrics, per-class report, confusion matrix, invasive P/R/F1
predict.py          Inference wrapper (also a CLI)
check_dataset.py    Verifies dataset folders and class names
utils.py            Seed, device, name matching, JSON helpers
data/train, data/test   Put the dataset here
models/             best_model.pth + class_names.json are saved here
outputs/            curves, reports, confusion matrix
```

## 1. Setup
```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt   # for GPU, install torch from pytorch.org first
```

## 2. Dataset
Download from Kaggle (`markdaniellampa/fish-dataset`) and arrange it as:
```
data/train/<Species Name>/img001.jpg ...
data/test/<Species Name>/img001.jpg ...
```
Then run `python check_dataset.py`. Folder names are matched to the invasive list
ignoring case, spaces, underscores and hyphens.

> Note: your description says "1760 classes", but it also lists 31 species. The code
> uses however many class folders exist, and `check_dataset.py` will show the real
> count. It is most likely 31 (1760 is probably a typo, or an image count).

## 3. Train
```bash
python train_model.py
python train_model.py --model resnet50 --batch-size 16 --epochs-finetune 30
```
Validation data is a stratified 15% split of `data/train` (the test set is never used
for model selection).

## 4. Evaluate
```bash
python evaluate.py
```
Outputs `outputs/classification_report.csv`, `confusion_matrix.png`, `metrics.json`
(including top-3 accuracy and invasive precision/recall/F1).

## 5. Run the app
```bash
streamlit run app.py
```
The app shows a red alert for invasive species, a warning when confidence is below the
threshold, and top-K predictions. CLI alternative: `python predict.py fish.jpg`

## Customising the invasive list
Edit `INVASIVE_SPECIES` in `config.py`. The default is a starting point only. Verify it
against official sources for your region (e.g. BFAR, DENR, the CABI Invasive Species
Compendium). Invasive status is region-dependent, and some entries (e.g. Tilapia,
Pangasius, Goldfish) are widely farmed, so decide how you want to treat them.

## Tips
- No GPU? Use `--model mobilenet_v3_large` and `--batch-size 16`.
- Windows DataLoader errors: set `NUM_WORKERS = 0` in `config.py`.
- Look at `confusion_matrix.png` for look-alike pairs (e.g. Silver vs Big Head Carp,
  Tilapia vs Perch) and collect more images for those classes.
- Field photos differ from dataset photos. Test on your own images before relying on it.
