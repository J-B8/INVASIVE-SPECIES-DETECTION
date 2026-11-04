"""Central configuration for the Freshwater Fish / Invasive Species project."""
from pathlib import Path

# ----------------------------------------------------------------- paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "FishImgDataset"

TRAIN_DIR = DATA_DIR / "train"
VAL_DIR = DATA_DIR / "val"
TEST_DIR = DATA_DIR / "test"

MODELS_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"

MODEL_PATH = MODELS_DIR / "fish_classifier.pth"
DETECTOR_PATH = MODELS_DIR / "yolo_fish_detector.pt"

CLASS_NAMES_PATH = MODELS_DIR / "class_names.json"

for _d in (MODELS_DIR, OUTPUT_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------- data
IMG_SIZE = 224
BATCH_SIZE = 16
NUM_WORKERS = 0          # set to 0 on Windows if you get DataLoader errors
VAL_SPLIT = 0.15         # fraction of TRAIN set held out for validation
SEED = 42
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# ----------------------------------------------------------------- model
# Options: "efficientnet_b0", "resnet50", "mobilenet_v3_large"
MODEL_NAME = "efficientnet_b0"
PRETRAINED = True

# ----------------------------------------------------------------- training
EPOCHS_HEAD = 5          # phase 1: train only the new classifier head
EPOCHS_FINETUNE = 20     # phase 2: unfreeze whole network
LR_HEAD = 1e-3
LR_FINETUNE = 1e-4
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.1
USE_CLASS_WEIGHTS = True # helps with imbalanced classes
PATIENCE = 6             # early stopping (epochs without val improvement)

# ----------------------------------------------------------------- inference
TOP_K = 3
CONFIDENCE_THRESHOLD = 0.60   # below this the app reports "uncertain"

# ----------------------------------------------------------------- invasive species
# Names are matched case-insensitively and ignore spaces/underscores/hyphens,
# so "Janitor Fish", "janitor_fish" and "Janitor-Fish" are all the same.
# IMPORTANT: this list is a starting point. Verify and edit it against official
# sources for your study area (e.g. BFAR / DENR / Invasive Species Compendium).
INVASIVE_SPECIES = {
    "Janitor Fish",      # Pterygoplichthys spp. (suckermouth catfish)
    "Jaguar Gapote",     # Parachromis managuensis
    "Tilapia",           # Oreochromis spp.
    "Mosquito Fish",     # Gambusia affinis
    "Knifefish",         # Chitala / Notopterus spp.
    "Silver Carp",       # Hypophthalmichthys molitrix
    "Big Head Carp",     # Hypophthalmichthys nobilis
    "Grass Carp",        # Ctenopharyngodon idella
    "Gold Fish",         # Carassius auratus
    "Pangasius",         # Pangasianodon / Pangasius spp.
    "Silver Barb",       # Barbonymus gonionotus
}

# The 31 species named in the dataset description (used for sanity checks only).
EXPECTED_CLASSES = [
    "Bangus", "Big Head Carp", "Black Spotted Barb", "Catfish", "Climbing Perch",
    "Fourfinger Threadfin", "Freshwater Eel", "Glass Perchlet", "Goby", "Gold Fish",
    "Gourami", "Grass Carp", "Green Spotted Puffer", "Indian Carp",
    "Indo-Pacific Tarpon", "Jaguar Gapote", "Janitor Fish", "Knifefish",
    "Long-Snouted Pipefish", "Mosquito Fish", "Mudfish", "Mullet", "Pangasius",
    "Perch", "Scat Fish", "Silver Barb", "Silver Carp", "Silver Perch", "Snakehead",
    "Tenpounder", "Tilapia",
]
